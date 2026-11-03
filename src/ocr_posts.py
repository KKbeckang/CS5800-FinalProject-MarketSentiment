#!/usr/bin/env python3
"""Read the screenshots of each post with OCR and keep only the text.

Images are held in memory, read, and dropped; none are written to disk. The results
file is appended to after every batch, so a stopped run can simply be started again.
Images that are gone are recorded and not tried again. Anything else is not recorded
and is retried on the next run. Being blocked must not look like a missing image, so
only 404 and 410 count as gone, and the run stops if the host keeps refusing it.

Example
-------
    python src/ocr_posts.py --start 2024-10-01 --end 2025-11-01

Output
------
    data/interim/ocr_text.jsonl   id, how many images were read, and the text (local only)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from collect_posts import USER_AGENT, keep_awake

OK, GONE, RETRY, RATE_LIMITED, BLOCKED = "ok", "gone", "retry", "rate limited", "blocked"
GONE_STATUSES = {404, 410}
BLOCKED_STATUSES = {401, 403, 451}
NOT_FINISHED = {RETRY, RATE_LIMITED, BLOCKED}
RATE_LIMIT_WAIT_SECONDS = 60
MAX_REFUSED_BATCHES = 3  # in a row, each with at least half its requests refused

_sleep = time.sleep  # replaced by the tests so they run instantly


class HostRefusing(Exception):
    """The image host keeps blocking or limiting this run, so going on would be pointless and impolite."""


def log(msg: str) -> None:
    print(msg, flush=True)


def fetch_image(session, url: str) -> tuple[bytes | None, str]:
    """Download one image into memory and say how it went."""
    try:
        resp = session.get(url, timeout=30)
    except requests.RequestException:
        return None, RETRY
    if resp.status_code == 429:
        return None, RATE_LIMITED
    if resp.status_code in BLOCKED_STATUSES:
        return None, BLOCKED
    if resp.status_code in GONE_STATUSES:
        return None, GONE
    if resp.status_code != 200:
        return None, RETRY
    if not resp.headers.get("Content-Type", "").startswith("image/"):
        return None, BLOCKED  # a page in place of an image is how a block or login wall looks
    return resp.content, OK


def make_reader():
    """A function from image bytes to text. The model loads once, here."""
    from rapidocr import RapidOCR

    logging.getLogger("RapidOCR").setLevel(logging.ERROR)
    engine = RapidOCR()

    def read(image: bytes) -> str:
        return "\n".join(engine(image).txts or ())

    return read


def read_post(post_id: str, urls: list[str], fetched: list[tuple[bytes | None, str]], read) -> dict | None:
    """The record for one post, or None if it should be tried again later."""
    if any(outcome in NOT_FINISHED for _, outcome in fetched):
        return None
    texts, n_read = [], 0
    for image, outcome in fetched:
        if outcome != OK:
            continue
        try:
            text = read(image)
        except Exception:  # corrupt or animated files count as unreadable, not as a crash
            continue
        n_read += 1
        if text:
            texts.append(text)
    return {"id": post_id, "n_urls": len(urls), "n_read": n_read, "text": "\n\n".join(texts)}


def load_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as fh:
        return {json.loads(line)["id"] for line in fh if line.strip()}


def process(posts: pd.DataFrame, out: Path, session, read, workers: int, rate: float, batch: int, max_images: int) -> dict:
    """Run every post not yet in the results file, one batch at a time."""
    out.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out)
    todo = posts[~posts["id"].isin(done)]
    log(f"{len(posts):,} posts with images, {len(done):,} already read, {len(todo):,} to go.")

    counts = {"recorded": 0, "retry_later": 0, "images_read": 0}
    refused_batches = 0
    t0 = time.monotonic()
    ids, url_lists = todo["id"].tolist(), [list(u)[:max_images] for u in todo["image_urls"]]
    with ThreadPoolExecutor(max_workers=workers) as pool, out.open("a", encoding="utf-8") as fh:
        for start in range(0, len(ids), batch):
            batch_ids, batch_urls = ids[start:start + batch], url_lists[start:start + batch]
            flat = [url for urls in batch_urls for url in urls]
            t_batch = time.monotonic()
            results = list(pool.map(lambda url: fetch_image(session, url), flat))

            position = 0
            for post_id, urls in zip(batch_ids, batch_urls):
                fetched = results[position:position + len(urls)]
                position += len(urls)
                record = read_post(post_id, urls, fetched, read)
                if record is None:
                    counts["retry_later"] += 1
                    continue
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                counts["recorded"] += 1
                counts["images_read"] += record["n_read"]
            fh.flush()

            refused = sum(outcome in (BLOCKED, RATE_LIMITED) for _, outcome in results)
            refused_batches = refused_batches + 1 if flat and refused >= len(flat) / 2 else 0
            if refused_batches >= MAX_REFUSED_BATCHES:
                raise HostRefusing(f"{refused} of the last {len(flat)} requests were refused, "
                                   f"{MAX_REFUSED_BATCHES} batches in a row")
            if any(outcome == RATE_LIMITED for _, outcome in results):
                log(f"    rate limited; waiting {RATE_LIMIT_WAIT_SECONDS}s")
                _sleep(RATE_LIMIT_WAIT_SECONDS)
            wait = len(flat) / rate - (time.monotonic() - t_batch)
            if wait > 0:
                _sleep(wait)
            finished = start + len(batch_ids)
            elapsed = time.monotonic() - t0
            log(f"[{finished:,}/{len(ids):,}] {counts['images_read']:,} images read; "
                f"elapsed {elapsed / 60:.0f} min, about {elapsed / finished * (len(ids) - finished) / 60:.0f} min left")
    return counts


def posts_with_images(path: str, start: str, end: str) -> pd.DataFrame:
    posts = pd.read_parquet(path, columns=["id", "trade_date", "image_urls"])
    in_window = (posts["trade_date"] >= pd.Timestamp(start)) & (posts["trade_date"] < pd.Timestamp(end))
    has_image = posts["image_urls"].map(lambda urls: isinstance(urls, (list, np.ndarray)) and len(urls) > 0)
    return posts[in_window & has_image]


def run(args: argparse.Namespace) -> int:
    keep_awake()
    posts = posts_with_images(args.posts, args.start, args.end)
    if args.limit:
        posts = posts.sample(min(args.limit, len(posts)), random_state=5800)
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    try:
        counts = process(posts, Path(args.out), session, make_reader(), args.workers, args.rate, args.batch, args.max_images)
    except KeyboardInterrupt:
        log("\nStopped. Run the same command again to continue where it left off.")
        return 130
    except HostRefusing as exc:
        log(f"\nStopped: {exc}. Everything recorded so far is safe; try again later or at a lower --rate.")
        return 2
    log(f"\nDone: {counts['recorded']:,} posts recorded, {counts['images_read']:,} images read, "
        f"{counts['retry_later']:,} to retry on the next run.")
    return 1 if counts["retry_later"] else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Read post screenshots with OCR and keep only the text.")
    p.add_argument("--posts", default="data/interim/posts_aligned.parquet")
    p.add_argument("--out", default="data/interim/ocr_text.jsonl")
    p.add_argument("--start", default="2019-10-01", help="first trade date")
    p.add_argument("--end", default="2027-01-01", help="last trade date, exclusive")
    p.add_argument("--max-images", type=int, default=3, help="images read per post; galleries can be long")
    p.add_argument("--workers", type=int, default=4, help="simultaneous downloads")
    p.add_argument("--rate", type=float, default=4.0, help="most images downloaded per second")
    p.add_argument("--batch", type=int, default=32, help="posts handled between saves")
    p.add_argument("--limit", type=int, help="a random number of posts, for a trial run")
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
