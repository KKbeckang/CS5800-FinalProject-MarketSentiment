#!/usr/bin/env python3
"""Test on a small sample whether OCR can read tickers and option types from screenshots.

This answers the go/no-go question for the OCR layer of direction labeling before
any full run: are the images still online, does OCR return text, and does that
text name a ticker and say call or put? Images stay on the local machine.

Example
-------
    python src/ocr_sample.py --posts data/raw/posts_trial data/raw/posts --n 25

Output
------
    data/raw/images_sample/<post id>.<ext>   the sampled screenshots
    data/interim/ocr_sample.csv              what OCR read from each one (local only)
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from rapidocr import RapidOCR

from extract_tickers import find_tickers, load_posts, load_symbols

USER_AGENT = "wsb-greed-fear/0.1 (academic course project; non-commercial research)"

OCC_RE = r"\b[A-Z]{1,6}\d{6}%s\d{8}\b"  # the standard option symbol, as in SPY250417C00500000
CALL_RE = re.compile(rf"\bcalls?\b|\b\d+(?:\.\d+)?\s?c\b(?![&/])|{OCC_RE % 'C'}", re.I)
PUT_RE = re.compile(rf"\bputs?\b|\b\d+(?:\.\d+)?\s?p\b(?![&/])|{OCC_RE % 'P'}", re.I)  # not "P&L"
# A share count, so that "share price" on an option screen does not count as shares.
SHARES_RE = re.compile(r"\b\d[\d,]*(?:\.\d+)?\s+shares?\b(?!\s*price|\s*,\s*(?:call|put))", re.I)


def log(msg: str) -> None:
    print(msg, flush=True)


def read_direction(text: str) -> str:
    """Summarize which position types a screenshot mentions."""
    kinds = [name for name, pattern in (("call", CALL_RE), ("put", PUT_RE), ("shares", SHARES_RE))
             if pattern.search(text)]
    return "+".join(kinds) or "none"


def fetch_image(session: requests.Session, url: str, folder: Path, post_id: str) -> tuple[Path | None, str]:
    """Download one image; return its path and the outcome as text."""
    try:
        resp = session.get(url, timeout=30)
    except requests.RequestException as exc:
        return None, exc.__class__.__name__
    kind = resp.headers.get("Content-Type", "")
    if resp.status_code != 200 or not kind.startswith("image/"):
        return None, f"HTTP {resp.status_code} {kind}"[:60]
    path = folder / f"{post_id}.{kind.split('/')[1].split(';')[0]}"
    path.write_bytes(resp.content)
    return path, "ok"


def sample_posts(folders: list[str], n: int, seed: int) -> pd.DataFrame:
    """Take n posts with an image from each folder, so old and new screenshots both appear."""
    picks = []
    for folder in folders:
        posts = load_posts(Path(folder))
        posts = posts[posts["image_urls"].str.len() > 0]
        picks.append(posts.sample(min(n, len(posts)), random_state=seed))
    return pd.concat(picks, ignore_index=True).drop_duplicates("id", ignore_index=True)


def run(args: argparse.Namespace) -> int:
    symbols, _ = load_symbols(Path(args.symbols))
    sample = sample_posts(args.posts, args.n, args.seed)
    images = Path(args.images)
    images.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    engine = RapidOCR()

    rows = []
    for i, post in enumerate(sample.itertuples(), 1):
        path, outcome = fetch_image(session, post.image_urls[0], images, post.id)
        text = ""
        if path is not None:
            try:
                text = "\n".join((engine(str(path)).txts) or ())
            except Exception as exc:  # unreadable or animated image files
                outcome = f"OCR error: {exc.__class__.__name__}"
        rows.append({
            "id": post.id, "year": pd.Timestamp(post.created_utc, unit="s").year, "flair": post.link_flair_text,
            "removed": post.removed_by_category, "outcome": outcome, "n_chars": len(text),
            "direction": read_direction(text), "ocr_tickers": " ".join(find_tickers(text, symbols)),
            "title_tickers": " ".join(find_tickers(post.title, symbols)), "title": post.title, "text": text,
        })
        log(f"[{i}/{len(sample)}] {post.id}: {outcome}, {len(text)} chars, {rows[-1]['direction']}")
        time.sleep(args.pause)

    table = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, encoding="utf-8-sig")

    for year, group in [*table.groupby("year"), ("all", table)]:
        ok = group[group["outcome"] == "ok"]
        readable = ok[ok["n_chars"] > 0]
        log(f"{year}: {len(group)} posts; image available {len(ok) / max(len(group), 1):.0%}; "
            f"of those, text {len(readable) / max(len(ok), 1):.0%}, "
            f"position type {(ok['direction'] != 'none').mean():.0%}, ticker {(ok['ocr_tickers'] != '').mean():.0%}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Test OCR on a small sample of screenshots.")
    p.add_argument("--posts", nargs="+", default=["data/raw/posts"], help="folders of collected posts")
    p.add_argument("--symbols", default="data/raw/symbols")
    p.add_argument("--images", default="data/raw/images_sample")
    p.add_argument("--out", default="data/interim/ocr_sample.csv")
    p.add_argument("--n", type=int, default=25, help="posts per folder")
    p.add_argument("--pause", type=float, default=1.0, help="seconds between images")
    p.add_argument("--seed", type=int, default=5800)
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
