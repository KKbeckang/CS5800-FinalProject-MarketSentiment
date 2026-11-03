#!/usr/bin/env python3
"""Collect r/wallstreetbets posts flaired "Gain" or "Loss" from the Arctic Shift API.

Arctic Shift (https://github.com/ArthurHeitmann/arctic_shift) is a free,
community-run archive of Reddit data. This script queries it politely, one
week at a time, and saves one JSON Lines file per (flair, week). Finished
weeks are recorded in a progress file, so an interrupted run can simply be
started again with the same command and it continues where it stopped.

Examples
--------
Quick test (one month, a few minutes). Use a separate folder: its weeks start on
a different day than the full run's, so sharing a folder would double-count posts.
    python src/collect_posts.py --start 2025-04-01 --end 2025-05-01 --out data/raw/posts_trial

Full collection (several hours; safe to stop with Ctrl+C and rerun later):
    python src/collect_posts.py

Output
------
    data/raw/posts/Gain/2025-03-31_2025-04-07.jsonl   one post per line
    data/raw/posts/Loss/...
    data/raw/posts/progress.json                       finished and failed weeks

Privacy: usernames and other author fields are never written to disk.
"""
from __future__ import annotations

import argparse
import ctypes
import html
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

DEFAULT_BASE_URL = "https://arctic-shift.photon-reddit.com"
USER_AGENT = "wsb-greed-fear/0.1 (academic course project; non-commercial research)"

# Fields kept for each post. Author fields are deliberately left out.
KEEP_FIELDS = [
    "id", "created_utc", "title", "selftext", "link_flair_text", "url", "domain",
    "post_hint", "is_gallery", "is_video", "score", "num_comments", "upvote_ratio",
    "removed_by_category", "crosspost_parent",
]
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".gif", ".webp")

_sleep = time.sleep  # replaced by the tests so they run instantly


class QueryTimeout(Exception):
    """The API kept timing out for a time window; the caller should split it."""


def log(msg: str) -> None:
    print(msg, flush=True)


def keep_awake() -> None:
    """Ask Windows not to idle-sleep while this process runs; released when it exits."""
    if sys.platform == "win32":
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def parse_date(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def fmt_ts(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


def created_ts(post: dict) -> int:
    """Return the post's creation time as Unix seconds (UTC)."""
    v = post.get("created_utc")
    if isinstance(v, (int, float)):
        return int(v)
    if isinstance(v, str):
        try:
            return int(float(v))
        except ValueError:
            return int(datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp())
    raise ValueError(f"post {post.get('id')} has no usable created_utc")


def image_urls(post: dict) -> list[str]:
    """Collect the screenshot URLs of a post: direct image, gallery items, or preview."""
    urls: list[str] = []
    url = post.get("url") or ""
    if ("i.redd.it" in url or "i.imgur.com" in url) and url.lower().split("?")[0].endswith(IMAGE_EXTENSIONS):
        urls.append(url)

    meta = post.get("media_metadata")
    if isinstance(meta, dict) and meta:
        gallery = post.get("gallery_data") or {}
        order = [it.get("media_id") for it in gallery.get("items", []) if isinstance(it, dict)]
        keys = [k for k in order if k in meta] or list(meta)
        for k in keys:
            src = (meta.get(k) or {}).get("s") or {}
            u = src.get("u") or src.get("gif")
            if u:
                urls.append(html.unescape(u))

    if not urls:
        try:
            urls.append(html.unescape(post["preview"]["images"][0]["source"]["url"]))
        except (KeyError, IndexError, TypeError):
            pass

    seen: set[str] = set()
    return [u for u in urls if not (u in seen or seen.add(u))]


def slim(post: dict) -> dict:
    """Keep only the fields we need, without any author information."""
    rec = {k: post.get(k) for k in KEEP_FIELDS}
    rec["created_utc"] = created_ts(post)
    rec["image_urls"] = image_urls(post)
    return rec


# ---------------------------------------------------------------------------
# API client
# ---------------------------------------------------------------------------

def _reset_seconds(resp: requests.Response) -> int:
    """How long to wait after HTTP 429, based on the rate-limit headers."""
    for key in ("X-RateLimit-Reset", "x-ratelimit-reset"):
        val = resp.headers.get(key)
        if val:
            try:
                return max(1, min(900, int(float(val)) + 1))
            except ValueError:
                pass
    return 60


class ArcticShiftClient:
    def __init__(self, base_url: str, pause: float, max_retries: int = 6, timeout: float = 90):
        self.base_url = base_url.rstrip("/")
        self.pause = pause
        self.max_retries = max_retries
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.requests_made = 0
        self._last_request = 0.0

    def _wait_turn(self) -> None:
        elapsed = time.monotonic() - self._last_request
        if elapsed < self.pause:
            _sleep(self.pause - elapsed)
        self._last_request = time.monotonic()

    def search_posts(self, params: dict) -> list[dict]:
        url = f"{self.base_url}/api/posts/search"
        timeouts = 0
        for attempt in range(1, self.max_retries + 1):
            self._wait_turn()
            self.requests_made += 1
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
            except requests.RequestException as exc:
                wait = min(300, 5 * 2 ** (attempt - 1))
                log(f"    network error ({exc.__class__.__name__}); retrying in {wait}s")
                _sleep(wait)
                continue

            if resp.status_code == 429:
                wait = _reset_seconds(resp)
                log(f"    rate limited; waiting {wait}s")
                _sleep(wait)
                continue

            try:
                payload = resp.json()
            except ValueError:
                payload = {}
            error = str(payload.get("error") or "")

            if resp.status_code == 200 and isinstance(payload.get("data"), list):
                return payload["data"]

            if "timeout" in error.lower() or "timed out" in error.lower():
                timeouts += 1
                if timeouts >= 3:
                    raise QueryTimeout(error)
                wait = 15 * timeouts
                log(f"    server says '{error}'; retrying in {wait}s")
                _sleep(wait)
                continue

            if resp.status_code >= 500 or resp.status_code == 422:
                wait = min(300, 5 * 2 ** (attempt - 1))
                log(f"    HTTP {resp.status_code} {error[:80]}; retrying in {wait}s")
                _sleep(wait)
                continue

            raise RuntimeError(f"Unexpected response HTTP {resp.status_code}: {resp.text[:200]}")
        raise RuntimeError(f"giving up after {self.max_retries} attempts")


# ---------------------------------------------------------------------------
# Collection logic
# ---------------------------------------------------------------------------

def paginate(client: ArcticShiftClient, subreddit: str, flair: str,
             start: int, end: int, page_size: int) -> list[dict]:
    """Fetch every post with this flair created in [start, end), oldest first.

    The API pages by time only, so consecutive pages overlap by one second and
    are de-duplicated by post id; posts that share a timestamp at a page boundary
    are not lost. If a whole page comes from one single second, that second is
    also read newest-first, which recovers up to twice the page size per second.
    """
    seen: set[str] = set()
    out: list[dict] = []
    base = {"subreddit": subreddit, "link_flair_text": flair, "limit": page_size}

    def add(items: list[dict]) -> int:
        new = 0
        for post in items:
            pid = post.get("id")
            ts = created_ts(post)
            if pid in seen or not (start <= ts < end):
                continue
            seen.add(pid)
            out.append(slim(post))
            new += 1
        return new

    after = start - 1
    read_from_both_ends: set[int] = set()
    for _ in range(100_000):
        items = client.search_posts({**base, "after": after, "before": end, "sort": "asc"})
        new = add(items)
        if len(items) < page_size:
            return out

        stamps = [created_ts(p) for p in items]
        lo_ts, hi_ts = min(stamps), max(stamps)
        single_second = lo_ts == hi_ts
        if single_second and hi_ts not in read_from_both_ends:
            read_from_both_ends.add(hi_ts)
            tail = client.search_posts({**base, "after": hi_ts - 1, "before": hi_ts + 1, "sort": "desc"})
            overlap = sum(1 for p in tail if p.get("id") in seen)
            add(tail)
            if len(tail) >= page_size and overlap == 0:  # the two ends never met
                log(f"    warning: {2 * page_size}+ posts at {fmt_ts(hi_ts)} UTC; some may be missing")

        if new == 0 or single_second:
            nxt = hi_ts if after < hi_ts else after + 1  # step past a second that is fully read
        else:
            nxt = hi_ts - 1  # overlap one second with the next page
        after = nxt if nxt > after else after + 1  # always move forward
        if after >= end:
            return out
    raise RuntimeError("pagination did not finish; check the API response format")


def collect_window(client: ArcticShiftClient, subreddit: str, flair: str, start: int, end: int,
                   page_size: int, min_window: int) -> list[dict]:
    """Collect one window; if the server keeps timing out, split it in half."""
    try:
        return paginate(client, subreddit, flair, start, end, page_size)
    except QueryTimeout:
        if end - start <= min_window:
            raise
        mid = start + (end - start) // 2
        log(f"    too heavy for one query; splitting at {fmt_ts(mid)} UTC")
        return (collect_window(client, subreddit, flair, start, mid, page_size, min_window)
                + collect_window(client, subreddit, flair, mid, end, page_size, min_window))


def windows(start: datetime, end: datetime, days: int):
    cur = start
    while cur < end:
        nxt = min(cur + timedelta(days=days), end)
        yield cur, nxt
        cur = nxt


def load_progress(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"completed": {}, "failed": {}}


def save_progress(path: Path, progress: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(progress, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def run(args: argparse.Namespace) -> int:
    keep_awake()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "progress.json"
    progress = load_progress(progress_path)

    start, end = parse_date(args.start), parse_date(args.end)
    client = ArcticShiftClient(args.base_url, pause=args.pause)
    jobs = [(flair, a, b) for flair in args.flairs for a, b in windows(start, end, args.window_days)]
    todo = [j for j in jobs if f"{j[0]}/{j[1]:%Y-%m-%d}_{j[2]:%Y-%m-%d}" not in progress["completed"]]
    log(f"r/{args.subreddit}, flairs {args.flairs}, {args.start} to {args.end}: "
        f"{len(jobs)} windows, {len(jobs) - len(todo)} already done, {len(todo)} to go.")

    t0, collected = time.monotonic(), 0
    try:
        for i, (flair, a, b) in enumerate(todo, 1):
            key = f"{flair}/{a:%Y-%m-%d}_{b:%Y-%m-%d}"
            requests_before = client.requests_made
            try:
                posts = collect_window(client, args.subreddit, flair, to_epoch(a), to_epoch(b),
                                       args.page_size, args.min_window_hours * 3600)
            except (QueryTimeout, RuntimeError) as exc:
                progress["failed"][key] = str(exc)[:200]
                save_progress(progress_path, progress)
                log(f"[{i}/{len(todo)}] {key}: FAILED ({exc}); it will be retried on the next run")
                continue
            posts.sort(key=lambda r: r["created_utc"])
            write_jsonl(out_dir / flair / f"{a:%Y-%m-%d}_{b:%Y-%m-%d}.jsonl", posts)
            progress["completed"][key] = len(posts)
            progress["failed"].pop(key, None)
            save_progress(progress_path, progress)
            collected += len(posts)
            elapsed = time.monotonic() - t0
            eta = elapsed / i * (len(todo) - i)
            log(f"[{i}/{len(todo)}] {key}: {len(posts):,} posts "
                f"({client.requests_made - requests_before} requests); "
                f"elapsed {elapsed / 60:.0f} min, about {eta / 60:.0f} min left")
    except KeyboardInterrupt:
        save_progress(progress_path, progress)
        log("\nStopped. Run the same command again to continue where it left off.")
        return 130

    totals: dict[str, int] = {}
    for key, n in progress["completed"].items():
        totals[key.split("/")[0]] = totals.get(key.split("/")[0], 0) + n
    log(f"\nDone: {collected:,} new posts this run, {client.requests_made:,} requests.")
    log("Totals on disk: " + ", ".join(f"{k} {v:,}" for k, v in sorted(totals.items())))
    if progress["failed"]:
        log(f"{len(progress['failed'])} windows failed; run the same command again to retry them.")
        return 1
    return 0


def to_epoch(dt: datetime) -> int:
    return int(dt.timestamp())


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Collect r/wallstreetbets Gain/Loss posts from Arctic Shift.")
    p.add_argument("--start", default="2020-01-01", help="first day, YYYY-MM-DD (UTC, inclusive)")
    p.add_argument("--end", default="2026-11-01", help="last day, YYYY-MM-DD (UTC, exclusive)")
    p.add_argument("--flairs", nargs="+", default=["Gain", "Loss"])
    p.add_argument("--subreddit", default="wallstreetbets")
    p.add_argument("--out", default="data/raw/posts", help="output folder")
    p.add_argument("--window-days", type=int, default=7, help="days per query window")
    p.add_argument("--page-size", type=int, default=100, help="posts per request (max 100)")
    p.add_argument("--pause", type=float, default=1.5, help="minimum seconds between requests")
    p.add_argument("--min-window-hours", type=float, default=6,
                   help="smallest window when splitting slow queries")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
