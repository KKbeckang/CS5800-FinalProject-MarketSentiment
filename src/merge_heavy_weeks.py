#!/usr/bin/env python3
"""Merge weeks that had to be collected one day at a time into the normal weekly files.

In the GameStop weeks the server timed out even on six-hour windows, and one failed
window throws away the whole week. These weeks are collected by day in their own
folder, so that finished days are kept, and then merged here:

    python src/collect_posts.py --start 2021-01-27 --end 2021-02-03 --flairs Gain --window-days 1 --min-window-hours 0.25 --out data/raw/posts_heavy
    python src/collect_posts.py --start 2021-01-27 --end 2021-02-10 --flairs Loss --window-days 1 --min-window-hours 0.25 --out data/raw/posts_heavy
    python src/merge_heavy_weeks.py

A week is merged only if every one of its days finished, so a partial week can never
pass for a complete one. Afterwards collect_posts.py sees these weeks as done.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

from collect_posts import save_progress, write_jsonl

HEAVY_WEEKS = [("Gain", "2021-01-27", "2021-02-03"), ("Loss", "2021-01-27", "2021-02-03"), ("Loss", "2021-02-03", "2021-02-10")]


def day_names(start: str, end: str) -> list[str]:
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    days = [first + timedelta(days=i) for i in range((last - first).days)]
    return [f"{d:%Y-%m-%d}_{d + timedelta(days=1):%Y-%m-%d}" for d in days]


def read_week(heavy: Path, done: dict, flair: str, start: str, end: str) -> list[dict]:
    """All posts of one week, oldest first. Stops if a day is missing or short."""
    names = day_names(start, end)
    missing = [name for name in names if f"{flair}/{name}" not in done]
    if missing:
        raise SystemExit(f"{flair} {start}: days not finished: {missing}. Nothing was merged.")
    posts: dict[str, dict] = {}
    for name in names:
        rows = [json.loads(line) for line in (heavy / flair / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
        if len(rows) != done[f"{flair}/{name}"]:
            raise SystemExit(f"{flair} {name}: the file does not match the progress record. Nothing was merged.")
        posts.update((row["id"], row) for row in rows)
    return sorted(posts.values(), key=lambda row: row["created_utc"])


def merge(main: Path, heavy: Path, weeks=HEAVY_WEEKS) -> dict[str, int]:
    done = json.loads((heavy / "progress.json").read_text(encoding="utf-8"))["completed"]
    merged = {f"{flair}/{start}_{end}": read_week(heavy, done, flair, start, end) for flair, start, end in weeks}

    progress_path = main / "progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    for key, rows in merged.items():
        write_jsonl(main / f"{key}.jsonl", rows)
        progress["completed"][key] = len(rows)
        progress["failed"].pop(key, None)
    save_progress(progress_path, progress)
    return {key: len(rows) for key, rows in merged.items()}


def run(args: argparse.Namespace) -> int:
    for week, count in merge(Path(args.main), Path(args.heavy)).items():
        print(f"{week}: {count:,} posts", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Merge weeks collected by day into the weekly post files.")
    p.add_argument("--main", default="data/raw/posts", help="folder of the full collection")
    p.add_argument("--heavy", default="data/raw/posts_heavy", help="folder of the day-by-day collection")
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
