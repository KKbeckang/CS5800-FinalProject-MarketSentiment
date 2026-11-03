"""Tests for src/collect_posts.py against a local mock of the Arctic Shift API.

Run from the repository root:
    python -m pytest -q tests
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import collect_posts  # noqa: E402
from mock_arctic_shift import MockArcticShift, _ts, make_posts  # noqa: E402

START, END = "2021-01-01", "2021-03-01"


def read_all(out_dir: Path) -> dict[str, list[dict]]:
    found: dict[str, list[dict]] = {}
    for f in sorted(out_dir.glob("*/*.jsonl")):
        found.setdefault(f.parent.name, []).extend(
            json.loads(line) for line in f.read_text(encoding="utf-8").splitlines())
    return found


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(collect_posts, "_sleep", lambda s: None)


@pytest.mark.parametrize("after_inclusive", [True, False])
def test_collects_every_post_once_and_resumes(tmp_path, after_inclusive):
    posts = make_posts(START, END, {"Gain": 1500, "Loss": 900})
    mock = MockArcticShift(posts, after_inclusive=after_inclusive)
    base = mock.start()
    try:
        args = collect_posts.build_parser().parse_args([
            "--start", START, "--end", END, "--out", str(tmp_path),
            "--pause", "0", "--base-url", base,
        ])
        assert collect_posts.run(args) == 0

        found = read_all(tmp_path)
        lo, hi = _ts(START), _ts(END)
        for flair, items in posts.items():
            expected = {p["id"] for p in items if lo <= p["created_utc"] < hi}
            got = [r["id"] for r in found[flair]]
            assert len(got) == len(set(got)), f"{flair}: duplicate posts"
            assert set(got) == expected, f"{flair}: missing {len(expected - set(got))} posts"

        records = [r for rs in found.values() for r in rs]
        assert not any(k.startswith("author") for r in records for k in r), "author fields leaked"
        gallery = [r for r in records if r.get("is_gallery")]
        assert gallery and all(len(r["image_urls"]) == 2 for r in gallery)
        assert all("&amp;" not in u for r in gallery for u in r["image_urls"])
        assert gallery[0]["image_urls"][0].startswith("https://preview.redd.it/b.png")  # gallery order kept
        assert mock.timeouts_served > 0, "the heavy-window split path was not exercised"
        assert mock.rate_limits_served > 0, "the rate-limit path was not exercised"

        progress = json.loads((tmp_path / "progress.json").read_text())
        assert not progress["failed"]

        # A second run should skip every finished window and make no requests.
        before = mock.requests
        assert collect_posts.run(args) == 0
        assert mock.requests == before
    finally:
        mock.stop()


@pytest.mark.parametrize("min_window_hours, exit_code", [("6", 1), ("0.25", 0)])
def test_window_can_split_below_an_hour_for_the_heaviest_stretch(tmp_path, min_window_hours, exit_code):
    posts = make_posts(START, END, {"Gain": 300})
    mock = MockArcticShift(posts, after_inclusive=True, rate_limit_every=0)
    mock._too_heavy = lambda after, before: before - after > 1800  # only half an hour at a time gets through
    base = mock.start()
    try:
        args = collect_posts.build_parser().parse_args([
            "--start", "2021-01-04", "--end", "2021-01-05", "--flairs", "Gain", "--min-window-hours", min_window_hours,
            "--out", str(tmp_path), "--pause", "0", "--base-url", base,
        ])
        assert collect_posts.run(args) == exit_code
    finally:
        mock.stop()


def test_failed_window_is_recorded_and_retried(tmp_path):
    posts = make_posts(START, END, {"Gain": 300})
    mock = MockArcticShift(posts, after_inclusive=True, rate_limit_every=0)
    mock._too_heavy = lambda after, before: True  # every query times out
    base = mock.start()
    try:
        args = collect_posts.build_parser().parse_args([
            "--start", "2021-01-04", "--end", "2021-01-11", "--flairs", "Gain",
            "--out", str(tmp_path), "--pause", "0", "--base-url", base,
        ])
        assert collect_posts.run(args) == 1
        progress = json.loads((tmp_path / "progress.json").read_text())
        assert list(progress["failed"]) == ["Gain/2021-01-04_2021-01-11"]

        mock._too_heavy = lambda after, before: False  # the server recovers
        assert collect_posts.run(args) == 0
        progress = json.loads((tmp_path / "progress.json").read_text())
        assert not progress["failed"] and progress["completed"]["Gain/2021-01-04_2021-01-11"] > 0
    finally:
        mock.stop()
