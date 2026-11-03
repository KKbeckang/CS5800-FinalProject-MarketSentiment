"""Tests for src/merge_heavy_weeks.py: a week is merged whole or not at all.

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

import merge_heavy_weeks as mh  # noqa: E402

WEEK = [("Gain", "2021-01-27", "2021-01-29")]


def _setup(tmp_path: Path, days: dict[str, list[dict]]) -> tuple[Path, Path]:
    main, heavy = tmp_path / "posts", tmp_path / "heavy"
    (main / "Gain").mkdir(parents=True)
    (heavy / "Gain").mkdir(parents=True)
    (main / "progress.json").write_text(json.dumps({"completed": {"Gain/other": 1}, "failed": {"Gain/2021-01-27_2021-01-29": "Timeout"}}))
    for name, rows in days.items():
        (heavy / "Gain" / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (heavy / "progress.json").write_text(json.dumps({"completed": {f"Gain/{n}": len(r) for n, r in days.items()}, "failed": {}}))
    return main, heavy


def test_complete_week_is_merged_in_order_and_marked_done(tmp_path):
    main, heavy = _setup(tmp_path, {"2021-01-27_2021-01-28": [{"id": "b", "created_utc": 2}, {"id": "a", "created_utc": 1}],
                                    "2021-01-28_2021-01-29": [{"id": "c", "created_utc": 3}]})
    assert mh.merge(main, heavy, WEEK) == {"Gain/2021-01-27_2021-01-29": 3}
    rows = [json.loads(line) for line in (main / "Gain" / "2021-01-27_2021-01-29.jsonl").read_text().splitlines()]
    assert [r["id"] for r in rows] == ["a", "b", "c"]
    progress = json.loads((main / "progress.json").read_text())
    assert progress["completed"] == {"Gain/other": 1, "Gain/2021-01-27_2021-01-29": 3} and progress["failed"] == {}


def test_a_missing_day_merges_nothing(tmp_path):
    main, heavy = _setup(tmp_path, {"2021-01-27_2021-01-28": [{"id": "a", "created_utc": 1}]})
    with pytest.raises(SystemExit, match="days not finished"):
        mh.merge(main, heavy, WEEK)
    assert not (main / "Gain" / "2021-01-27_2021-01-29.jsonl").exists()
    assert "Gain/2021-01-27_2021-01-29" in json.loads((main / "progress.json").read_text())["failed"]


def test_a_day_file_shorter_than_its_record_merges_nothing(tmp_path):
    main, heavy = _setup(tmp_path, {"2021-01-27_2021-01-28": [{"id": "a", "created_utc": 1}, {"id": "b", "created_utc": 2}],
                                    "2021-01-28_2021-01-29": [{"id": "c", "created_utc": 3}]})
    (heavy / "Gain" / "2021-01-27_2021-01-28.jsonl").write_text('{"id": "a", "created_utc": 1}\n')
    with pytest.raises(SystemExit, match="does not match"):
        mh.merge(main, heavy, WEEK)
    assert not (main / "Gain" / "2021-01-27_2021-01-29.jsonl").exists()
