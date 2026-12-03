"""Tests for src/score_label_check.py: how the short hand check is scored.

Run from the repository root:
    python -m pytest -q tests
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import score_label_check as sl  # noqa: E402


def _check() -> pd.DataFrame:
    # Bullish: 8 right, 1 wrong, 1 unclear. Bearish: 6 right, 2 mixed (wrong), 2 unclear.
    pairs = ([("bull", "bull")] * 8 + [("bull", "bear"), ("bull", "unclear")]
             + [("bear", "bear")] * 6 + [("bear", "mixed")] * 2 + [("bear", "unclear")] * 2)
    return pd.DataFrame({"id": [f"p{i}" for i in range(len(pairs))],
                         "direction": [rule for rule, _ in pairs], "label": [hand for _, hand in pairs]})


def test_precision_leaves_out_unclear_counts_mixed_as_wrong_and_weights_the_classes():
    table = sl.precision_table(_check(), {"bull": 0.7, "bear": 0.3}).set_index("class")
    assert table.loc["bull", "judged"] == 9 and table.loc["bull", "right"] == 8
    assert table.loc["bull", "precision"] == pytest.approx(8 / 9)
    assert table.loc["bear", "precision"] == pytest.approx(6 / 8)
    assert table.loc["bear", "strict_precision"] == pytest.approx(6 / 10)
    assert table.loc["weighted", "precision"] == pytest.approx(0.7 * 8 / 9 + 0.3 * 6 / 8)
    assert table.loc["weighted", "strict_precision"] == pytest.approx(0.7 * 8 / 10 + 0.3 * 6 / 10)
    for name in ("bull", "bear", "weighted"):
        row = table.loc[name]
        assert row["low"] < row["precision"] < row["high"]
        assert row["strict_low"] < row["strict_precision"] < row["strict_high"]
        assert row["strict_precision"] <= row["precision"]


def test_jeffreys_interval_matches_known_values_and_reaches_the_ends():
    low, high = sl.jeffreys(45, 50)
    assert 0.78 < low < 0.81 and 0.95 < high < 0.97
    assert sl.jeffreys(10, 10)[1] == 1.0 and sl.jeffreys(0, 10)[0] == 0.0
    assert all(np.isnan(sl.jeffreys(0, 0)))


def test_weighted_interval_with_one_class_matches_that_class():
    low, high = sl.weighted_interval({"bull": (45, 50), "bear": (5, 10)}, {"bull": 1.0, "bear": 0.0})
    exact = sl.jeffreys(45, 50)
    assert low == pytest.approx(exact[0], abs=0.01) and high == pytest.approx(exact[1], abs=0.01)


def test_cross_source_agreement_counts_only_posts_both_sources_decide():
    text = ["bull"] * 90 + ["bear"] * 10 + ["unknown"] * 50
    shot = ["bull"] * 90 + ["bull"] * 10 + ["bear"] * 50
    result = sl.cross_source(pd.DataFrame({"text_direction": text, "screenshot_direction": shot}))
    assert result["posts_with_both"] == 100 and result["agree"] == pytest.approx(0.9)
    a = result["implied_accuracy_if_independent"]
    assert a ** 2 + (1 - a) ** 2 == pytest.approx(0.9)


def test_command_line_scores_the_check_with_weights_from_before_the_test_year(tmp_path):
    check = _check()
    # Decided posts before the test year: 70% bullish. Posts after it must not change the weights.
    directions = ["bull"] * 70 + ["bear"] * 30 + ["bear"] * 500
    dates = [pd.Timestamp("2024-01-02")] * 100 + [pd.Timestamp("2026-01-02")] * 500
    posts = pd.DataFrame({"id": [f"q{i}" for i in range(600)], "trade_date": dates, "direction": directions,
                          "text_direction": directions, "screenshot_direction": "unknown"})
    posts.to_parquet(tmp_path / "posts.parquet", index=False)
    check[["id", "direction"]].assign(direction_source="ocr").to_csv(tmp_path / "sample.csv", index=False)
    check[["id", "label"]].to_csv(tmp_path / "labels.csv", index=False, encoding="utf-8-sig")
    args = sl.build_parser().parse_args(["--posts", str(tmp_path / "posts.parquet"), "--sample", str(tmp_path / "sample.csv"),
                                         "--labels", str(tmp_path / "labels.csv"), "--out", str(tmp_path / "out")])
    assert sl.run(args) == 0
    table = pd.read_csv(tmp_path / "out" / "label_check.csv").set_index("class")
    assert table.loc["bull", "weight"] == pytest.approx(0.7)
    assert table.loc["weighted", "precision"] == pytest.approx(0.7 * 8 / 9 + 0.3 * 6 / 8)
    assert (tmp_path / "out" / "label_check_by_source.csv").exists() and (tmp_path / "out" / "cross_source.csv").exists()
