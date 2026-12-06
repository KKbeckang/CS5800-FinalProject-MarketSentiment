"""Tests for the exploratory text-model extension of the direction labels (no files)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import extend_direction as ed  # noqa: E402

END = pd.Timestamp("2025-11-01")


def _posts():
    return pd.DataFrame({
        "trade_date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2025-11-03", "2024-01-05"]),
        "screenshot_direction": ["bull", "bear", "bull", "bull", "unknown"],
        "text_direction": ["unknown", "unknown", "bull", "unknown", "unknown"],
        "direction": ["bull", "bear", "bull", "bull", "unknown"],
    })


def test_training_uses_screenshot_labels_where_the_text_rules_found_nothing_and_only_before_the_test_year():
    train = ed.training_posts(_posts(), END)
    assert list(train.index) == [0, 1]


def test_threshold_is_the_lowest_with_both_classes_precise_enough():
    table = pd.DataFrame({"threshold": [0.6, 0.7, 0.8], "bull_precision": [0.95, 0.96, 0.97],
                          "bear_precision": [0.70, 0.82, 0.90]})
    assert ed.choose_threshold(table) == 0.7
    assert ed.choose_threshold(table.assign(bear_precision=[0.5, 0.6, 0.7])) is None


def test_precision_by_threshold_counts_only_confident_posts():
    probabilities = pd.DataFrame({"bear": [0.9, 0.4, 0.2, 0.35], "bull": [0.1, 0.6, 0.8, 0.65]})
    labels = np.array(["bear", "bear", "bull", "bull"], dtype=object)
    table = ed.precision_by_threshold(probabilities, labels, thresholds=(0.6, 0.7))
    low, high = table.iloc[0], table.iloc[1]
    assert low["decided_share"] == 1.0 and low["bull_precision"] == pytest.approx(2 / 3) and low["bear_precision"] == 1.0
    assert high["decided_share"] == 0.5 and high["bull_precision"] == 1.0


class _Fixed:
    classes_ = np.array(["bear", "bull"])

    def predict_proba(self, texts):
        return np.array([[0.1, 0.9] if "moon" in t else [0.5, 0.5] for t in texts])


def test_model_decides_only_unknown_pre_test_posts():
    posts = pd.DataFrame({
        "trade_date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2025-11-03"]),
        "direction": ["bear", "unknown", "unknown", "unknown"],
        "direction_source": ["ocr", "none", "none", "none"],
        "title": ["to the moon", "to the moon", "meh", "to the moon"], "selftext": ["", "", "", ""],
    })
    out = ed.decide_unknown(posts, _Fixed(), 0.7, END)
    assert list(out["direction"]) == ["bear", "bull", "unknown", "unknown"]  # rule label kept; test year untouched
    assert list(out["direction_source"]) == ["ocr", ed.SOURCE, "none", "none"]
    assert list(posts["direction"]) == ["bear", "unknown", "unknown", "unknown"]


def test_the_script_refuses_the_test_year(tmp_path):
    args = ed.build_parser().parse_args(["--end", "2026-11-01", "--out", str(tmp_path / "x.parquet"),
                                         "--results", str(tmp_path)])
    with pytest.raises(SystemExit):
        ed.run(args)
