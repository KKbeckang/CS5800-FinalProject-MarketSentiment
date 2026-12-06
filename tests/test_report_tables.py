"""Tests for the report's table writer (small made-up result files)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import report_tables as rt  # noqa: E402


def test_signs_are_math_symbols_and_zero_has_none():
    assert rt.signed(-0.0031, 3) == "$-$0.003"
    assert rt.signed(0.0142, 3) == "$+$0.014"
    assert rt.signed(-0.0004, 3) == "0.000"


def test_an_interval_that_excludes_zero_is_bold():
    assert rt.interval(pd.Series({"diff": -0.037, "low": -0.080, "high": -0.002})).startswith("\\textbf{")
    assert not rt.interval(pd.Series({"diff": 0.004, "low": -0.017, "high": 0.025})).startswith("\\textbf{")


def test_lead_lag_rows_put_market_then_panel():
    market = pd.DataFrame({"column": ["greed_z"], "forward_p_holm": [1.0], "reverse_p_holm": [0.016],
                           "reverse_coef_sum": [27.94], "verdict": ["echo"]})
    panel = pd.DataFrame({"column": ["greed_z"], "forward_p_holm": [0.862], "reverse_p_holm": [0.094],
                          "reverse_coef_sum": [-1.44], "verdict": ["none"]})
    row = rt.lead_lag_rows(market, panel, {"greed_z": "Greed"})[0]
    assert row == "Greed & 1.00 & 0.016 & $+$27.9 & echo & 0.862 & 0.094 & $-$1.4 & none \\\\"


def test_text_variants_table_has_no_change_for_the_original(tmp_path):
    rows = [{"variant": v, "roc_auc": 0.7, "vs_tfidf_diff": 0.02, "vs_tfidf_low": 0.01, "vs_tfidf_high": 0.03,
             "auc_market_index": 0.55, "bear_precision_at_0.9": 0.857, "bear_called_at_0.9": 14} for v in rt.VARIANTS]
    path = tmp_path / "variants.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    tex = rt.text_variants_table(path)
    assert "TF-IDF words (original) & 0.700 & --- &" in tex
    assert tex.count("\\textbf{$+$0.020") == len(rt.VARIANTS) - 1 and "86\\% (14)" in tex


def test_text_model_table_lists_every_row(tmp_path):
    rows = [{"kind": kind, "name": name, "n": 100, "bear_share": 0.16, "roc_auc": 0.7} for kind, name in rt.TEXT_ROWS]
    path = tmp_path / "errors.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    tex = rt.text_model_table(path)
    assert tex.count("16.0\\%") == len(rt.TEXT_ROWS) and "\\label{tab:textfail}" in tex
