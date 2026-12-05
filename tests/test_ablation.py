"""Tests for src/ablation.py, on simulated inputs."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ablation as ab  # noqa: E402


def test_sets_drop_exactly_one_block_and_keep_price_out_of_reddit_alone():
    price = ["ret_1", "vol"]
    available = {"finbert_z", "vader_z", "log_posts_z", "gain_share_z", "greed_z", "fear_z", "coverage_z"}
    sets = ab.ablation_sets(price, available)
    assert sets["price"] == price
    assert set(sets["reddit"]) == available and not set(price) & set(sets["reddit"])
    assert set(sets["price_reddit"]) == set(price) | available
    for block, columns in ab.BLOCKS.items():
        assert set(sets["price_reddit"]) - set(sets[f"minus_{block}"]) == set(columns)


def test_missing_block_is_skipped():
    sets = ab.ablation_sets(["ret_1"], {"greed_z", "fear_z", "coverage_z", "gain_share_z", "log_posts_z"})
    assert "minus_tone" not in sets and "minus_direction" in sets


def _inputs(folder: Path, days: int = 420) -> Path:
    prices = folder / "prices"
    prices.mkdir()
    dates = pd.bdate_range("2021-01-04", periods=days)
    rng = np.random.default_rng(3)
    close = 100 * np.exp(np.cumsum(0.02 * rng.standard_normal(days)))
    pd.DataFrame({"date": dates, "open": close, "high": close, "low": close, "close": close, "adj_close": close,
                  "volume": rng.integers(1_000, 2_000, days)}).to_csv(prices / "SPY.csv", index=False)
    columns = {c: rng.standard_normal(days) for c in ["greed_z", "fear_z", "coverage_z", "gain_share_z", "log_posts_z",
                                                       "vader_z", "finbert_z"]}
    path = folder / "index.parquet"
    pd.DataFrame({"trade_date": dates, "scope": "MARKET", **columns}).to_parquet(path, index=False)
    return path


def test_command_line_scores_every_set_and_model_and_refuses_the_test_year(tmp_path):
    index = _inputs(tmp_path)
    common = ["--index", str(index), "--prices", str(tmp_path / "prices"), "--out", str(tmp_path / "out"),
              "--scope", "MARKET", "--price-ticker", "SPY", "--min-train", "100", "--val-size", "60", "--threshold", "0.08"]
    assert ab.run(ab.build_parser().parse_args(common)) == 0
    scores = pd.read_csv(tmp_path / "out" / "MARKET_drawdown_scores.csv")
    assert {"random_forest", "gbdt", "logit_l2"} <= set(scores["model"])
    assert {"price", "reddit", "price_reddit", "minus_direction"} <= set(scores["set"])
    assert scores.groupby("model")["n"].nunique().eq(1).all()  # every set scored on the same days
    contrasts = pd.read_csv(tmp_path / "out" / "MARKET_drawdown_contrasts.csv")
    assert len(contrasts[(contrasts["set"] == "price_reddit") & (contrasts["versus"] == "price")]) == 6
    with pytest.raises(SystemExit):
        ab.run(ab.build_parser().parse_args(common + ["--end", "2026-11-01"]))
    with pytest.raises(SystemExit):
        ab.run(ab.build_parser().parse_args(common + ["--test-start", "2025-11-01"]))
