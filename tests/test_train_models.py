"""Tests for src/train_models.py: time ordering, leakage, and whether it can find a real signal.

Run from the repository root:
    python -m pytest -q tests
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import train_models as tm  # noqa: E402


def _prices(n: int = 300, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(0.01 * rng.standard_normal(n)))
    return pd.DataFrame({"adj_close": close, "volume": rng.integers(1_000, 2_000, n).astype(float)},
                        pd.bdate_range("2020-01-01", periods=n))


def test_splits_keep_time_order_and_the_embargo():
    n, embargo = 300, 20
    folds = list(tm.walk_forward_splits(n, min_train=100, val_size=50, embargo=embargo))
    assert folds
    for train, val in folds:
        assert train.max() + embargo < val.min(), "a training outcome would overlap the validation block"
    covered = np.concatenate([val for _, val in folds])
    assert len(covered) == len(set(covered)) and covered.max() == n - 1  # each day is scored at most once


def test_training_outcomes_are_finished_before_validation_starts():
    horizon = 20
    for train, val in tm.walk_forward_splits(200, min_train=50, val_size=30, embargo=horizon):
        assert train.max() + horizon < val.min()


def test_price_features_do_not_see_the_future():
    prices = _prices()
    changed = prices.copy()
    changed.iloc[200:, changed.columns.get_loc("adj_close")] *= 3
    a, b = tm.price_features(prices), tm.price_features(changed)
    pd.testing.assert_frame_equal(a.iloc[:200], b.iloc[:200])


def test_target_marks_events_and_leaves_unfinished_days_missing():
    close = pd.Series([100.0, 99.0, 90.0, 100.0, 100.0, 100.0], pd.bdate_range("2021-01-04", periods=6))
    target = tm.make_target(close, "drawdown", threshold=0.05, horizon=2)
    assert target.iloc[0] == 1.0 and target.iloc[2] == 0.0
    assert target.iloc[-2:].isna().all()
    rebound = tm.make_target(close, "rebound", threshold=0.05, horizon=2)
    assert rebound.iloc[2] == 1.0


def test_groups_use_finbert_as_tone_when_available_and_skip_what_is_missing():
    available = {"gain_share_z", "log_posts_z", "greed_z", "fear_z", "coverage_z", "vader_z"}
    groups = tm.feature_groups(available, ["ret_1"])
    assert "price_finbert" not in groups and "vader_z" in groups["tone_gain"]
    with_finbert = tm.feature_groups(available | {"finbert_z"}, ["ret_1"])
    assert "finbert_z" in with_finbert["tone_gain"]
    assert set(with_finbert["tone_gain"]) < set(with_finbert["tone_gain_direction"])  # nested


def test_finds_a_real_signal_and_not_noise():
    rng = np.random.default_rng(2)
    n = 900
    signal = rng.standard_normal(n)
    y = (rng.random(n) < 1 / (1 + np.exp(1.0 - 1.5 * signal))).astype(float)
    noise = rng.standard_normal(n)
    model = tm.make_models(0)["logit_l2"]
    real = tm.out_of_fold_scores(signal[:, None], y, model, 200, 100, 20)
    fake = tm.out_of_fold_scores(noise[:, None], y, model, 200, 100, 20)
    table = tm.score_table(y, {("real", "logit_l2"): real, ("fake", "logit_l2"): fake}).set_index("group")
    assert table.loc["real", "roc_auc"] > 0.7
    assert abs(table.loc["fake", "roc_auc"] - 0.5) < 0.08

    better = tm.block_bootstrap_diff(y, real, fake)
    assert better["low"] > 0
    same = tm.block_bootstrap_diff(y, fake, tm.out_of_fold_scores(rng.standard_normal((n, 1)), y, model, 200, 100, 20))
    assert same["low"] < 0 < same["high"]


def test_every_model_runs_and_a_fold_with_one_class_is_skipped():
    rng = np.random.default_rng(3)
    n = 200
    x = rng.standard_normal((n, 3))
    y = (rng.random(n) < 0.3).astype(float)
    y[:60] = 0.0  # the first training window has no events
    for name, model in tm.make_models(0).items():
        scores = tm.out_of_fold_scores(x, y, model, min_train=40, val_size=30, embargo=10)
        assert np.isnan(scores[:50]).all(), name
        assert np.isfinite(scores[-30:]).all(), name


def test_bootstrap_reports_nothing_when_a_class_is_missing():
    result = tm.block_bootstrap_diff(np.zeros(100), np.arange(100.0), np.arange(100.0))
    assert np.isnan(result["diff"])
