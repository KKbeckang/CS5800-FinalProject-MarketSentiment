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
    assert "tone_gain_split_fear" not in with_finbert  # no parts of fear in this table


def test_split_fear_group_replaces_fear_with_its_parts_and_nests_the_baseline():
    available = {"gain_share_z", "log_posts_z", "greed_z", "fear_z", "coverage_z", "finbert_z", "bull_loss_share_z", "bear_gain_share_z"}
    groups = tm.feature_groups(available, ["ret_1"])
    split = set(groups["tone_gain_split_fear"])
    assert {"bull_loss_share_z", "bear_gain_share_z"} < split and "fear_z" not in split  # the sum would be redundant
    assert set(groups["tone_gain"]) < split
    assert "bull_loss_share_z" not in groups["tone_gain_direction"]  # the main contrast stays as it was


def test_every_model_gives_the_same_scores_when_run_again():
    rng = np.random.default_rng(4)
    x = rng.standard_normal((300, 6))
    y = (x[:, 0] + rng.standard_normal(300) > 0).astype(float)
    first, second = tm.make_models(7), tm.make_models(7)
    for name in first:
        scores = [tm.out_of_fold_scores(x, y, models[name], 100, 50, 5) for models in (first, second)]
        assert np.array_equal(scores[0], scores[1], equal_nan=True), f"{name} is not reproducible"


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


def test_date_splits_never_put_one_day_on_both_sides():
    dates = np.repeat(pd.bdate_range("2021-01-04", periods=120).to_numpy(), 3)  # three stocks each day
    folds = list(tm.date_splits(dates, min_train=30, val_size=20, embargo=10))
    assert folds
    for train, val in folds:
        assert dates[train].max() < dates[val].min()
        days = np.unique(dates)
        gap = np.searchsorted(days, dates[val].min()) - np.searchsorted(days, dates[train].max())
        assert gap > 10, "the embargo must be counted in days, not rows"


def test_single_series_splits_match_panel_splits_with_one_stock():
    dates = pd.bdate_range("2021-01-04", periods=150).to_numpy()
    by_row = list(tm.walk_forward_splits(150, 40, 25, 20))
    by_date = list(tm.date_splits(dates, 40, 25, 20))
    assert len(by_row) == len(by_date)
    for (a_train, a_val), (b_train, b_val) in zip(by_row, by_date):
        assert (a_train == b_train).all() and (a_val == b_val).all()


def test_test_year_mode_fits_once_before_the_embargo_and_scores_only_the_test_year():
    dates = np.repeat(pd.bdate_range("2024-01-01", periods=300).to_numpy(), 2)  # two stocks each day
    test_start = np.datetime64("2024-11-01")
    (train, val), = tm.holdout_split(dates, test_start, embargo=20)
    assert set(val) == set(np.flatnonzero(dates >= test_start))
    days = np.unique(dates)
    gap = np.searchsorted(days, dates[val].min()) - np.searchsorted(days, dates[train].max())
    assert gap == 21, "20 whole days must lie between the last training day and the test year"

    rng = np.random.default_rng(6)
    x = rng.standard_normal((len(dates), 2))
    y = (x[:, 0] + rng.standard_normal(len(dates)) > 0).astype(float)
    scores = tm.out_of_fold_scores(x, y, tm.make_models(0)["logit_l2"], 100, 50, 20, dates=dates, test_start=test_start)
    assert np.isfinite(scores[val]).all() and np.isnan(np.delete(scores, val)).all()


def test_svm_training_rows_are_capped():
    rng = np.random.default_rng(4)
    n = 600
    x = rng.standard_normal((n, 2))
    y = (x[:, 0] + rng.standard_normal(n) > 0).astype(float)

    class Spy(tm.SVC):
        sizes: list[int] = []

        def fit(self, X, y, sample_weight=None):
            Spy.sizes.append(len(X))
            return super().fit(X, y, sample_weight)

    tm.out_of_fold_scores(x, y, Spy(), 100, 100, 10, max_train_rows=50, seed=1)
    assert Spy.sizes and max(Spy.sizes) == 50


def test_calibration_compares_predicted_and_observed_and_skips_the_svm():
    y = np.array([0, 0, 0, 1, 1, 1], dtype=float)
    probabilities = np.array([0.05, 0.05, 0.15, 0.95, 0.95, 0.85])
    table = tm.calibration_table(y, {("g", "logit_l2"): probabilities, ("g", tm.SVM): probabilities}, bins=10)
    assert set(table["model"]) == {"logit_l2"} and table["n"].sum() == 6
    assert table.loc[table["bin"] == 9, "observed"].iloc[0] == 1.0
    assert tm.calibration_table(y, {("g", tm.SVM): probabilities}).empty


def test_panel_bootstrap_resamples_whole_days():
    rng = np.random.default_rng(5)
    days = 200
    dates = np.repeat(np.arange(days), 5)
    y = (rng.random(len(dates)) < 0.3).astype(float)
    signal = y + 0.5 * rng.standard_normal(len(y))
    noise = rng.standard_normal(len(y))
    result = tm.block_bootstrap_diff(y, signal, noise, n_boot=200, dates=dates)
    assert result["low"] > 0 and result["n"] == len(y)
    same = tm.block_bootstrap_diff(y, noise, rng.standard_normal(len(y)), n_boot=200, dates=dates)
    assert same["low"] < 0 < same["high"]


def _write_inputs(folder: Path, tickers: list[str], days: int = 500) -> Path:
    """Price files and an index table for the command-line tests."""
    prices = folder / "prices"
    prices.mkdir()
    dates = pd.bdate_range("2021-01-04", periods=days)
    rows = []
    for k, ticker in enumerate(["SPY"] + tickers):
        rng = np.random.default_rng(10 + k)
        close = 100 * np.exp(np.cumsum(0.02 * rng.standard_normal(days)))
        pd.DataFrame({"date": dates, "open": close, "high": close, "low": close, "close": close, "adj_close": close,
                      "volume": rng.integers(1_000, 2_000, days)}).to_csv(prices / f"{ticker}.csv", index=False)
    pd.DataFrame({"date": dates, "open": 20.0, "high": 20.0, "low": 20.0, "close": 20 + np.arange(days) % 7,
                  "adj_close": 20.0, "volume": 0}).to_csv(prices / "^VIX.csv", index=False)
    for k, scope in enumerate(["MARKET"] + tickers):
        rng = np.random.default_rng(50 + k)
        columns = {c: rng.standard_normal(days) for c in ["greed_z", "fear_z", "coverage_z", "gain_share_z", "log_posts_z", "vader_z", "finbert_z"]}
        rows.append(pd.DataFrame({"trade_date": dates, "scope": scope, "posts": 3, **columns}))
    path = folder / "index.parquet"
    pd.concat(rows, ignore_index=True).to_parquet(path, index=False)
    return path


def _common_args(tmp_path: Path, index: Path) -> list[str]:
    return ["--index", str(index), "--prices", str(tmp_path / "prices"), "--out", str(tmp_path / "out"),
            "--min-train", "100", "--val-size", "60", "--threshold", "0.08"]


def test_command_line_runs_on_one_scope_and_on_a_panel(tmp_path):
    index = _write_inputs(tmp_path, ["AAA", "BBB"])
    common = _common_args(tmp_path, index)
    assert tm.run(tm.build_parser().parse_args(common + ["--scope", "MARKET", "--price-ticker", "SPY"])) == 0
    assert tm.run(tm.build_parser().parse_args(common + ["--pool"])) == 0
    for label in ("MARKET", "PANEL"):
        scores = pd.read_csv(tmp_path / "out" / f"{label}_drawdown_scores.csv")
        assert {"price", "price_direction", "price_finbert", "tone_gain", "tone_gain_direction"} <= set(scores["group"])
        assert scores["roc_auc"].notna().any()
        contrasts = pd.read_csv(tmp_path / "out" / f"{label}_drawdown_contrasts.csv")
        main = contrasts[(contrasts["group"] == "tone_gain_direction") & (contrasts["versus"] == "tone_gain")]
        assert len(main) == 4
        assert len(pd.read_csv(tmp_path / "out" / f"{label}_drawdown_calibration.csv"))
    # Noise should not look like a signal: every model near chance on this random data.
    panel = pd.read_csv(tmp_path / "out" / "PANEL_drawdown_scores.csv")
    assert panel["n"].max() > pd.read_csv(tmp_path / "out" / "MARKET_drawdown_scores.csv")["n"].max()


def test_command_line_test_year_mode_scores_only_days_from_the_start(tmp_path):
    index = _write_inputs(tmp_path, ["AAA"])
    args = _common_args(tmp_path, index) + ["--scope", "MARKET", "--price-ticker", "SPY", "--test-start", "2022-06-01"]
    assert tm.run(tm.build_parser().parse_args(args)) == 0
    table, _ = tm.load_design(tm.build_parser().parse_args(args))
    in_test = (table["target_drawdown"].notna() & (table.index >= pd.Timestamp("2022-06-01"))).sum()
    scores = pd.read_csv(tmp_path / "out" / "MARKET_drawdown_scores.csv")
    assert 0 < in_test < len(table) and (scores["n"] == in_test).all()


def test_groups_treat_volume_as_a_price_feature(tmp_path):
    index = _write_inputs(tmp_path, ["AAA"], days=300)
    args = tm.build_parser().parse_args(_common_args(tmp_path, index) + ["--scope", "AAA", "--price-ticker", "AAA"])
    _, groups = tm.load_design(args)
    assert "volume_z" in groups["price"] and "greed_z" not in groups["price"]
    assert "log_vix" in groups["price"]


def test_bootstrap_reports_nothing_when_a_class_is_missing():
    result = tm.block_bootstrap_diff(np.zeros(100), np.arange(100.0), np.arange(100.0))
    assert np.isnan(result["diff"])


def test_volatility_threshold_scales_with_past_volatility_only():
    prices = _prices()
    vol = tm.price_features(prices)["vol"]
    args = tm.build_parser().parse_args(["--vol-threshold", "1.25"])
    threshold = tm.event_threshold(vol, args)
    assert np.allclose(threshold.dropna(), 1.25 * vol.dropna() * np.sqrt(20))
    assert tm.event_threshold(vol, tm.build_parser().parse_args([])) == 0.05
    # A per-day threshold: the same fall is an event on a calm day and not on a wild one.
    close = pd.Series([100.0, 100.0, 94.0, 94.0], pd.bdate_range("2021-01-04", periods=4))
    per_day = pd.Series([0.05, 0.10, 0.05, 0.05], close.index)
    assert list(tm.make_target(close, "drawdown", per_day, horizon=1).iloc[:2]) == [0.0, 0.0]
    assert tm.make_target(close, "drawdown", per_day, horizon=2).iloc[0] == 1.0
    assert tm.make_target(close, "drawdown", per_day, horizon=2).iloc[1] == 0.0


def test_command_line_can_leave_out_a_window_of_days(tmp_path):
    index = _write_inputs(tmp_path, ["AAA"])
    args = _common_args(tmp_path, index) + ["--scope", "MARKET", "--price-ticker", "SPY",
                                            "--exclude", "2021-06-01", "2021-08-01"]
    table, _ = tm.load_design(tm.build_parser().parse_args(args))
    assert not ((table.index >= "2021-06-01") & (table.index < "2021-08-01")).any()
    assert (table.index < "2021-06-01").any() and (table.index >= "2021-08-01").any()
    assert tm.run(tm.build_parser().parse_args(args)) == 0
