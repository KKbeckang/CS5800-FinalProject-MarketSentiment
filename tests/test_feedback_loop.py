"""Tests for the exploratory feedback-loop script (simulated data, no files)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import feedback_loop as fl  # noqa: E402


def test_abnormal_volume_baseline_leaves_out_the_day_itself():
    volume = pd.Series([100.0] * 25 + [1000.0], index=pd.bdate_range("2021-01-04", periods=26))
    jump = fl.abnormal_volume(volume)
    assert jump.iloc[-1] == pytest.approx(np.log(10))
    assert jump.iloc[-2] == pytest.approx(0.0)  # the jump does not reach back into earlier days
    assert jump.iloc[:20].isna().all()  # no full baseline yet


def test_bull_share_is_missing_on_days_without_a_known_direction():
    table = pd.DataFrame({"bull_gain": [2, 0], "bull_loss": [1, 0], "known": [4, 0]})
    share = fl.bull_share(table)
    assert share.iloc[0] == pytest.approx(0.75)
    assert np.isnan(share.iloc[1])


@pytest.mark.parametrize("outcome", fl.OUTCOMES)
def test_controls_are_not_collinear(outcome):
    # For next_return the own lags are past returns, so ret_1 and ret_5 would repeat them.
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2021-01-04", periods=200)
    prices = pd.DataFrame({"adj_close": 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 200))),
                           "volume": rng.integers(500_000, 2_000_000, 200)}, index=dates)
    market = pd.Series(rng.normal(0, 0.01, 200), index=dates)
    known = rng.integers(1, 10, 200)
    bull_gain = rng.integers(0, known + 1)
    table = pd.DataFrame({"bull_gain": bull_gain, "bull_loss": rng.integers(0, known - bull_gain + 1), "known": known},
                         index=dates)
    rows, _ = fl.stock_frames(table, prices, market, outcome)
    design = rows.drop(columns="y").dropna()
    assert len(design) > 100
    assert np.linalg.matrix_rank(design.to_numpy()) == design.shape[1]


def _panel(link: float, seed: int, stocks: int = 4, days: int = 400):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=days)
    rows, index = {}, {}
    for k in range(stocks):
        x = np.zeros(days)
        for t in range(1, days):
            x[t] = 0.5 * x[t - 1] + rng.normal()
        y_next = link * x + rng.normal(size=days)  # tomorrow's outcome, aligned with today's index
        own = np.roll(y_next, 1)
        own[0] = np.nan
        rows[f"S{k}"] = pd.DataFrame({"y": y_next, "own_lag0": own}, index=dates)
        index[f"S{k}"] = pd.Series(x, index=dates)
    return rows, index


def test_a_real_next_day_link_is_found_and_independent_series_are_not():
    rows, index = _panel(link=0.5, seed=1)
    linked = fl.feedback_test(rows, index, n_shifts=99, min_shift=20)
    assert linked["coef"] > 0.3 and linked["p"] <= 0.02
    rows, index = _panel(link=0.0, seed=2)
    unlinked = fl.feedback_test(rows, index, n_shifts=99, min_shift=20)
    assert unlinked["p"] > 0.05


def test_the_script_refuses_the_test_year(tmp_path):
    args = fl.build_parser().parse_args(["--end", "2026-11-01", "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        fl.run(args)
