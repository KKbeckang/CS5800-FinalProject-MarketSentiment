"""Tests for src/lead_lag.py on simulated series where the true answer is known.

The main risk is calling a pure echo of prices a leading signal, so the hard cases
below are echoes that do predict returns until past returns are held constant.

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

import lead_lag as ll  # noqa: E402

N = 1500


def _dates(n: int = N) -> pd.DatetimeIndex:
    return pd.bdate_range("2019-01-01", periods=n)


def _ar1(rng: np.random.Generator, phi: float, n: int = N) -> np.ndarray:
    out = np.zeros(n)
    noise = rng.standard_normal(n)
    for t in range(1, n):
        out[t] = phi * out[t - 1] + noise[t]
    return out


def test_leading_index_is_called_leading():
    rng = np.random.default_rng(1)
    x = _ar1(rng, 0.5)
    r = np.r_[0, 0.3 * x[:-1]] + rng.standard_normal(N)
    index, returns = pd.Series(x, _dates()), pd.Series(r, _dates())
    fwd, rev = ll.forward_test(index, returns), ll.reverse_test(index, returns)
    assert fwd["p"] < 0.001 and fwd["coef_sum"] > 0
    assert ll.classify(fwd["p"], rev["p"]) == "leading"


def test_pure_echo_is_called_echo():
    rng = np.random.default_rng(2)
    r = rng.standard_normal(N)
    x = np.zeros(N)
    for t in range(1, N):
        x[t] = 0.5 * x[t - 1] + 0.8 * r[t - 1] + rng.standard_normal()
    index, returns = pd.Series(x, _dates()), pd.Series(r, _dates())
    fwd, rev = ll.forward_test(index, returns), ll.reverse_test(index, returns)
    assert rev["p"] < 0.001
    assert ll.classify(fwd["p"], rev["p"]) == "echo"


def test_two_way_feedback_is_called_feedback():
    rng = np.random.default_rng(3)
    r, x = np.zeros(N), np.zeros(N)
    for t in range(1, N):
        x[t] = 0.3 * x[t - 1] + 0.5 * r[t - 1] + rng.standard_normal()
        r[t] = 0.3 * x[t - 1] + rng.standard_normal()
    index, returns = pd.Series(x, _dates()), pd.Series(r, _dates())
    assert ll.classify(ll.forward_test(index, returns)["p"], ll.reverse_test(index, returns)["p"]) == "feedback"


def test_unrelated_series_are_called_none():
    rng = np.random.default_rng(4)
    index, returns = pd.Series(_ar1(rng, 0.5), _dates()), pd.Series(rng.standard_normal(N), _dates())
    assert ll.classify(ll.forward_test(index, returns)["p"], ll.reverse_test(index, returns)["p"]) == "none"


def test_echo_of_a_reversal_only_looks_predictive_without_controls():
    """Returns reverse, and the index just copies today's return: no information of its own."""
    rng = np.random.default_rng(5)
    r = np.zeros(N)
    for t in range(1, N):
        r[t] = -0.3 * r[t - 1] + rng.standard_normal()
    index = pd.Series(r + 0.5 * rng.standard_normal(N), _dates())
    returns = pd.Series(r, _dates())
    no_controls = pd.DataFrame({"constant_like": np.ones(N)}, _dates()).iloc[:, :0]
    assert ll.forward_test(index, returns, controls=no_controls)["p"] < 0.001, "the trap should exist"
    assert ll.forward_test(index, returns)["p"] > 0.05, "controls should remove it"


def test_echo_of_a_move_weeks_ago_needs_the_long_controls():
    """Posts reflect a move from 5 to 15 days ago, and the 20-day return predicts reversal."""
    rng = np.random.default_rng(6)
    n = 4000
    r = np.zeros(n)
    for t in range(20, n):
        r[t] = -0.08 * r[t - 20:t].sum() + rng.standard_normal()
    returns = pd.Series(r, _dates(n))
    delayed = returns.rolling(11).mean().shift(5)
    index = delayed + 0.2 * pd.Series(rng.standard_normal(n), _dates(n))
    short_only = ll.price_controls(returns, windows=(1,))
    assert ll.forward_test(index, returns, controls=short_only)["p"] < 0.01, "the trap should exist"
    assert ll.forward_test(index, returns)["p"] > 0.05, "the 20-day control should remove it"


def test_overlapping_horizons_do_not_inflate_false_positives():
    """A persistent index with no real link: the plain OLS test over-rejects and Newey-West should not."""
    rejected_hac, rejected_plain = 0, 0
    sims = 150
    for seed in range(sims):
        rng = np.random.default_rng(100 + seed)
        n = 800
        index = pd.Series(_ar1(rng, 0.95, n), _dates(n))
        returns = pd.Series(rng.standard_normal(n), _dates(n))
        rejected_hac += ll.forward_test(index, returns, horizon=20)["p"] < 0.05
        data = pd.DataFrame({"y": ll.future_return(returns, 20), "x": index}).dropna()
        plain = ll.sm.OLS(data["y"], ll.sm.add_constant(data["x"])).fit()
        rejected_plain += plain.pvalues["x"] < 0.05
    assert rejected_plain / sims > 0.35
    assert rejected_hac / sims < 0.20


def test_future_values_never_enter_the_controls():
    rng = np.random.default_rng(7)
    returns = pd.Series(rng.standard_normal(200), _dates(200))
    changed = returns.copy()
    changed.iloc[150:] = 99.0
    a, b = ll.price_controls(returns), ll.price_controls(changed)
    pd.testing.assert_frame_equal(a.iloc[:150], b.iloc[:150])


def test_future_extremes_use_only_later_closes_and_finished_windows():
    close = pd.Series([100.0, 90.0, 120.0, 100.0, 100.0], _dates(5))
    extremes = ll.future_extremes(close, horizon=2)
    assert abs(extremes["max_drawdown"].iloc[0] - (-0.10)) < 1e-9  # today's close is not in the window
    assert abs(extremes["max_runup"].iloc[0] - 0.20) < 1e-9
    assert extremes.iloc[-2:].isna().all().all()  # not enough days left


def test_event_test_finds_a_real_signal_and_ignores_noise():
    rng = np.random.default_rng(8)
    n = 900
    x = _ar1(rng, 0.3, n)
    event = pd.Series(rng.random(n) < 1 / (1 + np.exp(1.5 - 1.2 * x)), _dates(n)).astype(float)
    controls = pd.DataFrame({"c": rng.standard_normal(n)}, _dates(n))
    real = ll.event_shift_test(event, pd.Series(x, _dates(n)), controls, n_shifts=100)
    noise = ll.event_shift_test(event, pd.Series(_ar1(rng, 0.3, n), _dates(n)), controls, n_shifts=100)
    assert real["p"] < 0.05 and noise["p"] > 0.05


def test_event_test_reports_nothing_when_there_are_no_events():
    n = 300
    result = ll.event_shift_test(pd.Series(0.0, _dates(n)), pd.Series(np.arange(n, dtype=float), _dates(n)),
                                 pd.DataFrame({"c": np.arange(n, dtype=float) % 7}, _dates(n)), n_shifts=10)
    assert np.isnan(result["p"]) and result["events"] == 0
