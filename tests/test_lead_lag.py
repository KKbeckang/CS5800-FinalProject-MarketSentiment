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


def test_shifted_p_values_hold_their_size_where_newey_west_does_not():
    """Independent series, a short sample, many lags: this is what the PoC window looks like."""
    sims, n, lags = 40, 189, 20
    rejected_shift, rejected_nw = 0, 0
    for seed in range(sims):
        rng = np.random.default_rng(1000 + seed)
        dates = _dates(n + 80)
        returns = pd.Series(rng.standard_normal(n + 80), dates)
        index = pd.Series(_ar1(rng, 0.3, n + 80), dates).iloc[80:]
        rejected_nw += ll.reverse_test(index, returns, lags=lags)["p"] < 0.05
        p = ll.shift_p_value(lambda s: ll.reverse_test(s, returns, lags=lags)["stat"], index, n_shifts=30, seed=seed)
        rejected_shift += p < 0.05
    assert rejected_nw / sims > 0.8, "the problem this guards against should show here"
    assert rejected_shift / sims < 0.15


def test_shifted_p_values_still_find_real_links_and_clear_pure_echoes():
    rng = np.random.default_rng(11)
    n = 800
    x = _ar1(rng, 0.5, n)
    leading_returns = pd.Series(np.r_[0, 0.4 * x[:-1]] + rng.standard_normal(n), _dates(n))
    index = pd.Series(x, _dates(n))
    assert ll.shift_p_value(lambda s: ll.forward_test(s, leading_returns)["stat"], index, n_shifts=60) < 0.05

    r = np.zeros(n)
    for t in range(1, n):
        r[t] = -0.3 * r[t - 1] + rng.standard_normal()
    echo = pd.Series(r + 0.5 * rng.standard_normal(n), _dates(n))
    returns = pd.Series(r, _dates(n))
    assert ll.shift_p_value(lambda s: ll.forward_test(s, returns)["stat"], echo, n_shifts=60) > 0.05


def test_short_series_gets_no_shift_p_value():
    index = pd.Series(np.arange(100.0), _dates(100))
    assert np.isnan(ll.shift_p_value(lambda s: 1.0, index, n_shifts=5))


def test_p_value_stops_at_what_the_series_can_support():
    """209 days allow 89 shifts, so asking for 300 must not report anything finer than 1/90."""
    index = pd.Series(np.arange(209.0), _dates(209))
    shifts = ll.distinct_shifts(209, 300)
    assert len(shifts) == 89 and len(set(shifts)) == 89
    # Only the real series starts at zero, so nothing moved in time matches it.
    assert ll.shift_p_value(lambda s: -abs(s.iloc[0]), index, n_shifts=300) == 1 / 90
    assert len(ll.distinct_shifts(1700, 300)) == 300


def test_verdict_uses_the_bic_lag_and_corrects_across_columns():
    def row(column, lags, fp, rp, fb, rb):
        return {"column": column, "lags": lags, "forward_p": fp, "reverse_p": rp, "forward_coef_sum": 0.1,
                "reverse_coef_sum": 0.2, "forward_bic": fb, "reverse_bic": rb, "n": 100}

    granger = pd.DataFrame([
        # A lucky p-value at a lag that BIC does not prefer must not decide the verdict.
        row("a", 1, 0.50, 0.001, -10, -10), row("a", 20, 0.001, 0.50, 5, 5),
        row("b", 1, 0.001, 0.50, -10, -10), row("b", 20, 0.50, 0.50, 5, 5),
    ])
    table = ll.verdict_table(granger).set_index("column")
    assert table.loc["a", "verdict"] == "echo" and table.loc["a", "forward_lags"] == 1
    assert table.loc["b", "verdict"] == "leading"
    assert table.loc["a", "reverse_p_holm"] == 0.002  # two columns, so the smallest p doubles


def _panel(seed: int, leading: bool, stocks: int = 30, n: int = 500):
    """Stocks that share a market factor. The index either predicts each stock or just follows it."""
    rng = np.random.default_rng(seed)
    dates = _dates(n)
    market = pd.Series(rng.standard_normal(n), dates)
    index_by_ticker, returns_by_ticker = {}, {}
    for i in range(stocks):
        own = rng.standard_normal(n)
        x = np.zeros(n)
        if leading:
            x = _ar1(rng, 0.5, n)
            own = own + np.r_[0, 0.4 * x[:-1]]
        else:
            for t in range(1, n):
                x[t] = 0.5 * x[t - 1] + 0.8 * own[t - 1] + rng.standard_normal()
        returns_by_ticker[f"S{i}"] = market + pd.Series(own, dates)
        index_by_ticker[f"S{i}"] = pd.Series(x, dates)
    return index_by_ticker, returns_by_ticker, market


def test_panel_tells_leading_from_echo():
    lead = ll.panel_tests(*_panel(1, leading=True, stocks=10), horizon=1, n_shifts=39)
    assert lead["forward_coef"] > 0 and ll.classify(lead["forward_p"], lead["reverse_p"]) == "leading"
    echo = ll.panel_tests(*_panel(2, leading=False, stocks=10), horizon=1, n_shifts=39)
    assert ll.classify(echo["forward_p"], echo["reverse_p"]) == "echo"
    assert echo["stocks"] == 10


def test_panel_statistic_stays_sensible_with_few_stocks():
    """Clustering by stock as well gave negative and huge Wald values on the real 9-stock panel."""
    for seed in range(5):
        rng = np.random.default_rng(3000 + seed)
        dates = _dates(209)
        market = pd.Series(rng.standard_normal(209), dates)
        returns = {f"S{i}": market + pd.Series(2 * rng.standard_normal(209), dates) for i in range(9)}
        index = {f"S{i}": pd.Series(_ar1(rng, 0.3, 209), dates) for i in range(9)}
        result = ll.panel_tests(index, returns, market, n_shifts=5)
        assert 0 <= result["reverse_stat"] < 20 and 0 <= result["forward_stat"] < 20


def test_panel_holds_its_size_with_few_stocks_and_days():
    sims, rejected_forward, rejected_reverse = 20, 0, 0
    for seed in range(sims):
        rng = np.random.default_rng(2000 + seed)
        dates = _dates(250)
        market = pd.Series(rng.standard_normal(250), dates)
        returns = {f"S{i}": market + pd.Series(2 * rng.standard_normal(250), dates) for i in range(5)}
        index = {f"S{i}": pd.Series(_ar1(rng, 0.3, 250), dates) for i in range(5)}
        result = ll.panel_tests(index, returns, market, n_shifts=24, seed=seed)
        rejected_forward += result["forward_p"] < 0.05
        rejected_reverse += result["reverse_p"] < 0.05
    assert rejected_forward / sims <= 0.2 and rejected_reverse / sims <= 0.2


def test_panel_too_short_gets_no_p_value():
    result = ll.panel_tests(*_panel(3, leading=False, stocks=3, n=100), n_shifts=5)
    assert np.isnan(result["forward_p"]) and np.isnan(result["reverse_p"])


def test_panel_is_not_fooled_by_an_index_that_only_tracks_the_market():
    """The index predicts tomorrow's market move, not any stock's move relative to the market."""
    rng = np.random.default_rng(3)
    n, dates = 600, _dates(600)
    signal = _ar1(rng, 0.5, n)
    market = pd.Series(np.r_[0, 0.5 * signal[:-1]] + rng.standard_normal(n), dates)
    index_by_ticker, returns_by_ticker = {}, {}
    for i in range(20):
        returns_by_ticker[f"S{i}"] = market + pd.Series(rng.standard_normal(n), dates)
        index_by_ticker[f"S{i}"] = pd.Series(signal + 0.2 * rng.standard_normal(n), dates)
    assert ll.panel_tests(index_by_ticker, returns_by_ticker, market, horizon=1, n_shifts=39)["forward_p"] > 0.05


def test_parts_of_fear_are_a_family_of_their_own():
    columns = ["trade_date", "greed_z", "fear_z", "bull_loss_share_z", "bear_gain_share_z", "bull_loss_share"]
    assert ll.column_families(columns) == {"": ["greed_z", "fear_z"], "fear_parts_": ["bull_loss_share_z", "bear_gain_share_z"]}
    assert ll.column_families(columns, ["fear_z"]) == {"": ["fear_z"]}
    assert list(ll.column_families(["greed_z", "fear_z"])) == [""]


def test_testing_the_parts_of_fear_leaves_the_main_results_alone(tmp_path):
    rng = np.random.default_rng(11)
    n = 260
    dates = _dates(n)
    pd.DataFrame({"date": dates, "adj_close": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))}).to_csv(tmp_path / "SPY.csv", index=False)
    table = pd.DataFrame({"trade_date": dates, "scope": "SPY", "greed_z": _ar1(rng, 0.5, n), "fear_z": _ar1(rng, 0.5, n)})
    parts = table.assign(bull_loss_share_z=_ar1(rng, 0.5, n), bear_gain_share_z=_ar1(rng, 0.5, n))

    def run_on(frame: pd.DataFrame, name: str) -> Path:
        path, out = tmp_path / f"{name}.parquet", tmp_path / name
        frame.to_parquet(path)
        args = ll.build_parser().parse_args(["--index", str(path), "--prices", str(tmp_path), "--out", str(out),
                                             "--start", "2019-01-01", "--shifts", "9", "--scope", "SPY"])
        assert ll.run(args) == 0
        return out

    without, with_parts = run_on(table, "without"), run_on(parts, "with_parts")
    for table_name in ("verdicts", "granger", "horizons", "events", "profile"):
        pd.testing.assert_frame_equal(pd.read_csv(without / f"SPY_{table_name}.csv"), pd.read_csv(with_parts / f"SPY_{table_name}.csv"))
    secondary = pd.read_csv(with_parts / "SPY_fear_parts_verdicts.csv")
    assert list(secondary["column"]) == ll.FEAR_PARTS and secondary["forward_p_holm"].notna().all()
    assert not (without / "SPY_fear_parts_verdicts.csv").exists()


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


def test_excluded_window_leaves_the_index_missing_there_and_nowhere_else(tmp_path):
    rng = np.random.default_rng(12)
    n = 300
    dates = _dates(n)
    pd.DataFrame({"date": dates, "adj_close": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))}).to_csv(tmp_path / "SPY.csv", index=False)
    path = tmp_path / "index.parquet"
    pd.DataFrame({"trade_date": dates, "scope": "SPY", "greed_z": _ar1(rng, 0.5, n)}).to_parquet(path)
    start, end = dates[100], dates[130]
    args = ll.build_parser().parse_args(["--index", str(path), "--prices", str(tmp_path), "--out", str(tmp_path / "out"),
                                         "--start", "2019-01-01", "--shifts", "9", "--scope", "SPY",
                                         "--exclude", f"{start:%Y-%m-%d}", f"{end:%Y-%m-%d}"])
    families, _, _ = ll.load_inputs(args)
    greed = families[""]["greed_z"]
    window = (greed.index >= start) & (greed.index < end)
    assert greed[window].isna().all() and greed[~window & greed.index.isin(dates)].notna().all()
    assert ll.run(args) == 0
    assert list(ll.outside(pd.DatetimeIndex(["2021-01-04", "2021-02-01", "2021-03-01"]), ["2021-01-01", "2021-03-01"])) == [False, False, True]
    assert ll.outside(dates, None).all()
