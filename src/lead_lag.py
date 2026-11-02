#!/usr/bin/env python3
"""Test whether an index leads the market or only echoes past prices.

Posts often come after the move they celebrate, so an index can look predictive
just because it stands in for past returns. Each index column is tested in both
directions, always with past returns and volatility held constant:

    forward   do lags of the index help predict future returns?
    reverse   do lags of returns help predict the index?

The two answers are not alternatives. The contrarian hypotheses expect the index
to follow prices, so a significant reverse test is no failure by itself. What
decides the verdict is whether the forward test survives the controls:

    leading    forward only
    feedback   both: the index follows prices and also adds information
    echo       reverse only: a lagging echo of prices
    none       neither

Forward tests at horizons above one day use overlapping returns, so they use
Newey-West standard errors, not the textbook F test. Yes/no outcomes (a large
drawdown or rebound) use a likelihood-ratio statistic whose null distribution comes
from circular shifts of the index, which keep its autocorrelation.

This shows predictive precedence, not causation. A common driver can still explain
a significant result.

By default only dates before the held-out test year are used.

Example
-------
    python src/lead_lag.py --index data/processed/index_daily.parquet --scope SPY

Output
------
    results/lead_lag/<scope>_granger.csv     both directions, for each column and lag order
    results/lead_lag/<scope>_horizons.csv    forward tests at each horizon, with Holm correction
    results/lead_lag/<scope>_events.csv      drawdown and rebound tests
    results/lead_lag/<scope>_profile.csv     correlation with returns from 20 days before to 20 after
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

CONTROL_WINDOWS = (1, 5, 20, 60)  # posts may celebrate moves that are weeks old
VOLATILITY_WINDOW = 20
LAG_ORDERS = (1, 5, 10, 20)
HORIZONS = (1, 5, 10, 20)
PROFILE_REACH = 20
ALPHA = 0.05


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def price_controls(returns: pd.Series, windows: tuple[int, ...] = CONTROL_WINDOWS) -> pd.DataFrame:
    """Past returns over several windows, plus volatility, all known at the close of day t."""
    controls = {f"ret_{w}": returns.rolling(w).sum() for w in windows}
    controls["vol"] = returns.rolling(VOLATILITY_WINDOW).std()
    return pd.DataFrame(controls)


def lags_of(series: pd.Series, first: int, last: int, name: str) -> pd.DataFrame:
    """Columns holding the series at t-first through t-last."""
    return pd.DataFrame({f"{name}_lag{k}": series.shift(k) for k in range(first, last + 1)})


def future_return(returns: pd.Series, horizon: int) -> pd.Series:
    """Log return from the close of day t to the close of day t+horizon."""
    return returns.rolling(horizon).sum().shift(-horizon)


def _fit_and_test(y: pd.Series, tested: pd.DataFrame, controls: pd.DataFrame, hac_lags: int) -> dict:
    """OLS with Newey-West errors, and a joint Wald test that the tested columns are all zero."""
    data = pd.concat([y.rename("y"), tested, controls], axis=1).dropna()
    design = sm.add_constant(data.drop(columns="y"), has_constant="add")
    fit = sm.OLS(data["y"], design).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    wald = fit.f_test(np.eye(design.shape[1])[[design.columns.get_loc(c) for c in tested.columns]])
    return {"stat": float(np.squeeze(wald.fvalue)), "p": float(wald.pvalue),
            "coef_sum": float(fit.params[list(tested.columns)].sum()), "n": int(fit.nobs), "bic": float(fit.bic)}


def forward_test(index: pd.Series, returns: pd.Series, lags: int = 1, horizon: int = 1,
                 controls: pd.DataFrame | None = None) -> dict:
    """Do lags of the index predict future returns, given past returns and volatility?"""
    controls = price_controls(returns) if controls is None else controls
    tested = lags_of(index, 0, lags - 1, "index")
    return _fit_and_test(future_return(returns, horizon), tested, controls, hac_lags=max(5, int(1.5 * horizon)))


def reverse_test(index: pd.Series, returns: pd.Series, lags: int = 1, sample: np.ndarray | None = None) -> dict:
    """Do lags of returns predict the index, given the index's own lags?"""
    tested = lags_of(returns, 1, lags, "ret")
    own = lags_of(index, 1, lags, "index")
    y = index if sample is None else index[sample]
    return _fit_and_test(y, tested, own, hac_lags=max(5, lags))


def classify(forward_p: float, reverse_p: float, alpha: float = ALPHA) -> str:
    leads, follows = forward_p < alpha, reverse_p < alpha
    if leads:
        return "feedback" if follows else "leading"
    return "echo" if follows else "none"


# ---------------------------------------------------------------------------
# Yes/no outcomes
# ---------------------------------------------------------------------------

def future_extremes(adj_close: pd.Series, horizon: int = 20) -> pd.DataFrame:
    """Lowest and highest close over the next `horizon` days, relative to today's close."""
    ahead = pd.concat([adj_close.shift(-k) for k in range(1, horizon + 1)], axis=1)
    ahead[ahead.isna().any(axis=1)] = np.nan  # the window has not finished yet
    return pd.DataFrame({"max_drawdown": ahead.min(axis=1) / adj_close - 1,
                         "max_runup": ahead.max(axis=1) / adj_close - 1})


def _likelihood_ratio(y: np.ndarray, x: np.ndarray, base: np.ndarray) -> float:
    """How much the index improves a logistic regression on the controls alone."""
    try:
        restricted = sm.Logit(y, base).fit(disp=0, maxiter=100)
        full = sm.Logit(y, np.column_stack([base, x])).fit(disp=0, maxiter=100)
    except (np.linalg.LinAlgError, ValueError):  # perfect separation on a small sample
        return float("nan")
    return float(2 * (full.llf - restricted.llf))


def event_shift_test(event: pd.Series, index: pd.Series, controls: pd.DataFrame, n_shifts: int = 500,
                     min_shift: int = 60, seed: int = 5800) -> dict:
    """Does the index predict a yes/no outcome, judged against circularly shifted copies of itself?

    Overlapping outcome windows make the usual test too confident. Shifting the index
    in time keeps its autocorrelation and breaks any real link to the outcome.
    """
    data = pd.concat([event.rename("event"), index.rename("index"), controls], axis=1).dropna()
    if data["event"].nunique() < 2 or len(data) <= 2 * min_shift:
        return {"stat": float("nan"), "p": float("nan"), "n": len(data), "events": int(data["event"].sum())}
    y = data["event"].to_numpy(dtype=float)
    x = data["index"].to_numpy(dtype=float)
    base = sm.add_constant(data[controls.columns].to_numpy(dtype=float), has_constant="add")
    observed = _likelihood_ratio(y, x, base)

    rng = np.random.default_rng(seed)
    shifts = rng.integers(min_shift, len(data) - min_shift, size=n_shifts)
    null = np.array([_likelihood_ratio(y, np.roll(x, s), base) for s in shifts])
    null = null[np.isfinite(null)]
    p = (1 + np.sum(null >= observed)) / (1 + len(null)) if len(null) and np.isfinite(observed) else float("nan")
    return {"stat": observed, "p": float(p), "n": len(data), "events": int(y.sum())}


# ---------------------------------------------------------------------------
# Result tables
# ---------------------------------------------------------------------------

def lead_lag_profile(index: pd.Series, returns: pd.Series, reach: int = PROFILE_REACH) -> pd.DataFrame:
    """Correlation of the index with returns k days later; k below zero means returns came first."""
    rows = []
    for k in range(-reach, reach + 1):
        both = pd.DataFrame({"x": index, "r": returns.shift(-k)}).dropna()
        rows.append({"k": k, "corr_return": both["x"].corr(both["r"]),
                     "corr_abs_return": both["x"].corr(both["r"].abs()), "n": len(both)})
    return pd.DataFrame(rows)


def granger_table(columns: dict[str, pd.Series], returns: pd.Series, controls: pd.DataFrame,
                  lag_orders=LAG_ORDERS) -> pd.DataFrame:
    """Both directions for each column and lag order, on one common sample so BIC is comparable."""
    rows = []
    for name, index in columns.items():
        # Blank the days the longest lag order needs for its own history, for every lag order.
        usable = index.dropna().index[max(lag_orders):]
        common = returns.index.isin(usable)
        for lags in lag_orders:
            fwd = forward_test(index, returns, lags=lags, controls=controls[common])
            rev = reverse_test(index, returns, lags=lags, sample=common)
            rows.append({"column": name, "lags": lags, "forward_p": fwd["p"], "reverse_p": rev["p"],
                         "forward_coef_sum": fwd["coef_sum"], "reverse_coef_sum": rev["coef_sum"],
                         "forward_bic": fwd["bic"], "reverse_bic": rev["bic"], "n": fwd["n"],
                         "verdict": classify(fwd["p"], rev["p"])})
    return pd.DataFrame(rows)


def horizon_table(columns: dict[str, pd.Series], returns: pd.Series, controls: pd.DataFrame,
                  horizons=HORIZONS) -> pd.DataFrame:
    """Forward tests at each horizon, with Holm correction across every test in the table."""
    rows = []
    for name, index in columns.items():
        for horizon in horizons:
            result = forward_test(index, returns, horizon=horizon, controls=controls)
            rows.append({"column": name, "horizon": horizon, "coef": result["coef_sum"], "p": result["p"], "n": result["n"]})
    table = pd.DataFrame(rows)
    usable = table["p"].notna()
    table["p_holm"] = np.nan
    if usable.any():
        table.loc[usable, "p_holm"] = multipletests(table.loc[usable, "p"], method="holm")[1]
    return table


def event_table(columns: dict[str, pd.Series], adj_close: pd.Series, controls: pd.DataFrame, drawdown: float,
                runup: float, horizon: int, n_shifts: int) -> pd.DataFrame:
    extremes = future_extremes(adj_close, horizon)
    events = {"drawdown": (extremes["max_drawdown"] <= -drawdown).where(extremes["max_drawdown"].notna()),
              "rebound": (extremes["max_runup"] >= runup).where(extremes["max_runup"].notna())}
    rows = []
    for name, index in columns.items():
        for event_name, event in events.items():
            rows.append({"column": name, "event": event_name, **event_shift_test(event, index, controls, n_shifts)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def controls_with_vix(returns: pd.Series, prices_folder: Path) -> pd.DataFrame:
    """Price controls, plus the VIX level when its file is there."""
    controls = price_controls(returns)
    vix_path = prices_folder / "^VIX.csv"
    if vix_path.exists():
        vix = pd.read_csv(vix_path, parse_dates=["date"], index_col="date")["close"]
        controls["log_vix"] = np.log(vix).reindex(returns.index)
    return controls


def load_inputs(args: argparse.Namespace) -> tuple[dict[str, pd.Series], pd.Series, pd.Series]:
    table = pd.read_parquet(args.index)
    table = table[table["scope"] == args.scope].set_index("trade_date").sort_index()
    prices = pd.read_csv(Path(args.prices) / f"{args.price_ticker or args.scope}.csv",
                         parse_dates=["date"], index_col="date")
    adj_close = prices["adj_close"]
    # Controls and returns need history from before the window, so only the index is cut to it.
    returns = np.log(adj_close).diff()
    in_window = (table.index >= pd.Timestamp(args.start)) & (table.index < pd.Timestamp(args.end))
    names = args.columns or [c for c in table.columns if c.endswith("_z")]
    columns = {name: table.loc[in_window, name].reindex(returns.index) for name in names}
    return columns, returns, adj_close


def run(args: argparse.Namespace) -> int:
    columns, returns, adj_close = load_inputs(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    controls = controls_with_vix(returns, Path(args.prices))
    granger = granger_table(columns, returns, controls)
    horizons = horizon_table(columns, returns, controls)
    events = event_table(columns, adj_close, controls, args.drawdown, args.runup, args.event_horizon, args.shifts)
    first = next(iter(columns.values()))
    profile = pd.concat([lead_lag_profile(index, returns).assign(column=name) for name, index in columns.items()])

    granger.to_csv(out / f"{args.scope}_granger.csv", index=False)
    horizons.to_csv(out / f"{args.scope}_horizons.csv", index=False)
    events.to_csv(out / f"{args.scope}_events.csv", index=False)
    profile.to_csv(out / f"{args.scope}_profile.csv", index=False)

    log(f"{args.scope}: {first.notna().sum()} days of index, {args.start} to {args.end}.")
    log(granger.to_string(index=False, float_format=lambda v: f"{v:.3f}",
                          columns=["column", "lags", "forward_p", "reverse_p", "n", "verdict"]))
    log(events.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    log(f"Wrote {out}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Test whether an index leads prices or only echoes them.")
    p.add_argument("--index", default="data/processed/index_daily.parquet")
    p.add_argument("--scope", default="SPY", help="which row group of the index table to test")
    p.add_argument("--price-ticker", help="price file to use, if different from the scope")
    p.add_argument("--columns", nargs="+", help="index columns to test (default: every *_z column)")
    p.add_argument("--prices", default="data/raw/prices")
    p.add_argument("--out", default="results/lead_lag")
    p.add_argument("--start", default="2019-10-01")
    p.add_argument("--end", default="2025-11-01", help="exclusive; the default leaves out the test year")
    p.add_argument("--drawdown", type=float, default=0.05, help="fall that counts as a large drawdown")
    p.add_argument("--runup", type=float, default=0.05, help="rise that counts as a large rebound")
    p.add_argument("--event-horizon", type=int, default=20)
    p.add_argument("--shifts", type=int, default=500, help="circular shifts for the yes/no tests")
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
