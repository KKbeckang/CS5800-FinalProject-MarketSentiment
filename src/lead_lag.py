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

All p-values come from circular shifts of the index: the same series moved in time,
which keeps its autocorrelation and breaks any real link to prices. Standard errors
alone are not enough. With independent series, the Newey-West Wald test rejected
100% of the time at 189 days and 20 lags, and 23% at 1,700 days, against a nominal 5%;
tests/test_lead_lag.py checks that the shifted version stays near 5%. Yes/no outcomes
(a large drawdown or rebound) use a likelihood-ratio statistic in the same way.

The verdict for each column uses one lag order per direction, chosen by BIC, with
Holm correction across columns, so that it cannot come from picking a lucky lag.

The two parts of fear are a secondary family with its own Holm correction and its own
files, so testing them does not change the results of the main family.

This shows predictive precedence, not causation. A common driver can still explain
a significant result.

By default only dates before the held-out test year are used.

For a robustness check, --exclude START END leaves out the index days in that window
(for example the GameStop squeeze, 2021-01-01 to 2021-03-01). The index is missing
there, so those days leave every test and every shifted copy. Price controls keep
their full history, and the 60-day z-score baselines of the weeks after the window
still include it.

Example
-------
    python src/lead_lag.py --index data/processed/index_daily.parquet --scope SPY

Output
------
    results/lead_lag/<scope>_verdicts.csv    the verdict for each column
    results/lead_lag/<scope>_granger.csv     both directions, for each column and lag order
    results/lead_lag/<scope>_horizons.csv    forward tests at each horizon, with Holm correction
    results/lead_lag/<scope>_events.csv      drawdown and rebound tests
    results/lead_lag/<scope>_profile.csv     correlation with returns from 20 days before to 20 after
    results/lead_lag/panel_tests.csv         both directions pooled across stocks (with --panel)
    results/lead_lag/<scope>_fear_parts_*    the same tables for the two parts of fear
    results/lead_lag/panel_fear_parts_tests.csv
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
FEAR_PARTS = ["bull_loss_share_z", "bear_gain_share_z"]
VOLATILITY_WINDOW = 20
LAG_ORDERS = (1, 5, 10, 20)
HORIZONS = (1, 5, 10, 20)
PROFILE_REACH = 20
ALPHA = 0.05
MIN_SHIFT = 60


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


def _fit_and_test(y: pd.Series, tested: pd.DataFrame, controls: pd.DataFrame, hac_lags: int,
                  sample: pd.Index | None = None) -> dict:
    """OLS with Newey-West errors, and a joint Wald test that the tested columns are all zero."""
    if sample is not None:
        y = y[y.index.isin(sample)]
    data = pd.concat([y.rename("y"), tested, controls], axis=1, sort=True).dropna()
    design = sm.add_constant(data.drop(columns="y"), has_constant="add")
    fit = sm.OLS(data["y"], design).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    wald = fit.f_test(np.eye(design.shape[1])[[design.columns.get_loc(c) for c in tested.columns]])
    return {"stat": float(np.squeeze(wald.fvalue)), "p": float(wald.pvalue),
            "coef_sum": float(fit.params[list(tested.columns)].sum()), "n": int(fit.nobs), "bic": float(fit.bic)}


def forward_test(index: pd.Series, returns: pd.Series, lags: int = 1, horizon: int = 1,
                 controls: pd.DataFrame | None = None, sample: pd.Index | None = None) -> dict:
    """Do lags of the index predict future returns, given past returns and volatility?"""
    controls = price_controls(returns) if controls is None else controls
    tested = lags_of(index, 0, lags - 1, "index")
    return _fit_and_test(future_return(returns, horizon), tested, controls, max(5, int(1.5 * horizon)), sample)


def reverse_test(index: pd.Series, returns: pd.Series, lags: int = 1, sample: pd.Index | None = None) -> dict:
    """Do lags of returns predict the index, given the index's own lags?"""
    tested = lags_of(returns, 1, lags, "ret")
    own = lags_of(index, 1, lags, "index")
    return _fit_and_test(index, tested, own, max(5, lags), sample)


def distinct_shifts(length: int, n_shifts: int, min_shift: int = MIN_SHIFT, seed: int = 5800) -> np.ndarray:
    """Different amounts to move a series by.

    Drawing with repeats would let a short series report a p-value finer than it can
    support: 209 days allow only 89 shifts, so the smallest honest p-value is 1/90.
    """
    possible = np.arange(min_shift, length - min_shift)
    return np.random.default_rng(seed).choice(possible, size=min(n_shifts, len(possible)), replace=False)


def shift_p_value(statistic, index: pd.Series, n_shifts: int, min_shift: int = MIN_SHIFT, seed: int = 5800) -> float:
    """How often copies of the index moved in time give a statistic at least as large as the real one."""
    series = index.dropna()
    if len(series) <= 2 * min_shift:
        return float("nan")
    observed = statistic(series)
    values = series.to_numpy()
    null = np.array([statistic(pd.Series(np.roll(values, s), series.index))
                     for s in distinct_shifts(len(series), n_shifts, min_shift, seed)])
    return float((1 + np.sum(null >= observed)) / (1 + len(null)))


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

    null = np.array([_likelihood_ratio(y, np.roll(x, s), base) for s in distinct_shifts(len(data), n_shifts, min_shift, seed)])
    null = null[np.isfinite(null)]
    p = (1 + np.sum(null >= observed)) / (1 + len(null)) if len(null) and np.isfinite(observed) else float("nan")
    return {"stat": observed, "p": float(p), "n": len(data), "events": int(y.sum())}


# ---------------------------------------------------------------------------
# Result tables
# ---------------------------------------------------------------------------

def _within_wald(data: pd.DataFrame, tested: list[str]) -> dict:
    """OLS within each stock, and a Wald statistic with standard errors clustered by date."""
    columns = [c for c in data.columns if c not in ("ticker", "date")]
    within = data[columns] - data.groupby("ticker")[columns].transform("mean")
    design = within.drop(columns="y")
    fit = sm.OLS(within["y"], design).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(data["date"])[0]})
    wald = fit.f_test(np.eye(design.shape[1])[[design.columns.get_loc(c) for c in tested]])
    return {"stat": float(np.squeeze(wald.fvalue)), "coef_sum": float(fit.params[tested].sum()), "n": int(fit.nobs)}


def panel_tests(index_by_ticker: dict[str, pd.Series], returns_by_ticker: dict[str, pd.Series], market: pd.Series,
                horizon: int = 20, lags: int = 5, n_shifts: int = 500, min_shift: int = MIN_SHIFT, seed: int = 5800) -> dict:
    """Both directions, pooled across stocks.

    Returns are measured against the market, because stocks fall together on the same
    days and an index could otherwise look predictive just by tracking the market.
    Clustering by date handles the same days appearing for every stock. Clustering by
    stock as well breaks down with few stocks: on 9 stocks its covariance was not
    positive definite, giving Wald values of -15 and 690. Dependence over time is left
    to the p-value instead, which moves every stock's index by the same shift, so the
    way their indexes move together is kept.
    """
    adjusted = {ticker: returns_by_ticker[ticker].sub(market).dropna() for ticker in index_by_ticker}
    ahead = {ticker: pd.concat([future_return(r, horizon).rename("y"), price_controls(r)], axis=1, sort=True)
             for ticker, r in adjusted.items()}
    past_returns = {ticker: lags_of(r, 1, lags, "ret") for ticker, r in adjusted.items()}
    tested = [f"ret_lag{k}" for k in range(1, lags + 1)]

    def pooled(wide: pd.DataFrame) -> tuple[dict, dict]:
        forward_rows, reverse_rows = [], []
        for ticker, r in adjusted.items():
            x = wide[ticker].reindex(r.index)
            forward_rows.append(ahead[ticker].assign(index=x).dropna().assign(ticker=ticker, date=lambda t: t.index))
            reverse = pd.concat([x.rename("y"), past_returns[ticker], lags_of(x, 1, lags, "index")], axis=1, sort=True)
            reverse_rows.append(reverse.dropna().assign(ticker=ticker, date=lambda t: t.index))
        return _within_wald(pd.concat(forward_rows), ["index"]), _within_wald(pd.concat(reverse_rows), tested)

    wide = pd.DataFrame(index_by_ticker).sort_index()
    fwd, rev = pooled(wide)
    forward_p, reverse_p = float("nan"), float("nan")
    if len(wide) > 2 * min_shift:
        null = [pooled(pd.DataFrame(np.roll(wide.to_numpy(), s, axis=0), wide.index, wide.columns))
                for s in distinct_shifts(len(wide), n_shifts, min_shift, seed)]
        forward_p = (1 + sum(f["stat"] >= fwd["stat"] for f, _ in null)) / (1 + len(null))
        reverse_p = (1 + sum(r["stat"] >= rev["stat"] for _, r in null)) / (1 + len(null))
    return {"forward_p": forward_p, "forward_coef": fwd["coef_sum"], "forward_stat": fwd["stat"],
            "reverse_p": reverse_p, "reverse_coef_sum": rev["coef_sum"], "reverse_stat": rev["stat"],
            "n": fwd["n"], "stocks": len(index_by_ticker)}


def lead_lag_profile(index: pd.Series, returns: pd.Series, reach: int = PROFILE_REACH) -> pd.DataFrame:
    """Correlation of the index with returns k days later; k below zero means returns came first."""
    rows = []
    for k in range(-reach, reach + 1):
        both = pd.DataFrame({"x": index, "r": returns.shift(-k)}).dropna()
        rows.append({"k": k, "corr_return": both["x"].corr(both["r"]),
                     "corr_abs_return": both["x"].corr(both["r"].abs()), "n": len(both)})
    return pd.DataFrame(rows)


def granger_table(columns: dict[str, pd.Series], returns: pd.Series, controls: pd.DataFrame, n_shifts: int,
                  lag_orders=LAG_ORDERS) -> pd.DataFrame:
    """Both directions for each column and lag order, on one common sample so BIC is comparable."""
    rows = []
    for name, index in columns.items():
        # Leave out the days the longest lag order needs for its own history, for every lag order.
        common = index.dropna().index[max(lag_orders):]
        for lags in lag_orders:
            def forward(series, lags=lags):
                return forward_test(series, returns, lags=lags, controls=controls, sample=common)

            def reverse(series, lags=lags):
                return reverse_test(series, returns, lags=lags, sample=common)

            fwd, rev = forward(index), reverse(index)
            rows.append({"column": name, "lags": lags,
                         "forward_p": shift_p_value(lambda s: forward(s)["stat"], index, n_shifts),
                         "reverse_p": shift_p_value(lambda s: reverse(s)["stat"], index, n_shifts),
                         "forward_p_newey_west": fwd["p"], "reverse_p_newey_west": rev["p"],
                         "forward_coef_sum": fwd["coef_sum"], "reverse_coef_sum": rev["coef_sum"],
                         "forward_bic": fwd["bic"], "reverse_bic": rev["bic"], "n": fwd["n"]})
    return pd.DataFrame(rows)


def verdict_table(granger: pd.DataFrame) -> pd.DataFrame:
    """One verdict per column: the lag order BIC prefers in each direction, Holm-corrected across columns."""
    rows = []
    for name, group in granger.groupby("column", sort=False):
        fwd, rev = group.loc[group["forward_bic"].idxmin()], group.loc[group["reverse_bic"].idxmin()]
        rows.append({"column": name, "forward_lags": int(fwd["lags"]), "forward_p": fwd["forward_p"],
                     "forward_coef_sum": fwd["forward_coef_sum"], "reverse_lags": int(rev["lags"]),
                     "reverse_p": rev["reverse_p"], "reverse_coef_sum": rev["reverse_coef_sum"], "n": int(fwd["n"])})
    table = pd.DataFrame(rows)
    table["forward_p_holm"] = multipletests(table["forward_p"], method="holm")[1]
    table["reverse_p_holm"] = multipletests(table["reverse_p"], method="holm")[1]
    table["verdict"] = [classify(f, r) for f, r in zip(table["forward_p_holm"], table["reverse_p_holm"])]
    return table


def horizon_table(columns: dict[str, pd.Series], returns: pd.Series, controls: pd.DataFrame, n_shifts: int,
                  horizons=HORIZONS) -> pd.DataFrame:
    """Forward tests at each horizon, with Holm correction across every test in the table."""
    rows = []
    for name, index in columns.items():
        for horizon in horizons:
            result = forward_test(index, returns, horizon=horizon, controls=controls)
            p = shift_p_value(lambda s: forward_test(s, returns, horizon=horizon, controls=controls)["stat"], index, n_shifts)
            rows.append({"column": name, "horizon": horizon, "coef": result["coef_sum"], "p": p,
                         "p_newey_west": result["p"], "n": result["n"]})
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

def outside(dates, exclude: list[str] | None):
    """True for dates outside the excluded window [start, end), and everywhere when there is none."""
    if not exclude:
        return np.ones(len(dates), dtype=bool)
    start, end = pd.Timestamp(exclude[0]), pd.Timestamp(exclude[1])
    return np.asarray(~((dates >= start) & (dates < end)))


def controls_with_vix(returns: pd.Series, prices_folder: Path) -> pd.DataFrame:
    """Price controls, plus the VIX level when its file is there."""
    controls = price_controls(returns)
    vix_path = prices_folder / "^VIX.csv"
    if vix_path.exists():
        vix = pd.read_csv(vix_path, parse_dates=["date"], index_col="date")["close"]
        controls["log_vix"] = np.log(vix).reindex(returns.index)
    return controls


def column_families(available, chosen: list[str] | None = None) -> dict[str, list[str]]:
    """Columns corrected together, by the prefix of their output files. Chosen columns are one family."""
    if chosen:
        return {"": chosen}
    names = [c for c in available if c.endswith("_z")]
    families = {"": [c for c in names if c not in FEAR_PARTS]}
    parts = [c for c in names if c in FEAR_PARTS]
    return {**families, "fear_parts_": parts} if parts else families


def load_inputs(args: argparse.Namespace) -> tuple[dict[str, dict[str, pd.Series]], pd.Series, pd.Series]:
    table = pd.read_parquet(args.index)
    table = table[table["scope"] == args.scope].set_index("trade_date").sort_index()
    prices = pd.read_csv(Path(args.prices) / f"{args.price_ticker or args.scope}.csv",
                         parse_dates=["date"], index_col="date")
    adj_close = prices["adj_close"]
    # Controls and returns need history from before the window, so only the index is cut to it.
    returns = np.log(adj_close).diff()
    in_window = (table.index >= pd.Timestamp(args.start)) & (table.index < pd.Timestamp(args.end))
    in_window &= outside(table.index, getattr(args, "exclude", None))
    families = {prefix: {name: table.loc[in_window, name].reindex(returns.index) for name in names}
                for prefix, names in column_families(table.columns, args.columns).items()}
    return families, returns, adj_close


def run_panel(args: argparse.Namespace, out: Path) -> int:
    """Pool every stock in the index table, measuring returns against SPY."""
    table = pd.read_parquet(args.index)
    table = table[(table["scope"] != "MARKET") & (table["trade_date"] >= pd.Timestamp(args.start))
                  & (table["trade_date"] < pd.Timestamp(args.end))]
    table = table[outside(table["trade_date"], getattr(args, "exclude", None))]
    folder = Path(args.prices)
    market = np.log(pd.read_csv(folder / "SPY.csv", parse_dates=["date"], index_col="date")["adj_close"]).diff()
    returns = {}
    for scope in table["scope"].unique():
        path = folder / f"{scope}.csv"
        if path.exists():
            returns[scope] = np.log(pd.read_csv(path, parse_dates=["date"], index_col="date")["adj_close"]).diff()
    for prefix, names in column_families(table.columns, args.columns).items():
        rows = []
        for name in names:
            by_ticker = {scope: group.set_index("trade_date")[name].dropna() for scope, group in table.groupby("scope") if scope in returns}
            rows.append({"column": name, **panel_tests(by_ticker, returns, market, horizon=args.event_horizon, n_shifts=args.shifts)})
        result = pd.DataFrame(rows)
        result["forward_p_holm"] = multipletests(result["forward_p"], method="holm")[1]
        result["reverse_p_holm"] = multipletests(result["reverse_p"], method="holm")[1]
        result["verdict"] = [classify(f, r) for f, r in zip(result["forward_p_holm"], result["reverse_p_holm"])]
        result.to_csv(out / f"panel_{prefix}tests.csv", index=False)
        log(result.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        log(f"Wrote {out / f'panel_{prefix}tests.csv'}.")
    return 0


def run(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.panel:
        return run_panel(args, out)
    families, returns, adj_close = load_inputs(args)

    controls = controls_with_vix(returns, Path(args.prices))
    for prefix, columns in families.items():
        granger = granger_table(columns, returns, controls, args.shifts)
        verdicts = verdict_table(granger)
        horizons = horizon_table(columns, returns, controls, args.shifts)
        events = event_table(columns, adj_close, controls, args.drawdown, args.runup, args.event_horizon, args.shifts)
        first = next(iter(columns.values())).dropna()
        profile = pd.concat([lead_lag_profile(index, returns).assign(column=name) for name, index in columns.items()])

        verdicts.to_csv(out / f"{args.scope}_{prefix}verdicts.csv", index=False)
        granger.to_csv(out / f"{args.scope}_{prefix}granger.csv", index=False)
        horizons.to_csv(out / f"{args.scope}_{prefix}horizons.csv", index=False)
        events.to_csv(out / f"{args.scope}_{prefix}events.csv", index=False)
        profile.to_csv(out / f"{args.scope}_{prefix}profile.csv", index=False)

        log(f"{args.scope}: {len(first)} days of index, {first.index[0]:%Y-%m-%d} to {first.index[-1]:%Y-%m-%d}.")
        log(verdicts.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        log(horizons.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        log(events.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    log(f"Wrote {out}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Test whether an index leads prices or only echoes them.")
    p.add_argument("--index", default="data/processed/index_daily.parquet")
    p.add_argument("--scope", default="SPY", help="which row group of the index table to test")
    p.add_argument("--panel", action="store_true", help="pool all stocks in the index table, against SPY")
    p.add_argument("--price-ticker", help="price file to use, if different from the scope")
    p.add_argument("--columns", nargs="+", help="index columns to test as one family (default: every *_z column, with the parts of fear as a second family)")
    p.add_argument("--prices", default="data/raw/prices")
    p.add_argument("--out", default="results/lead_lag")
    p.add_argument("--start", default="2019-10-01")
    p.add_argument("--end", default="2025-11-01", help="exclusive; the default leaves out the test year")
    p.add_argument("--exclude", nargs=2, metavar=("START", "END"),
                   help="leave out index days from START up to END, exclusive (robustness checks)")
    p.add_argument("--drawdown", type=float, default=0.05, help="fall that counts as a large drawdown")
    p.add_argument("--runup", type=float, default=0.05, help="rise that counts as a large rebound")
    p.add_argument("--event-horizon", type=int, default=20)
    p.add_argument("--shifts", type=int, default=500, help="circular shifts behind each p-value, at most as many as the series allows")
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
