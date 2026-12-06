#!/usr/bin/env python3
"""Exploratory: does posting draw in the next wave of traders?

The main analysis found that the index echoes past returns. A feedback loop would add
one more link: gains are posted, the posts draw in more buyers, and the buying moves the
price again. Trades are not observed, so this script tests proxies, on the stocks of the
panel, for whether today's index (greed, fear, gain share, post volume) predicts what
happens on the next trading day:

    abnormal_volume   log volume on t+1 minus its mean over the 20 days up to t
    bull_share        share of posts on t+1 with a known direction that bet up
    next_return       the stock's log return on t+1 minus SPY's

Controls are known at the close of day t: the outcome on t and the 4 days before,
market-adjusted returns over 1, 5, 20 and 60 days, their 20-day volatility, and today's
absolute return (for next_return the 1- and 5-day returns are left out, because the
outcome's own lags already hold them). Direction columns also control for post volume
(log_posts_z), so they are tested beyond attention. Fits are pooled within stocks with standard errors
clustered by date, and p-values come from moving every stock's index by the same
circular shift, as in lead_lag.panel_tests. Holm's correction runs over the index
columns of one outcome.

Added on Dec 5, after the main results, as a first look at an idea for future work. It
is exploratory and reads only days before the test year: prices and the index are cut
at --end before anything is computed, so no outcome comes from the test year.

Example
-------
    python src/feedback_loop.py
    python src/feedback_loop.py --stocks GME AMC --out results/feedback --name gme_amc
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lead_lag import CONTROL_WINDOWS, MIN_SHIFT, _within_wald, distinct_shifts, lags_of, price_controls  # noqa: E402

TEST_START = pd.Timestamp("2025-11-01")
COLUMNS = ["greed_z", "fear_z", "gain_share_z", "log_posts_z"]
OUTCOMES = ["abnormal_volume", "bull_share", "next_return"]
ATTENTION = "log_posts_z"
OWN_LAGS = 5
VOLUME_WINDOW = 20


def log(msg: str) -> None:
    print(msg, flush=True)


def abnormal_volume(volume: pd.Series, window: int = VOLUME_WINDOW) -> pd.Series:
    """Log volume against the mean of the previous `window` days; the day itself is not in its baseline."""
    logged = np.log(volume.where(volume > 0))
    return logged - logged.shift(1).rolling(window).mean()


def bull_share(table: pd.DataFrame) -> pd.Series:
    """Share of the day's posts with a known direction that bet up; empty days are missing."""
    return (table["bull_gain"] + table["bull_loss"]) / table["known"].where(table["known"] > 0)


def stock_frames(table: pd.DataFrame, prices: pd.DataFrame, market: pd.Series, outcome: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Next-day outcome and the controls known at the close of day t, for one stock.

    Returns (rows, index) where rows hold y and the controls on the stock's trading days,
    and index holds the candidate index columns on the same days.
    """
    returns = np.log(prices["adj_close"]).diff()
    adjusted = returns.sub(market).dropna()
    index = table.reindex(adjusted.index)
    if outcome == "abnormal_volume":
        series = abnormal_volume(prices["volume"]).reindex(adjusted.index)
    elif outcome == "bull_share":
        series = bull_share(index)
    elif outcome == "next_return":
        series = adjusted
    else:
        raise ValueError(f"unknown outcome {outcome!r}")
    controls = price_controls(adjusted)
    if outcome == "next_return":
        # The outcome's own lags are past returns, so ret_1 and ret_5 are sums of them;
        # keeping both would make the design rank-deficient. The lags already hold them.
        controls = controls.drop(columns=[f"ret_{w}" for w in CONTROL_WINDOWS if w <= OWN_LAGS])
    controls["abs_ret"] = adjusted.abs()
    rows = pd.concat([series.shift(-1).rename("y"), lags_of(series, 0, OWN_LAGS - 1, "own"), controls], axis=1)
    return rows, index


def pooled_test(rows_by_stock: dict[str, pd.DataFrame], wide: pd.DataFrame, extra: dict[str, pd.Series]) -> dict:
    """Within-stock OLS of y on the index and the controls, Wald test on the index."""
    parts = []
    for stock, rows in rows_by_stock.items():
        data = rows.assign(index=wide[stock].reindex(rows.index))
        if stock in extra:
            data = data.assign(attention=extra[stock].reindex(rows.index))
        parts.append(data.dropna().assign(ticker=stock, date=lambda t: t.index))
    return _within_wald(pd.concat(parts), ["index"])


def feedback_test(rows_by_stock: dict[str, pd.DataFrame], index_by_stock: dict[str, pd.Series],
                  attention_by_stock: dict[str, pd.Series] | None = None, n_shifts: int = 500,
                  min_shift: int = MIN_SHIFT, seed: int = 5800) -> dict:
    """Does the index predict the next-day outcome? p-value from shifting every stock's index together."""
    attention = attention_by_stock or {}
    wide = pd.DataFrame(index_by_stock).sort_index()
    observed = pooled_test(rows_by_stock, wide, attention)
    p = float("nan")
    if len(wide) > 2 * min_shift:
        null = [pooled_test(rows_by_stock, pd.DataFrame(np.roll(wide.to_numpy(), s, axis=0), wide.index, wide.columns), attention)
                for s in distinct_shifts(len(wide), n_shifts, min_shift, seed)]
        p = (1 + sum(n["stat"] >= observed["stat"] for n in null)) / (1 + len(null))
    return {"coef": observed["coef_sum"], "stat": observed["stat"], "p": float(p), "n": observed["n"]}


def run(args: argparse.Namespace) -> int:
    end = pd.Timestamp(args.end)
    if end > TEST_START:
        raise SystemExit(f"--end {args.end} reaches into the test year; this exploratory script stops at {TEST_START.date()}.")
    table = pd.read_parquet(args.index)
    table = table[(table["trade_date"] >= pd.Timestamp(args.start)) & (table["trade_date"] < end)]
    stocks = args.stocks or sorted(s for s in table["scope"].unique() if s != "MARKET")
    folder = Path(args.prices)

    def read_prices(ticker: str) -> pd.DataFrame:
        prices = pd.read_csv(folder / f"{ticker}.csv", parse_dates=["date"], index_col="date")
        return prices[prices.index < end]

    market = np.log(read_prices("SPY")["adj_close"]).diff()
    by_stock = {s: g.set_index("trade_date").sort_index() for s, g in table.groupby("scope") if s in stocks}
    prices = {s: read_prices(s) for s in by_stock if (folder / f"{s}.csv").exists()}

    results = []
    for outcome in OUTCOMES:
        frames = {s: stock_frames(by_stock[s], prices[s], market, outcome) for s in prices}
        rows_by_stock = {s: rows for s, (rows, _) in frames.items()}
        for column in args.columns:
            index_by_stock = {s: index[column] for s, (_, index) in frames.items()}
            attention = {s: index[ATTENTION] for s, (_, index) in frames.items()} if column != ATTENTION else None
            result = feedback_test(rows_by_stock, index_by_stock, attention, n_shifts=args.shifts)
            results.append({"outcome": outcome, "column": column, **result, "stocks": len(rows_by_stock)})
            log(f"{outcome:16s} {column:14s} coef {result['coef']:+.4f}  p {result['p']:.3f}  n {result['n']}")
    table = pd.DataFrame(results)
    table["p_holm"] = table.groupby("outcome")["p"].transform(lambda p: multipletests(p, method="holm")[1])
    table["predicts"] = table["p_holm"] < args.alpha
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.name}_feedback.csv"
    table.to_csv(path, index=False)
    log(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    log(f"Wrote {path}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Exploratory: does today's index predict next-day volume, posts and returns?")
    p.add_argument("--index", default="data/processed/index_daily_panel8.parquet")
    p.add_argument("--prices", default="data/raw/prices")
    p.add_argument("--stocks", nargs="+", help="default: every stock in the index table")
    p.add_argument("--columns", nargs="+", default=COLUMNS)
    p.add_argument("--start", default="2019-10-01")
    p.add_argument("--end", default="2025-11-01", help="exclusive; may not reach into the test year")
    p.add_argument("--shifts", type=int, default=500)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--out", default="results/feedback")
    p.add_argument("--name", default="panel")
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
