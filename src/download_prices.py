#!/usr/bin/env python3
"""Download daily prices for SPY, QQQ, VIX, and the stock universe from Yahoo Finance.

The universe comes from extract_tickers.py. Prices stay on the local machine.
Finished tickers are skipped, so an interrupted run can simply be started again.
Tickers with no usable history go to a list of what is missing, because they
were usually delisted and that survivorship gap has to be stated in the report.
So do tickers whose history starts long after they were first mentioned, which
is the sign of a reissued symbol.

Examples
--------
    python src/download_prices.py
    python src/download_prices.py --tickers SPY QQQ --out data/raw/prices_trial

Output
------
    data/raw/prices/<TICKER>.csv    date, open, high, low, close, adj_close, volume
    results/tickers/missing_prices.csv    tickers that need attention, and why
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

MARKET_TICKERS = ["SPY", "QQQ", "^VIX"]  # VIX is a control: rebounds often follow high fear in prices alone
COLUMNS = {"Open": "open", "High": "high", "Low": "low", "Close": "close",
           "Adj Close": "adj_close", "Volume": "volume"}

# No usable history on Yahoo, so these are skipped and listed as missing. A reissued
# symbol would silently attach another security's prices to the old company's posts.
NO_HISTORY = {
    "BBBY": "symbol reissued: Yahoo's history starts 2026-07-17, so it is not the company of 2020-2023",
    "APHA": "merged into Tilray (TLRY) in May 2021; Yahoo keeps no history under APHA",
}
# Yahoo keeps these companies' history under the symbol they trade under now (renamed,
# or moved to OTC). The file keeps the name the posts use. Checked by hand: WISH's first
# close, 601.5 / 30 for the 2023 reverse split, is its $20.05 IPO close.
YAHOO_SYMBOLS = {"NAKD": "CENN", "WISH": "LOGC", "ZOM": "ZOMDF"}
# A history that starts this long after a ticker's first mention needs a manual check.
MAX_MENTION_GAP = pd.Timedelta(days=30)


def log(msg: str) -> None:
    print(msg, flush=True)


def fetch_yahoo(ticker: str, start: str, end: str) -> pd.DataFrame:
    return yf.Ticker(ticker).history(start=start, end=end, auto_adjust=False, actions=False)


def tidy(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per day with plain dates and lower-case columns; rows without a close are dropped."""
    table = raw.rename(columns=COLUMNS)[list(COLUMNS.values())].dropna(subset=["close", "adj_close"])
    table.index = pd.DatetimeIndex(table.index).tz_localize(None).normalize()
    table.index.name = "date"
    return table[~table.index.duplicated(keep="last")].sort_index()


def universe_first_mentions(counts_path: Path) -> dict[str, pd.Timestamp]:
    """The chosen stocks, each with the first day it was mentioned."""
    counts = pd.read_csv(counts_path, parse_dates=["first_date"])
    universe = counts[counts["in_universe"]]
    return dict(zip(universe["ticker"], universe["first_date"]))


def download_all(tickers: list[str], out: Path, start: str, end: str, pause: float, min_rows: int,
                 force: bool = False, fetch=fetch_yahoo,
                 first_mentions: dict[str, pd.Timestamp] | None = None) -> pd.DataFrame:
    """Save each ticker's history and return a table of the ones that need attention."""
    out.mkdir(parents=True, exist_ok=True)
    missing: list[dict] = []
    for i, ticker in enumerate(tickers, 1):
        path = out / f"{ticker}.csv"
        if ticker in NO_HISTORY:
            missing.append({"ticker": ticker, "reason": NO_HISTORY[ticker]})
            log(f"[{i}/{len(tickers)}] {ticker}: skipped, {NO_HISTORY[ticker]}")
            continue
        if path.exists() and not force:
            table = pd.read_csv(path, parse_dates=["date"], index_col="date")
        else:
            try:
                table = tidy(fetch(YAHOO_SYMBOLS.get(ticker, ticker), start, end))
            except Exception as exc:  # yfinance raises many kinds of errors for dead symbols
                missing.append({"ticker": ticker, "reason": f"download error: {exc}"[:200]})
                log(f"[{i}/{len(tickers)}] {ticker}: FAILED ({exc})")
                continue
            time.sleep(pause)
            if len(table) < min_rows:
                missing.append({"ticker": ticker, "reason": f"only {len(table)} rows"})
                log(f"[{i}/{len(tickers)}] {ticker}: only {len(table)} rows; listed as missing")
                continue
            table.to_csv(path)
            log(f"[{i}/{len(tickers)}] {ticker}: {len(table):,} rows, "
                f"{table.index[0]:%Y-%m-%d} to {table.index[-1]:%Y-%m-%d}")
        first = (first_mentions or {}).get(ticker)
        if first is not None and table.index[0] > first + MAX_MENTION_GAP:
            reason = f"history starts {table.index[0]:%Y-%m-%d}, first mentioned {first:%Y-%m-%d}; check the symbol"
            missing.append({"ticker": ticker, "reason": reason})
            log(f"[{i}/{len(tickers)}] {ticker}: {reason}")
    return pd.DataFrame(missing, columns=["ticker", "reason"])


def run(args: argparse.Namespace) -> int:
    first_mentions = None
    if args.tickers:
        tickers = args.tickers
    else:
        first_mentions = universe_first_mentions(Path(args.counts))
        tickers = MARKET_TICKERS + list(first_mentions)
    missing = download_all(tickers, Path(args.out), args.start, args.end, args.pause, args.min_rows, args.force,
                           first_mentions=first_mentions)
    missing_path = Path(args.missing)
    missing_path.parent.mkdir(parents=True, exist_ok=True)
    missing.to_csv(missing_path, index=False)
    log(f"\nDone: {len(tickers)} tickers checked, {len(missing)} listed in {missing_path}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Download daily prices from Yahoo Finance.")
    p.add_argument("--tickers", nargs="+", help="use these instead of SPY, QQQ, and the universe")
    p.add_argument("--counts", default="results/tickers/ticker_counts.csv", help="written by extract_tickers.py")
    p.add_argument("--out", default="data/raw/prices")
    p.add_argument("--missing", default="results/tickers/missing_prices.csv")
    p.add_argument("--start", default="2019-10-01", help="first day; extra months feed rolling features")
    p.add_argument("--end", default=None, help="last day, exclusive (default: today)")
    p.add_argument("--pause", type=float, default=1.0, help="seconds between tickers")
    p.add_argument("--min-rows", type=int, default=60, help="fewer rows than this counts as missing")
    p.add_argument("--force", action="store_true", help="download tickers that already have a file")
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
