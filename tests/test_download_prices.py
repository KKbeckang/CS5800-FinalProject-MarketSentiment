"""Tests for src/download_prices.py, using a fake data source instead of the network.

Run from the repository root:
    python -m pytest -q tests
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import download_prices as dp  # noqa: E402


def fake_history(rows: int) -> pd.DataFrame:
    dates = pd.date_range("2025-01-06", periods=rows, freq="B", tz="America/New_York")
    values = [float(i + 1) for i in range(rows)]
    return pd.DataFrame({"Open": values, "High": values, "Low": values, "Close": values,
                         "Adj Close": values, "Volume": values}, index=dates)


def test_saves_lists_missing_and_resumes(tmp_path):
    calls: list[str] = []

    def fetch(ticker, start, end):
        calls.append(ticker)
        if ticker == "DEAD":
            raise ValueError("no data")
        return fake_history(3 if ticker == "THIN" else 100)

    tickers = ["GOOD", "THIN", "DEAD", "BBBY"]
    missing = dp.download_all(tickers, tmp_path, "2025-01-01", None, pause=0, min_rows=60, fetch=fetch)

    assert set(missing["ticker"]) == {"THIN", "DEAD", "BBBY"}
    assert "BBBY" not in calls, "a reused symbol must not get another company's prices"
    saved = pd.read_csv(tmp_path / "GOOD.csv", parse_dates=["date"])
    assert list(saved.columns) == ["date", "open", "high", "low", "close", "adj_close", "volume"]
    assert saved["date"].iloc[0] == pd.Timestamp("2025-01-06") and len(saved) == 100

    calls.clear()
    dp.download_all(["GOOD"], tmp_path, "2025-01-01", None, pause=0, min_rows=60, fetch=fetch)
    assert calls == [], "a finished ticker should not be downloaded again"


def test_renamed_company_is_fetched_under_its_new_symbol_and_saved_under_the_old(tmp_path):
    calls: list[str] = []

    def fetch(ticker, start, end):
        calls.append(ticker)
        return fake_history(100)

    missing = dp.download_all(["WISH", "APHA"], tmp_path, "2025-01-01", None, pause=0, min_rows=60, fetch=fetch)
    assert calls == ["LOGC"]
    assert (tmp_path / "WISH.csv").exists() and not (tmp_path / "LOGC.csv").exists()
    assert list(missing["ticker"]) == ["APHA"]


def test_history_starting_long_after_first_mention_is_flagged(tmp_path):
    fetch = lambda ticker, start, end: fake_history(100)  # starts 2025-01-06
    args = dict(pause=0, min_rows=60, fetch=fetch)
    late = {"NEWCO": pd.Timestamp("2022-01-03")}
    missing = dp.download_all(["NEWCO"], tmp_path, "2020-01-01", None, first_mentions=late, **args)
    assert list(missing["ticker"]) == ["NEWCO"] and "check the symbol" in missing.loc[0, "reason"]

    # The flag must survive a rerun that reads the saved file instead of downloading.
    assert len(dp.download_all(["NEWCO"], tmp_path, "2020-01-01", None, first_mentions=late, **args)) == 1

    on_time = {"NEWCO": pd.Timestamp("2025-01-10")}
    assert dp.download_all(["NEWCO"], tmp_path, "2020-01-01", None, first_mentions=on_time, **args).empty


def test_tidy_drops_days_without_a_close():
    raw = fake_history(3)
    raw.iloc[1, raw.columns.get_loc("Close")] = float("nan")
    assert len(dp.tidy(raw)) == 2
