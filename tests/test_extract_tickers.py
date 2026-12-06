"""Tests for src/extract_tickers.py: ticker rules and trading-day alignment.

Run from the repository root:
    python -m pytest -q tests
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import extract_tickers as et  # noqa: E402

SYMBOLS = {"NVDA", "TSLA", "GME", "SPY", "QQQ", "AMD", "OPEN", "F", "AI", "ON", "ALL", "IT", "A", "DD",
           "YOLO", "CEO", "ROPE", "META", "FB", "XYZ", "SQ", "SPX", "BBBY", "DTE", "IBKR", "LINE", "TD", "HF",
           "APPL", "WAY"}


@pytest.mark.parametrize("text, expected", [
    ("Bought $NVDA and $tsla today", ["NVDA", "TSLA"]),
    ("NVDA printed, TSLA did not", ["NVDA", "TSLA"]),
    ("My IT guy said A CEO will do DD before my YOLO", []),
    ("I bought puts ON monday", []),
    ("OPEN calls are up", ["OPEN"]),
    ("Sold F 12c this morning", ["F"]),
    ("AI 30P paid off", ["AI"]),
    ("AI is the future", []),
    ("$ON is my favorite", ["ON"]),
    ("Selling FB, buying SQ", ["META", "XYZ"]),
    ("FB and META are one stock", ["META"]),
    ("nvda calls and a spy put", ["NVDA", "SPY"]),
    ("Tesla earnings went well", ["TSLA"]),
    ("Shorting the S&P 500 since December", ["SPX"]),
    ("0 DTE SPY 551c quick swing", ["SPY"]),
    ("App: IBKR on dark mode", []),
    ("IBKR calls ran", ["IBKR"]),
    ("I LOST ALL MY MONEY ON ROPE AGAIN", []),
    ("Diamond hands, HOLD THE LINE", []),
    ("Moving my GME from RH to TD", ["GME"]),
    ("TD calls printed", ["TD"]),
    ("HF are shorting GME", ["GME"]),
    ("APPL 150c gains", ["AAPL"]),
    ("Nokia and BlackBerry to the moon", ["NOK", "BB"]),
    ("Nakd. Buy buy buy", ["NAKD"]),
    ("Bought Spy & Tesla puts", ["SPY", "TSLA"]),
    ("WAY TO GO BOYS", []),
    ("Sundial and Virgin Galactic gains", ["SNDL", "SPCE"]),
    ("I LOST ALL MY MONEY ON $TSLA AGAIN", ["TSLA"]),
    ("I LOST EVERYTHING ON TSLA CALLS TODAY", ["TSLA"]),
    ("TSLA TO THE MOON AGAIN", ["TSLA"]),
    ("I LOST ALL MY MONEY ON IT AGAIN", []),
    ("see https://example.com/NVDA/TSLA.png", []),
    ("up 500% on $5k and 300c", []),
    ("", []),
])
def test_find_tickers(text, expected):
    assert et.find_tickers(text, SYMBOLS) == expected


def test_symbol_lists_add_delisted_and_drop_jokes_and_crypto(tmp_path):
    header = "Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares"
    rows = ["NVDA|NVIDIA|Q|N|N|100|N|N", "ROPE|Some Fund|G|N|N|100|Y|N", "XRP|An XRP Fund|G|N|N|100|Y|N",
            "ZZZZ|A Test Issue|G|Y|N|100|N|N"]
    (tmp_path / "nasdaqlisted.txt").write_text("\n".join([header, *rows]), encoding="utf-8")
    (tmp_path / "otherlisted.txt").write_text(
        "ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol\n"
        "F|Ford|N|F|N|100|N|F", encoding="utf-8")
    symbols, etfs = et.load_symbols(tmp_path)
    assert {"NVDA", "F", "BBBY", "GNUS", "APPL"} <= symbols  # listed, delisted, renamed, misspelled
    assert not symbols & {"ROPE", "XRP", "ZZZZ"}
    assert et.find_tickers("$ROPE time, all in $XRP and $NVDA", symbols) == ["NVDA"]
    assert et.find_tickers("GNUS gains", symbols) == ["TOON"]


def test_title_outranks_body_and_removed_body_is_ignored():
    assert et.post_tickers("NVDA gains", "also TSLA and GME", SYMBOLS) == (["NVDA"], "title")
    assert et.post_tickers("Big win", "it was TSLA", SYMBOLS) == (["TSLA"], "body")
    assert et.post_tickers("Big win", "[removed]", SYMBOLS) == ([], "none")


def _ny(year, month, day, hour, minute=0, second=0) -> int:
    return int(datetime(year, month, day, hour, minute, second, tzinfo=ZoneInfo("America/New_York")).timestamp())


@pytest.mark.parametrize("post, session", [
    (_ny(2025, 4, 3, 9, 0), "2025-04-03"),      # before the open counts toward the same day
    (_ny(2025, 4, 3, 15, 59, 59), "2025-04-03"),
    (_ny(2025, 4, 3, 16, 0, 0), "2025-04-04"),  # at the close the day's price is already known
    (_ny(2025, 4, 4, 18, 0), "2025-04-07"),     # Friday evening goes to Monday
    (_ny(2025, 4, 5, 12, 0), "2025-04-07"),     # Saturday goes to Monday
    (_ny(2025, 4, 17, 17, 0), "2025-04-21"),    # Good Friday 2025 is closed
    (_ny(2025, 1, 8, 17, 0), "2025-01-10"),     # market closed for a day of mourning on Jan 9
    (_ny(2024, 11, 29, 12, 59), "2024-11-29"),  # early close at 1 p.m.
    (_ny(2024, 11, 29, 13, 0), "2024-12-02"),
    (_ny(2025, 3, 7, 15, 59), "2025-03-07"),    # either side of the daylight-saving change
    (_ny(2025, 3, 10, 15, 59), "2025-03-10"),
    (_ny(2025, 3, 10, 16, 0), "2025-03-11"),
])
def test_assign_trade_dates(post, session):
    sessions, closes = et.nyse_sessions()
    got = et.assign_trade_dates(np.array([post], dtype=np.int64), sessions, closes)
    assert got[0] == pd.Timestamp(session)


def test_universe_ignores_test_year_and_etfs():
    table = pd.DataFrame({
        "trade_date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2026-01-05", "2026-01-06",
                                      "2026-01-07"]),
        "tickers": [["AAA"], ["AAA", "SPY"], ["BBB"], ["CCC"], ["CCC"], ["CCC"]],
    })
    counts = et.count_tickers(table, etfs={"SPY"}, universe_end="2025-11-01", top=2).set_index("ticker")
    assert counts.loc["AAA", "in_universe"] and counts.loc["BBB", "in_universe"]
    assert not counts.loc["SPY", "in_universe"]  # ETF
    assert not counts.loc["CCC", "in_universe"]  # only discussed in the test year
    assert counts.loc["AAA", "posts_before_test"] == 2 and counts.loc["CCC", "posts"] == 3


@pytest.mark.parametrize("flair, outcome", [
    ("Gain", "Gain"), ("Loss", "Loss"), ("Gain | NFLX", "Gain"), ("Loss | BRK.B", "Loss"),
    ("Verified Gain", "Gain"), ("Verified Loss", "Loss"),
    ("Gain?", None), ("What are your Gains?!", None), ("Incredibly dumb loss", None),
    ("Tech Support / Loss ", None), ("Loss | ", None), (None, None),
])
def test_flair_outcome_keeps_plain_trade_reports(flair, outcome):
    assert et.flair_outcome(flair) == outcome


def test_load_posts_drops_duplicates_across_files(tmp_path):
    for name in ("a", "b"):
        folder = tmp_path / "Gain"
        folder.mkdir(exist_ok=True)
        (folder / f"{name}.jsonl").write_text(
            '{"id": "x1", "created_utc": 1, "title": "t", "selftext": null, "link_flair_text": "Gain"}\n',
            encoding="utf-8")
    posts = et.load_posts(tmp_path)
    assert len(posts) == 1 and posts.loc[0, "selftext"] == ""
