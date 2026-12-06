"""Tests for src/parse_screenshots.py, on position lines in the forms real brokers show.

Run from the repository root:
    python -m pytest -q tests
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from parse_screenshots import CALL, PUT, SHARES, parse_positions, post_delay_days, shown_dates  # noqa: E402

SYMBOLS = {"NVDA", "SPY", "RH", "AMD", "UNH", "SMCI", "QQQ", "TSLA", "SPCE", "NDXP", "JNUG", "MSFT", "META", "FB",
           "CPRX", "NOK", "III", "IT", "SPX", "TSM", "PLUG", "RSLS", "HIGH"}


@pytest.mark.parametrize("text, expected", [
    ("NVDA $110 Call 4/25\n+$930.00", [("NVDA", CALL)]),
    ("SPY $470 Put 4/9\nSPY $475 Put 4/9", [("SPY", PUT)]),
    ("Sell AMD $83.5 Put 4/11", [("AMD", PUT)]),
    ("RH $149.33 (-40.11%)\nRH $162.5 Put", [("RH", PUT)]),
    ("UNH $520.00\n17 Apr 25 Put 100\nUNH $660.00\n17 Apr 25 Call 100", [("UNH", PUT), ("UNH", CALL)]),
    ("SMCI SAPPHIRE\nMAY 02 '25 33.5 Put\nQQQ BOX\nAPR 30 '25 465 Put", [("SMCI", PUT), ("QQQ", PUT)]),
    ("TSLA MERCURY\n(TSLA) MAY 02 '25 255 1,424 USD -1,785.14 USD\nPut", [("TSLA", PUT)]),
    ("SPCE\nPositions\n15 JAN 21 20\nC 100\n1041.67%\nIT\n15 JAN 21 30\nC 100", [("SPCE", CALL)]),
    ("1 shares,CALL NDXP 04/09/25 18100.000 CALL", [("NDXP", CALL)]),
    ("JNUG\n20\n9.89K\nFEB 28 '20 100 Call", [("JNUG", CALL)]),
    ("AMD Call\n$521.00\nFB Calls\n$189.00", [("AMD", CALL), ("META", CALL)]),      # old symbols are renamed
    ("AOBC $17 Call\n+$1,679.99", [("AOBC", CALL)]),                                # delisted, not in the lists
    ("SPY250417P00500000", [("SPY", PUT)]),
    ("TSLA 250C 4/17", [("TSLA", CALL)]),
    ("AMD\n70 shares (-)", [("AMD", SHARES)]),
    ("RSLS limit sell\n$1.68 avg x 9948 shares", [("RSLS", SHARES)]),
    ("MSFT $185 Call\n$187.33 share price", [("MSFT", CALL)]),                      # an option screen, no shares held
    ("SPY 450 call", [("SPY", CALL)]),
    ("Call", [(None, CALL)]),                                                        # the type shows, the symbol does not
    # Screens with no position stated must not produce one.
    ("Instrument\nP/L (NOK)\nSPX Weekly Apr2..\n-3,586.74", []),
    ("III Columns\nYTD\nTotals", []),
    ("TSM BREAK EVEN PRI.\nCONTRACTS\n+93\nTSM SHARE PRICE\n$60.15", []),
    ("PLUG is up 7.52% to $6.15 in after-hours\nOptions", []),
    ("Portfolio value\n$12,850.63\n1 Fidelity account", []),
    ("All P&L Components\nStocks\nOptions>", []),
    ("", []),
])
def test_parse_positions(text, expected):
    assert parse_positions(text, SYMBOLS) == [tuple(e) for e in expected]


def test_a_sentence_on_screen_is_not_a_position():
    assert parse_positions("You can call me\nput it away", SYMBOLS) == []


def _utc(year, month, day, hour=12) -> int:
    return int(datetime(year, month, day, hour, tzinfo=timezone.utc).timestamp())


@pytest.mark.parametrize("text, posted, expected", [
    ("Closed on Apr 1, 2025", _utc(2025, 4, 1), 0),
    ("04/17/2025\n04/16/2025", _utc(2025, 4, 20), 3),
    ("Filled Apr 09, 2025 at 10:57 AM", _utc(2025, 4, 12), 3),
    ("1/5/25 ... 30/4/25", _utc(2025, 4, 30), 0),   # day-first: May 1 in the poster's time zone, not January 5
    ("3/4/25", _utc(2025, 3, 10), 6),                # no sign of day-first, so March 4
    ("MAY 02 '25 33.5 Put", _utc(2025, 4, 1), None), # a future expiry says nothing about the trade
    ("Portfolio value", _utc(2025, 4, 1), None),
    ("Jan 02 2019", _utc(2025, 4, 1), None),         # too old to be the trade
])
def test_post_delay(text, posted, expected):
    assert post_delay_days(text, posted) == expected


def test_impossible_dates_are_ignored():
    assert shown_dates("13/13/25 and 99/1/2025") == []
