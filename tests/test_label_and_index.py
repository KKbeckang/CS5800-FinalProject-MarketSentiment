"""Tests for src/label_direction.py and src/build_index.py.

Most text cases below are real WSB titles from the trial collection.

Run from the repository root:
    python -m pytest -q tests
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import build_index as bi  # noqa: E402
import label_direction as ld  # noqa: E402


@pytest.mark.parametrize("title, tickers, expected", [
    ("700+% up on these long term QQQ Puts - held for a month+", ["QQQ"], "bear"),
    ("Plus $119k on puts. Still holding.", [], "bear"),
    ("Shorted the Stock Market for $1.34 ama", [], "bear"),
    ("SBUX Puts Earnings Gain", ["SBUX"], "bear"),
    ("Panic sold my call and missed out on 10k", [], "bull"),
    ("SPY and QQQ calls", ["SPY", "QQQ"], "bull"),
    ("I got my $SPY call post removed 5x today", ["SPY"], "bull"),
    ("Sold 300c at the top", [], "bull"),
    ("VIX call from -50% to +90%", ["VIX"], "bear"),          # a volatility call is a bearish bet
    ("SQQQ calls are printing", ["SQQQ"], "bear"),
    ("SQQQ puts got crushed", ["SQQQ"], "bull"),
    ("Shorting UVXY again", ["UVXY"], "bull"),
    ("SQQQ and TSLA calls", ["SQQQ", "TSLA"], "unknown"),     # which one the calls are on is unclear
    ("Bought both calls and puts on GME", ["GME"], "unknown"),
    ("You can call me now Mr prediction", [], "unknown"),
    ("Margin call incoming", [], "unknown"),
    ("Great earnings call today", [], "unknown"),
    ("Bro I put in an order for VTI", ["VTI"], "unknown"),
    ("Anyone else get their 3:30p scratch offs?", [], "unknown"),
    ("Short term gains are taxed", [], "unknown"),
    ("Riding the short squeeze", [], "unknown"),
    ("Holding for the long term", [], "unknown"),
    ("$5k to $1.2 Million", [], "unknown"),
])
def test_direction_from_title(title, tickers, expected):
    assert ld.post_direction(title, "", tickers)[0] == expected


def test_body_is_a_fallback_and_cannot_override_a_mixed_title():
    assert ld.post_direction("Big win", "It was TSLA puts", ["TSLA"]) == ("bear", "body")
    assert ld.post_direction("TSLA calls", "I also hold puts", ["TSLA"]) == ("bull", "title")
    assert ld.post_direction("Big win", "[removed]", []) == ("unknown", "none")
    assert ld.post_direction("Calls and puts", "calls only, really", []) == ("unknown", "none")


def test_screenshot_direction_flips_inverse_products_and_reports_mixed():
    P = ld.Position
    assert ld.positions_direction([P("NVDA", "call"), P("AMD", "shares")]) == "bull"
    assert ld.positions_direction([P("SPY", "put")]) == "bear"
    assert ld.positions_direction([P("SQQQ", "call")]) == "bear"
    assert ld.positions_direction([P("VIX", "put")]) == "bull"
    assert ld.positions_direction([P("UNH", "call"), P("UNH", "put")]) == "mixed"
    assert ld.positions_direction([]) == "unknown"


def test_screenshots_outrank_text_and_a_mixed_screen_means_unknown():
    assert ld.combine_layers("bull", "title", "bear") == ("bear", "ocr")
    assert ld.combine_layers("unknown", "none", "bull") == ("bull", "ocr")
    assert ld.combine_layers("bull", "title", "mixed") == ("unknown", "none")
    assert ld.combine_layers("bear", "body", "unknown") == ("bear", "body")


def test_ocr_layer_adds_tickers_and_timing_for_all_posts():
    posted = 1_743_500_000  # 2025-04-01 UTC
    posts = pd.DataFrame({
        "id": ["a", "b", "c"], "created_utc": [posted] * 3, "tickers": [[], ["TSLA"], []],
        "is_market": [False, False, False], "direction": ["unknown", "bull", "unknown"],
        "direction_source": ["none", "title", "none"],
    })
    ocr = pd.DataFrame({"id": ["a", "b"], "n_read": [1, 1],
                        "ocr_text": ["SPY $470 Put 4/9\nClosed on Mar 29, 2025", "Portfolio value"]})
    table = ld.add_ocr_layer(posts, ocr, {"SPY", "TSLA"}).set_index("id")

    assert table.loc["a", "direction"] == "bear" and table.loc["a", "direction_source"] == "ocr"
    assert table.loc["a", "tickers"] == ["SPY"] and table.loc["a", "is_market"]
    assert table.loc["a", "post_delay_days"] == 3
    assert table.loc["b", "direction"] == "bull" and table.loc["b", "tickers"] == ["TSLA"]
    assert pd.isna(table.loc["b", "post_delay_days"])
    assert table.loc["c", "n_read"] == 0 and table.loc["c", "direction"] == "unknown"  # no OCR record at all


def _posts(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame([{"id": f"p{i}", "trade_date": pd.Timestamp(d), "flair": flair, "direction": direction,
                          "tickers": ["SPY"], "is_market": True}
                         for i, (d, flair, direction) in enumerate(rows)])


def test_counts_shares_and_empty_days():
    sessions = pd.DatetimeIndex(["2025-04-01", "2025-04-02", "2025-04-03"])
    posts = _posts([("2025-04-01", "Gain", "bull"), ("2025-04-01", "Gain", "bull"), ("2025-04-01", "Loss", "bull"),
                    ("2025-04-01", "Gain", "bear"), ("2025-04-01", "Loss", "unknown"), ("2025-04-03", "Gain", "bear")])
    table = bi.add_index_columns(bi.daily_counts(posts, sessions))
    first = table.loc["2025-04-01"]
    assert (first["bull_gain"], first["bull_loss"], first["bear_gain"], first["bear_loss"]) == (2, 1, 1, 0)
    assert first["posts"] == 5 and first["known"] == 4
    assert first["greed"] == pytest.approx(2.5 / 6)        # share among posts with a known direction
    assert first["fear"] == pytest.approx(3 / 6)           # bull losses plus bear gains
    assert first["gain_share"] == pytest.approx(3.5 / 6)   # the naive index counts unknown posts too

    empty = table.loc["2025-04-02"]
    assert empty["posts"] == 0 and empty["greed"] == pytest.approx(0.25) and empty["fear"] == pytest.approx(0.5)


def test_the_parts_of_fear_add_up_to_fear():
    sessions = pd.DatetimeIndex(["2025-04-01", "2025-04-02"])
    posts = _posts([("2025-04-01", "Gain", "bull"), ("2025-04-01", "Loss", "bull"), ("2025-04-01", "Gain", "bear"), ("2025-04-01", "Gain", "bear")])
    table = bi.add_index_columns(bi.daily_counts(posts, sessions))
    first = table.loc["2025-04-01"]
    assert first["bull_loss_share"] == pytest.approx(1.5 / 6) and first["bear_gain_share"] == pytest.approx(2.5 / 6)
    assert (table["bull_loss_share"] + table["bear_gain_share"]).to_numpy() == pytest.approx(table["fear"].to_numpy())
    assert {"bull_loss_share_z", "bear_gain_share_z"} <= set(table.columns)


def test_a_post_outside_the_known_classes_stops_the_count():
    sessions = pd.DatetimeIndex(["2025-04-01"])
    with pytest.raises(ValueError, match="gain \\| nflx"):
        bi.daily_counts(_posts([("2025-04-01", "Gain", "bull"), ("2025-04-01", "Gain | NFLX", "bull")]), sessions)


def test_market_scope_and_stock_scope_pick_their_own_posts():
    posts = pd.DataFrame({"tickers": [["SPY"], ["TSLA"], ["TSLA", "NVDA"]], "is_market": [True, False, False]})
    assert len(bi.select_scope(posts, "MARKET")) == 1
    assert len(bi.select_scope(posts, "TSLA")) == 2
    assert len(bi.select_scope(posts, "NVDA")) == 1


def test_z_score_never_uses_the_current_day_or_the_future():
    rng = np.random.default_rng(1)
    series = pd.Series(rng.standard_normal(200))
    base = bi.rolling_z(series)
    assert base.iloc[:60].isna().all() and base.iloc[60:].notna().all()

    jumped_today = series.copy()
    jumped_today.iloc[100] = 50.0
    changed = bi.rolling_z(jumped_today)
    assert changed.iloc[:100].equals(base.iloc[:100]), "the future changed an earlier z-score"
    assert changed.iloc[100] > 20, "a day should stand out against its own past"


def test_constant_history_gives_no_z_score_instead_of_infinity():
    assert bi.rolling_z(pd.Series([1.0] * 100)).dropna().empty


def test_sentiment_is_averaged_per_day_with_neutral_empty_days():
    sessions = pd.DatetimeIndex(["2025-04-01", "2025-04-02"])
    posts = _posts([("2025-04-01", "Gain", "bull"), ("2025-04-01", "Loss", "bear")])
    sentiment = pd.DataFrame({"id": ["p0", "p1"], "vader": [0.8, -0.2]})
    table = bi.add_sentiment(bi.add_index_columns(bi.daily_counts(posts, sessions)), posts, sentiment)
    assert table.loc["2025-04-01", "vader"] == pytest.approx(0.3)
    assert table.loc["2025-04-02", "vader"] == 0.0


def test_one_source_alone_can_supply_the_direction_and_a_mixed_screen_is_unknown():
    posts = pd.DataFrame({"direction": ["bull", "bear", "unknown"], "text_direction": ["bear", "unknown", "bull"],
                          "screenshot_direction": ["bull", "mixed", "unknown"]})
    assert list(bi.use_direction_from(posts, "direction")["direction"]) == ["bull", "bear", "unknown"]
    assert list(bi.use_direction_from(posts, "text_direction")["direction"]) == ["bear", "unknown", "bull"]
    screenshot = bi.use_direction_from(posts, "screenshot_direction")
    assert list(screenshot["direction"]) == ["bull", "unknown", "unknown"]
    assert list(posts["direction"]) == ["bull", "bear", "unknown"]  # the input is left as it was


def test_screenshot_age_rules_only_blank_the_direction():
    posts = pd.DataFrame({"direction": ["bull", "bear", "bull", "bear", "bull"],
                          "post_delay_days": pd.array([0, 1, 6, 7, None], dtype="Int64"),
                          "flair": ["Gain"] * 5})
    stale = bi.keep_direction_by_age(posts, "drop_stale")
    assert list(stale["direction"]) == ["bull", "bear", "bull", "unknown", "bull"]  # no date: not stale
    fresh = bi.keep_direction_by_age(posts, "fresh_only")
    assert list(fresh["direction"]) == ["bull", "bear", "unknown", "unknown", "unknown"]  # no date: not fresh
    assert list(fresh["flair"]) == list(posts["flair"]) and len(fresh) == len(posts)
    assert bi.keep_direction_by_age(posts, None) is posts
