#!/usr/bin/env python3
"""Build the daily greed and fear index for the market and for chosen stocks.

For each scope and trading day, posts are counted by outcome (gain, loss) and
direction (bull, bear, unknown). Shares of the four classes are taken among posts
with a known direction, because a share of all posts would rise and fall with how
many posts the labeling can read. How much it could read is kept as its own column.

    greed   bullish gains            (H1: predicts large drawdowns)
    fear    bullish losses and bearish gains (H2: predicts large rebounds)

The two parts of fear are kept as columns of their own. A bullish loss may mark
capitulation, while a bearish gain may instead mean that the bears were right, and
counting it as fear is an assumption of this project, not an established measure.

Each column is also turned into a z-score against the previous 60 trading days,
never including the current day. Generic text sentiment, if given, is averaged the
same way so that all feature groups are built alike.

By default the index uses the combined direction (screenshot first, then title, then
body). For robustness checks, --direction-column text_direction or screenshot_direction
builds it from one source alone; a screenshot holding both directions counts as unknown,
as it does in the combined label. Tickers stay as in the main run, so only the
direction labels change.

--screenshot-age asks whether posts that show off an old move drive the result. Many
screenshots show a date (post_delay_days: days from the latest past date on the
screenshot to the post). drop_stale treats posts whose screenshot is 7 or more days old
as unknown; fresh_only keeps a direction only for posts whose screenshot is at most 1
day old. Post counts and the gain share do not change, only the direction labels.

Example
-------
    python src/build_index.py --scopes MARKET TSLA --sentiment data/interim/post_sentiment.parquet
    python src/build_index.py --direction-column screenshot_direction --out data/processed/index_daily_screenshot_only.parquet
    python src/build_index.py --screenshot-age fresh_only --out data/processed/index_daily_fresh_only.parquet

Output
------
    data/processed/index_daily.parquet   one row per scope and trading day (aggregate counts only)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from extract_tickers import nyse_sessions

MARKET_SCOPE = "MARKET"
Z_WINDOW = 60
DIRECTION_COLUMNS = ("direction", "text_direction", "screenshot_direction")
SCREENSHOT_AGES = ("drop_stale", "fresh_only")
STALE_DAYS, FRESH_DAYS = 7, 1
CLASSES = ["bull_gain", "bull_loss", "bear_gain", "bear_loss"]
Z_COLUMNS = ["greed", "fear", "greed_minus_fear", "gain_share", "log_posts", "coverage", "bull_loss_share", "bear_gain_share"]


def log(msg: str) -> None:
    print(msg, flush=True)


def rolling_z(series: pd.Series, window: int = Z_WINDOW) -> pd.Series:
    """Standardize against the previous `window` days; the current day is not part of its own baseline."""
    past = series.shift(1).rolling(window)
    std = past.std().replace(0, np.nan)
    return (series - past.mean()) / std


def use_direction_from(posts: pd.DataFrame, column: str) -> pd.DataFrame:
    """Take the direction from one labeling source; a screenshot with both directions is unknown."""
    if column == "direction":
        return posts
    return posts.assign(direction=posts[column].replace({"mixed": "unknown"}))


def keep_direction_by_age(posts: pd.DataFrame, rule: str | None) -> pd.DataFrame:
    """Treat posts as unknown by how old their screenshot is; posts without a dated screenshot count as not stale."""
    if rule is None:
        return posts
    age = posts["post_delay_days"]
    if rule == "drop_stale":
        keep = ~age.ge(STALE_DAYS).fillna(False).astype(bool)
    elif rule == "fresh_only":
        keep = age.le(FRESH_DAYS).fillna(False).astype(bool)
    else:
        raise ValueError(f"unknown screenshot-age rule {rule!r}")
    return posts.assign(direction=posts["direction"].where(keep, "unknown"))


def select_scope(posts: pd.DataFrame, scope: str) -> pd.DataFrame:
    if scope == MARKET_SCOPE:
        return posts[posts["is_market"]]
    return posts[posts["tickers"].map(lambda found: scope in found)]


def daily_counts(posts: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Posts per day in each outcome and direction, with zeros on days without posts."""
    outcome = posts["flair"].str.lower()
    keys = posts["direction"] + "_" + outcome
    counts = pd.crosstab(posts["trade_date"], keys)
    wanted = CLASSES + ["unknown_gain", "unknown_loss"]
    unexpected = set(keys) - set(wanted)
    if unexpected:  # reindex below would silently drop these posts
        raise ValueError(f"posts outside the known classes: {sorted(unexpected)}")
    return counts.reindex(index=sessions, columns=wanted, fill_value=0).rename_axis("trade_date").rename_axis(None, axis=1)


def add_index_columns(counts: pd.DataFrame) -> pd.DataFrame:
    """Shares and z-scores. Half a post per class keeps days with few posts near neutral."""
    table = counts.copy()
    table["posts"] = table[CLASSES + ["unknown_gain", "unknown_loss"]].sum(axis=1)
    known = table[CLASSES].sum(axis=1)
    table["known"] = known
    table["coverage"] = (known + 0.5) / (table["posts"] + 1)
    table["greed"] = (table["bull_gain"] + 0.5) / (known + 2)
    table["fear"] = (table["bull_loss"] + table["bear_gain"] + 1) / (known + 2)
    table["greed_minus_fear"] = table["greed"] - table["fear"]
    table["bull_loss_share"] = (table["bull_loss"] + 0.5) / (known + 2)  # these two add up to fear
    table["bear_gain_share"] = (table["bear_gain"] + 0.5) / (known + 2)
    gains = table["bull_gain"] + table["bear_gain"] + table["unknown_gain"]
    table["gain_share"] = (gains + 0.5) / (table["posts"] + 1)  # the naive index, which ignores direction
    table["log_posts"] = np.log1p(table["posts"])
    for column in Z_COLUMNS:
        table[f"{column}_z"] = rolling_z(table[column])
    return table


def add_sentiment(table: pd.DataFrame, posts: pd.DataFrame, sentiment: pd.DataFrame | None) -> pd.DataFrame:
    """Daily mean of each sentiment score, with neutral zero on days without posts."""
    if sentiment is None:
        return table
    scores = [c for c in sentiment.columns if c != "id"]
    merged = posts[["id", "trade_date"]].merge(sentiment, on="id", how="left")
    daily = merged.groupby("trade_date")[scores].mean()
    for column in scores:
        table[column] = daily[column].reindex(table.index).fillna(0.0)
        table[f"{column}_z"] = rolling_z(table[column])
    return table


def build_scope(posts: pd.DataFrame, scope: str, sessions: pd.DatetimeIndex, sentiment: pd.DataFrame | None) -> pd.DataFrame:
    chosen = select_scope(posts, scope)
    table = add_index_columns(daily_counts(chosen, sessions))
    table = add_sentiment(table, chosen, sentiment)
    return table.reset_index().assign(scope=scope)


def run(args: argparse.Namespace) -> int:
    posts = use_direction_from(pd.read_parquet(args.posts), args.direction_column)
    posts = keep_direction_by_age(posts, getattr(args, "screenshot_age", None))
    posts = posts[(posts["trade_date"] >= pd.Timestamp(args.start)) & (posts["trade_date"] < pd.Timestamp(args.end))]
    if posts.empty:
        raise SystemExit(f"No posts between {args.start} and {args.end}.")
    all_sessions, _ = nyse_sessions()
    sessions = all_sessions[(all_sessions >= posts["trade_date"].min()) & (all_sessions <= posts["trade_date"].max())]
    sentiment = pd.read_parquet(args.sentiment) if args.sentiment else None

    table = pd.concat([build_scope(posts, scope, sessions, sentiment) for scope in args.scopes], ignore_index=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    for scope, group in table.groupby("scope"):
        log(f"{scope}: {len(group)} days, {int(group['posts'].sum()):,} posts, "
            f"{group['known'].sum() / max(group['posts'].sum(), 1):.1%} with a known direction, "
            f"{(group['posts'] == 0).mean():.1%} of days without posts.")
    log(f"Wrote {out}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build the daily greed and fear index.")
    p.add_argument("--posts", default="data/interim/posts_labeled.parquet")
    p.add_argument("--sentiment", help="optional table of id and sentiment scores")
    p.add_argument("--scopes", nargs="+", default=[MARKET_SCOPE], help="MARKET and any stock tickers")
    p.add_argument("--start", default="2019-10-01", help="first trade date")
    p.add_argument("--end", default="2027-01-01", help="last trade date, exclusive")
    p.add_argument("--direction-column", default="direction", choices=DIRECTION_COLUMNS,
                   help="combined label (default), or one source alone for robustness checks")
    p.add_argument("--screenshot-age", choices=SCREENSHOT_AGES,
                   help="robustness: drop_stale (screenshot 7+ days old counts as unknown) or fresh_only (at most 1 day old)")
    p.add_argument("--out", default="data/processed/index_daily.parquet")
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
