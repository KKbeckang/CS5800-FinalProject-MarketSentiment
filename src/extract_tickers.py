#!/usr/bin/env python3
"""Find the tickers each Gain/Loss post is about and assign it to a trading day.

Reads the weekly JSON Lines files from collect_posts.py and writes one table with
a row per post. This step also picks the stock universe, because the price
download needs that list.

Trading days: a post belongs to the first NYSE session whose close is after the
post, so posts made after the close, on weekends, or on holidays count toward the
next session. Early closes (1 p.m.) and daylight saving are handled by working
with the exact close times in UTC.

Universe: the most-mentioned stocks are chosen from posts before --universe-end,
which is the start of the held-out test year. Choosing them with test-year posts
would leak future information into the test set.

Examples
--------
    python src/extract_tickers.py
    python src/extract_tickers.py --posts data/raw/posts_trial --results data/interim/trial

Output
------
    data/interim/posts_aligned.parquet   one row per post (local only)
    data/interim/ticker_audit.csv        random posts to check by hand (local only)
    data/interim/unmatched_tokens.csv    possible tickers missing from the lists (local only)
    results/tickers/ticker_counts.csv    posts per ticker, with the chosen universe
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import requests

SYMBOL_BASE_URL = "https://www.nasdaqtrader.com/dynamic/SymDir"
SYMBOL_FILES = {"nasdaqlisted.txt": "Symbol", "otherlisted.txt": "ACT Symbol"}

# The API's flair filter matches words, so it also returns "Gain | NFLX" (common in
# spring 2022) and "Verified Gain" (from late 2025). Both are plain trade reports.
# The symbol in the flair is not used: some look like noise, such as "Loss | PL".
PLAIN_FLAIR = re.compile(r"(?:Verified )?(Gain|Loss)(?: \| .+)?")

# Old symbols of companies that are still in the sample under a new one.
RENAMED = {
    "FB": "META", "SQ": "XYZ", "CCIV": "LCID", "DWAC": "DJT", "IPOE": "SOFI",
    "GOOG": "GOOGL", "BRK": "BRK-B", "BRKB": "BRK-B",
}

# Delisted or merged since 2020, so missing from today's exchange lists. Without
# these the universe would quietly exclude the stocks that collapsed.
DELISTED = set("""
ACB APHA ATVI BBBY CEI CS CTXS DISCA EXPR FRC GPS IRNT MMAT MULN NAKD NKLA PSTH REV RIDE
SAVA SBNY SDC SIVB SPRT TRCH TUP TWTR VIAC WISH XLNX ZNGA
""".split())

# Market-wide exposure. Index options and futures are not listed symbols, so they
# are added here; label_direction.py needs the long/inverse split as well.
MARKET_LONG = {"SPY", "QQQ", "SPX", "SPXW", "XSP", "NDX", "NDXP", "ES", "NQ", "VOO", "IVV", "VTI", "DIA",
               "TQQQ", "SPXL", "UPRO", "QLD", "SSO"}
MARKET_INVERSE = {"SQQQ", "SPXS", "SPXU", "SDS", "SH", "PSQ", "QID", "VIX", "VIXW", "UVXY", "UVIX", "VXX"}
MARKET = MARKET_LONG | MARKET_INVERSE
INDEX_SYMBOLS = {"SPX", "SPXW", "XSP", "NDX", "NDXP", "ES", "NQ", "VIX", "VIXW"}

# Real tickers that also read as words, slang, or broker names: accepted only as a
# cashtag or right before an option or share mention ("OPEN calls", "F 12c").
CONTEXT_ONLY = set("""
AI ALL ANY ARE AT BE BIG BULL C CAN CAR CASH COST DD EOD F FOR FUN GO GOOD HAS HE HOPE IBKR IT
LIFE LOVE LOW M MAN NEXT NOW O ON ONE OPEN OUT PLAY R REAL RH RUN S SO SOS SEE T U UP V W X Y Z
""".split())

# Words and slang that happen to be listed symbols; rejected unless written as a cashtag.
STOPWORDS = CONTEXT_ONLY | set("""
A AAA AB AM AMA AN AND APR AS AUG B BACK BEAT BEST BF BOOM BTC BTO BY CEO CFO COO CTO D DAY DEC
DO DR DTE DYOR E EARN EDIT EPS ETF ETH EU EV EVER EXP FA FAST FD FDS FEB FED FF FLY FML FOMO FREE
FTW FULL G GAIN GAINZ GDP GET GF GOLD GOT GT GUH H HARD HERE HIGH HIT HODL HOLD HOME HUGE I IMO
IPO IRA IRS ITM IV J JAN JUL JUN JUST K L LEAP LET LFG LIVE LOL LONG LOSS LOST MACD MAGA MAIN MAKE
MANY MAR MAX ME MOON MORE MOST MOVE MY N NEW NICE NO NOT NOV NYSE OCT ODTE OF OK OR OTC OTM P PDT
PE PM POST PSA PUMP PUT Q REDDIT RIP ROI ROPE RSI SAFE SB SEC SELL SEP SHIP SHORT SOLD STAY STC
STOP SUB TA THE TIL TINY TLDR TO TOP TOS TP TRUE TV TWO UK US USA USD VC VERY WANT WAS WE WELL
WIN WSB WTF YOLO YOU YTD
""".split())

# Accepted in lower case too, since WSB titles are often written that way.
LOWERCASE_TICKERS = {"aapl", "amd", "amzn", "gme", "googl", "msft", "nvda", "pltr", "qqq", "spy", "tsla"}

# Company names, matched exactly as written; ambiguous names ("Robinhood" the
# broker, "Apple" in lower case) are left out or kept case-sensitive on purpose.
COMPANY_NAMES = {
    "Tesla": "TSLA", "tesla": "TSLA", "TESLA": "TSLA", "Nvidia": "NVDA", "nvidia": "NVDA", "NVIDIA": "NVDA",
    "Apple": "AAPL", "Amazon": "AMZN", "Microsoft": "MSFT", "microsoft": "MSFT", "Google": "GOOGL",
    "Alphabet": "GOOGL", "Meta": "META", "Facebook": "META", "Netflix": "NFLX", "netflix": "NFLX",
    "GameStop": "GME", "Gamestop": "GME", "gamestop": "GME", "Palantir": "PLTR", "palantir": "PLTR",
    "Intel": "INTC", "Boeing": "BA", "Disney": "DIS", "Micron": "MU", "Broadcom": "AVGO", "Oracle": "ORCL",
    "Coinbase": "COIN", "coinbase": "COIN", "Rivian": "RIVN", "rivian": "RIVN", "MicroStrategy": "MSTR",
    "Walmart": "WMT", "Costco": "COST", "Salesforce": "CRM", "Spotify": "SPOT", "Snapchat": "SNAP",
    "S&P": "SPX", "SP500": "SPX", "Nasdaq": "NDX", "NASDAQ": "NDX",
}
NAME_RE = re.compile(r"(?<![A-Za-z0-9])(" + "|".join(map(re.escape, COMPANY_NAMES)) + r")(?![A-Za-z0-9])")

URL_RE = re.compile(r"\w+://\S+|www\.\S+|\b[\w.-]+\.(?:com|org|net|io)\S*", re.I)
CASHTAG_RE = re.compile(r"(?<![A-Za-z0-9$])\$([A-Za-z]{1,5})(?![A-Za-z0-9])")
UPPER_RE = re.compile(r"(?<![A-Za-z0-9$/&'.-])([A-Z]{1,5})(?![A-Za-z0-9&'])")
LOWER_RE = re.compile(r"(?<![A-Za-z0-9$/&'.-])(" + "|".join(sorted(LOWERCASE_TICKERS)) + r")(?![A-Za-z0-9&'])")
OPTION_CONTEXT_RE = re.compile(
    r"\s+(?:\d+(?:\.\d+)?[cCpP]\b|\$?\d+(?:\.\d+)?\s*(?:calls?|puts?)\b|(?:calls?|puts?|leaps?|shares)\b)", re.I)
SHOUTING_MIN_WORDS, SHOUTING_MIN_UPPER = 4, 0.7


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Symbol lists
# ---------------------------------------------------------------------------

def load_symbols(folder: Path) -> tuple[set[str], set[str]]:
    """Return (all accepted symbols, those that are ETFs), downloading the lists if needed."""
    folder.mkdir(parents=True, exist_ok=True)
    symbols: set[str] = set()
    etfs: set[str] = set()
    for name, column in SYMBOL_FILES.items():
        path = folder / name
        if not path.exists():
            resp = requests.get(f"{SYMBOL_BASE_URL}/{name}", timeout=60)
            resp.raise_for_status()
            path.write_text(resp.text, encoding="utf-8")
        table = pd.read_csv(path, sep="|", dtype=str, keep_default_na=False)
        table = table[(table["Test Issue"] == "N") & table[column].str.fullmatch(r"[A-Z]{1,5}")]
        symbols.update(table[column])
        etfs.update(table.loc[table["ETF"] == "Y", column])
    symbols |= DELISTED | INDEX_SYMBOLS | set(RENAMED)
    return symbols, etfs | MARKET


# ---------------------------------------------------------------------------
# Ticker extraction
# ---------------------------------------------------------------------------

def is_shouting(text: str) -> bool:
    """All-caps text makes every word look like a ticker."""
    letters = [c for c in text if c.isalpha()]
    if len(text.split()) < SHOUTING_MIN_WORDS or not letters:
        return False
    return sum(c.isupper() for c in letters) / len(letters) >= SHOUTING_MIN_UPPER


def find_tickers(text: str, symbols: set[str]) -> list[str]:
    """Return the distinct tickers in a piece of text, in order of first mention."""
    text = URL_RE.sub(" ", text or "")
    shouting = is_shouting(text)
    found: list[tuple[int, str]] = []

    for m in CASHTAG_RE.finditer(text):
        if m.group(1).upper() in symbols:
            found.append((m.start(), m.group(1).upper()))

    for m in UPPER_RE.finditer(text):
        word = m.group(1)
        if word not in symbols:
            continue
        has_context = OPTION_CONTEXT_RE.match(text, m.end()) is not None
        if word in CONTEXT_ONLY:
            if has_context:
                found.append((m.start(), word))
        elif word not in STOPWORDS and (not shouting or has_context):
            found.append((m.start(), word))

    if not shouting:
        found += [(m.start(), m.group(1).upper()) for m in LOWER_RE.finditer(text)]
        found += [(m.start(), COMPANY_NAMES[m.group(1)]) for m in NAME_RE.finditer(text)]

    ordered: list[str] = []
    for _, ticker in sorted(found):
        ticker = RENAMED.get(ticker, ticker)
        if ticker not in ordered:
            ordered.append(ticker)
    return ordered


def post_tickers(title: str, body: str, symbols: set[str]) -> tuple[list[str], str]:
    """The title says what a post is about; the body, which may list many tickers, is a fallback."""
    tickers = find_tickers(title, symbols)
    if tickers:
        return tickers, "title"
    if body not in ("[removed]", "[deleted]"):
        tickers = find_tickers(body, symbols)
        if tickers:
            return tickers, "body"
    return [], "none"


def unmatched_tokens(texts: pd.Series, symbols: set[str]) -> pd.DataFrame:
    """Cashtags and capital words not in any list, to spot tickers the lists are missing."""
    cashtags: Counter[str] = Counter()
    words: Counter[str] = Counter()
    for text in texts:
        text = URL_RE.sub(" ", text)
        cashtags.update(t.upper() for t in CASHTAG_RE.findall(text) if t.upper() not in symbols)
        if not is_shouting(text):
            words.update(w for w in UPPER_RE.findall(text) if len(w) >= 2 and w not in symbols)
    rows = [{"token": t, "cashtag_count": cashtags[t], "word_count": words[t]} for t in set(cashtags) | set(words)]
    table = pd.DataFrame(rows, columns=["token", "cashtag_count", "word_count"])
    return table.sort_values(["cashtag_count", "word_count"], ascending=False, ignore_index=True)


# ---------------------------------------------------------------------------
# Trading days
# ---------------------------------------------------------------------------

def nyse_sessions(first: str = "2019-10-01", last: str = "2027-01-31") -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Return NYSE session dates and their close times as Unix seconds."""
    cal = xcals.get_calendar("XNYS", start=first, end=last)
    closes = cal.closes
    return pd.DatetimeIndex(closes.index), np.array([ts.timestamp() for ts in closes], dtype=np.int64)


def assign_trade_dates(created_utc: np.ndarray, sessions: pd.DatetimeIndex, closes: np.ndarray) -> pd.DatetimeIndex:
    """Map Unix times to the first session that closes after them; a post at the close rolls over."""
    positions = np.searchsorted(closes, created_utc, side="right")
    if len(created_utc) and positions.max() >= len(sessions):
        raise ValueError("a post is later than the last session in the calendar")
    return sessions[positions]


# ---------------------------------------------------------------------------
# Main table
# ---------------------------------------------------------------------------

def flair_outcome(flair) -> str | None:
    """Gain or Loss, or None for a free-form flair such as "Gain?" that is not a plain trade report."""
    match = PLAIN_FLAIR.fullmatch(flair) if isinstance(flair, str) else None
    return match.group(1) if match else None


def load_posts(folder: Path) -> pd.DataFrame:
    """Read every weekly file, keeping one copy of each post."""
    records: list[dict] = []
    for path in sorted(folder.glob("*/*.jsonl")):
        with path.open(encoding="utf-8") as fh:
            records.extend(json.loads(line) for line in fh)
    if not records:
        raise SystemExit(f"No posts found in {folder}; run collect_posts.py first.")
    posts = pd.DataFrame.from_records(records).drop_duplicates("id", ignore_index=True)
    posts["title"] = posts["title"].fillna("").astype(str)
    posts["selftext"] = posts["selftext"].fillna("").astype(str)
    return posts.sort_values("created_utc", ignore_index=True)


def build_table(posts: pd.DataFrame, symbols: set[str]) -> pd.DataFrame:
    sessions, closes = nyse_sessions()
    table = pd.DataFrame({
        "id": posts["id"],
        "created_utc": posts["created_utc"].astype("int64"),
        "trade_date": assign_trade_dates(posts["created_utc"].to_numpy(dtype=np.int64), sessions, closes),
        "flair": posts["link_flair_text"].map(flair_outcome),
        "title": posts["title"],
        "selftext": posts["selftext"],
        "image_urls": posts["image_urls"],
        "removed_by_category": posts["removed_by_category"],
        "score": posts["score"],
        "num_comments": posts["num_comments"],
    })
    found = [post_tickers(t, b, symbols) for t, b in zip(posts["title"], posts["selftext"])]
    table["tickers"] = [f[0] for f in found]
    table["ticker_source"] = [f[1] for f in found]
    table["is_market"] = [any(t in MARKET for t in f[0]) for f in found]
    return table


def count_tickers(table: pd.DataFrame, etfs: set[str], universe_end: str, top: int) -> pd.DataFrame:
    """Posts per ticker over the whole sample and before the test year, with the chosen universe."""
    rows = table[["trade_date", "tickers"]].explode("tickers").dropna(subset=["tickers"])
    rows["before_test"] = rows["trade_date"] < pd.Timestamp(universe_end)
    counts = rows.groupby("tickers").agg(
        posts=("trade_date", "size"), posts_before_test=("before_test", "sum"),
        first_date=("trade_date", "min"), last_date=("trade_date", "max"),
    ).rename_axis("ticker").reset_index()
    counts["is_etf"] = counts["ticker"].isin(etfs)
    counts = counts.sort_values(["posts_before_test", "posts"], ascending=False, ignore_index=True)
    universe = counts.loc[~counts["is_etf"]].head(top)["ticker"]
    counts["in_universe"] = counts["ticker"].isin(universe)
    return counts


def run(args: argparse.Namespace) -> int:
    symbols, etfs = load_symbols(Path(args.symbols))
    posts = load_posts(Path(args.posts))
    log(f"{len(posts):,} posts, {len(symbols):,} accepted symbols.")

    table = build_table(posts, symbols)
    free_form = table["flair"].isna()
    table = table[~free_form].reset_index(drop=True)
    log(f"Dropped {free_form.sum():,} posts with a free-form flair.")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)

    results = Path(args.results)
    results.mkdir(parents=True, exist_ok=True)
    counts = count_tickers(table, etfs, args.universe_end, args.top)
    counts.to_csv(results / "ticker_counts.csv", index=False)

    audit = table.sample(min(args.audit_size, len(table)), random_state=args.seed).copy()
    audit["tickers"] = audit["tickers"].str.join(" ")
    audit["selftext"] = audit["selftext"].str.slice(0, 200)
    audit["correct"] = ""
    audit[["id", "flair", "title", "selftext", "tickers", "ticker_source", "correct"]].to_csv(
        out.parent / "ticker_audit.csv", index=False, encoding="utf-8-sig")
    unmatched_tokens(table["title"] + "\n" + table["selftext"], symbols).head(500).to_csv(
        out.parent / "unmatched_tokens.csv", index=False)

    source = table["ticker_source"].value_counts()
    log(f"Tickers found in {(table['ticker_source'] != 'none').mean():.1%} of posts "
        f"(title {source.get('title', 0):,}, body {source.get('body', 0):,}, none {source.get('none', 0):,}); "
        f"market posts {table['is_market'].mean():.1%}.")
    log(f"Universe: top {args.top} stocks by posts before {args.universe_end}.")
    log(f"Wrote {out}, {results / 'ticker_counts.csv'}, and an audit sample in {out.parent}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Extract tickers from posts and align posts to trading days.")
    p.add_argument("--posts", default="data/raw/posts", help="folder written by collect_posts.py")
    p.add_argument("--symbols", default="data/raw/symbols", help="folder for the exchange symbol lists")
    p.add_argument("--out", default="data/interim/posts_aligned.parquet")
    p.add_argument("--results", default="results/tickers", help="folder for the aggregate ticker counts")
    p.add_argument("--universe-end", default="2025-11-01", help="universe uses posts before this date")
    p.add_argument("--top", type=int, default=50, help="number of stocks in the universe")
    p.add_argument("--audit-size", type=int, default=100)
    p.add_argument("--seed", type=int, default=5800)
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
