#!/usr/bin/env python3
"""Label each post as a bullish or bearish position, from its text and screenshots.

The flair says whether a post is a gain or a loss; this step adds which way the
position pointed. Posts it cannot decide stay "unknown"; the classifier trained on
hand labels comes later.

Rules: calls and shares are bullish; puts and shorts are bearish; both signs in one
text means unknown. Positions in inverse or volatility products point the other way,
so a VIX call is bearish.

Layers, strongest first: a position stated in a screenshot, then the title, then the
body. A screenshot showing both directions means unknown, whatever the title says.
Tickers read from screenshots are added to the post's tickers, so that every feature
group gets them and direction cannot win just by reaching more posts.

Example
-------
    python src/label_direction.py --ocr data/interim/ocr_text.jsonl

Output
------
    data/interim/posts_labeled.parquet   the aligned posts plus direction columns (local only)
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

from extract_tickers import MARKET, MARKET_INVERSE, load_symbols
from parse_screenshots import PUT, Position, parse_positions, post_delay_days

# Single-stock and sector inverse funds, on top of the market ones.
INVERSE_PRODUCTS = MARKET_INVERSE | {"SOXS", "TSLQ", "TSLS", "TSLZ", "NVD", "NVDQ", "LABD", "FAZ", "TZA", "SRTY", "UVIX"}

UNREMOVED = re.compile(r"^\[(?:removed|deleted)\]$")

_NOT_AN_OPTION = r"(?<!margin )(?<!earnings )(?<!conference )(?<!phone )"
_OPTION_SINGULAR = r"\b(?:my|these|this|those)\s+{0}\b|\b{0}\s+options?\b|(?<![:\d.])\$?\d[\d.,]*\s*(?:strike\s+)?{0}\b"
_STRIKE_SUFFIX = r"(?<![:\d.])\$?\d{{2,}}(?:\.\d+)?{0}\b"  # 300c, $84.5p; "3:30p" is a time

CALL_RE = re.compile(_NOT_AN_OPTION + r"\bcalls\b|" + _OPTION_SINGULAR.format("call") + "|" + _STRIKE_SUFFIX.format("c"), re.I)
PUT_RE = re.compile(r"\bputs\b(?!\s+(?:me|it|us|him|her|them)\b)|" + _OPTION_SINGULAR.format("put") + "|" + _STRIKE_SUFFIX.format("p"), re.I)
SYMBOL_THEN_OPTION = re.compile(r"\b[A-Z]{2,5}\s+(call|put)\b", re.I)  # "SPY call"; the capitals are checked below

SHORT_RE = re.compile(
    r"\bshort(?:ed|ing|s)?\b(?![\s-]*(?:term|time|while|squeeze|story|answer|interest|sellers?|period|lived|version|dated))"
    r"|gay\s*bears?|🌈\s*🐻", re.I)
LONG_RE = re.compile(r"\b(?:went|going|am|i'?m|stay(?:ed|ing)?)\s+long\b|\bshares\b", re.I)
LONG_SYMBOL_RE = re.compile(r"\b[Ll]ong\s+\$?[A-Z]{2,5}\b")

BULL, BEAR, UNKNOWN, MIXED = "bull", "bear", "unknown", "mixed"


def text_signs(text: str) -> set[int]:
    """Which position signs a text mentions: +1 bullish, -1 bearish, before any inverse flip."""
    signs: set[int] = set()
    if CALL_RE.search(text):
        signs.add(1)
    if PUT_RE.search(text):
        signs.add(-1)
    for m in SYMBOL_THEN_OPTION.finditer(text):
        if m.group(0).split()[0].isupper():
            signs.add(1 if m.group(1).lower() == "call" else -1)
    if SHORT_RE.search(text):
        signs.add(-1)
    if LONG_RE.search(text) or LONG_SYMBOL_RE.search(text):
        signs.add(1)
    return signs


def decide(signs: set[int], tickers: list[str]) -> str:
    if len(signs) != 1:
        return UNKNOWN
    inverse = [t in INVERSE_PRODUCTS for t in tickers]
    if any(inverse) and not all(inverse):  # "SQQQ and TSLA calls": cannot tell which one the text means
        return UNKNOWN
    sign = next(iter(signs)) * (-1 if inverse and all(inverse) else 1)
    return BULL if sign > 0 else BEAR


def post_direction(title: str, body: str, tickers: list[str]) -> tuple[str, str]:
    """Return the direction and which text decided it."""
    direction = decide(text_signs(title), list(tickers))
    if direction != UNKNOWN:
        return direction, "title"
    if len(text_signs(title)) < 2 and not UNREMOVED.match(body or ""):  # the title being mixed is final
        direction = decide(text_signs(body or ""), list(tickers))
        if direction != UNKNOWN:
            return direction, "body"
    return UNKNOWN, "none"


def positions_direction(positions: list[Position]) -> str:
    """What the positions on a screenshot add up to, after flipping inverse products."""
    signs = set()
    for position in positions:
        sign = -1 if position.kind == PUT else 1
        signs.add(-sign if position.ticker in INVERSE_PRODUCTS else sign)
    if not signs:
        return UNKNOWN
    if len(signs) > 1:
        return MIXED
    return BULL if signs == {1} else BEAR


def combine_layers(text_direction: str, text_source: str, screenshot: str) -> tuple[str, str]:
    """The final direction and where it came from."""
    if screenshot in (BULL, BEAR):
        return screenshot, "ocr"
    if screenshot == MIXED:
        return UNKNOWN, "none"
    return text_direction, text_source


def load_ocr(path: str) -> pd.DataFrame:
    return pd.read_json(path, lines=True, dtype={"id": str})[["id", "n_read", "text"]].rename(columns={"text": "ocr_text"})


def add_ocr_layer(posts: pd.DataFrame, ocr: pd.DataFrame, symbols: set[str]) -> pd.DataFrame:
    """Combine screenshots with the text labels, adding what they tell about tickers and timing."""
    table = posts.merge(ocr, on="id", how="left")
    table["ocr_text"] = table["ocr_text"].fillna("")
    table["n_read"] = table["n_read"].fillna(0).astype(int)
    positions = [parse_positions(text, symbols) for text in table["ocr_text"]]

    combined = [combine_layers(d, s, positions_direction(p))
                for d, s, p in zip(table["direction"], table["direction_source"], positions)]
    table["text_direction"] = table["direction"]
    table["screenshot_direction"] = [positions_direction(p) for p in positions]
    table["direction"] = [c[0] for c in combined]
    table["direction_source"] = [c[1] for c in combined]

    table["tickers"] = [list(dict.fromkeys(list(found) + [p.ticker for p in pos if p.ticker]))
                        for found, pos in zip(table["tickers"], positions)]
    table["is_market"] = [any(t in MARKET for t in found) for found in table["tickers"]]
    table["post_delay_days"] = pd.array([post_delay_days(text, created) if text else None for text, created
                                         in zip(table["ocr_text"], table["created_utc"])], dtype="Int64")
    return table.drop(columns="ocr_text")


def run(args: argparse.Namespace) -> int:
    posts = pd.read_parquet(args.posts)
    found = [post_direction(t, b, k) for t, b, k in zip(posts["title"], posts["selftext"], posts["tickers"])]
    posts["direction"] = [f[0] for f in found]
    posts["direction_source"] = [f[1] for f in found]
    if args.ocr:
        symbols, _ = load_symbols(Path(args.symbols))
        posts = add_ocr_layer(posts, load_ocr(args.ocr), symbols)
        both = posts[posts["text_direction"].isin([BULL, BEAR]) & posts["screenshot_direction"].isin([BULL, BEAR])]
        if len(both):
            agree = (both["text_direction"] == both["screenshot_direction"]).mean()
            print(f"Text and screenshots both decide {len(both):,} posts and agree on {agree:.1%}.", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    posts.to_parquet(out, index=False)
    shares = posts["direction"].value_counts(normalize=True)
    sources = posts["direction_source"].value_counts()
    print(f"{len(posts):,} posts: " + ", ".join(f"{k} {v:.1%}" for k, v in shares.items())
          + "; decided by " + ", ".join(f"{k} {v:,}" for k, v in sources.items() if k != "none") + f". Wrote {out}.", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Label posts as bullish or bearish from their text and screenshots.")
    p.add_argument("--posts", default="data/interim/posts_aligned.parquet")
    p.add_argument("--ocr", help="text read by ocr_posts.py; without it only titles and bodies are used")
    p.add_argument("--symbols", default="data/raw/symbols")
    p.add_argument("--out", default="data/interim/posts_labeled.parquet")
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
