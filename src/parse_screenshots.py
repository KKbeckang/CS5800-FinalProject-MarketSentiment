"""Read positions and dates out of the OCR text of broker screenshots.

Screens differ by broker, but the position is usually on a line of its own:

    NVDA $110 Call 4/25            the symbol and the type on one line
    SMCI SAPPHIRE / MAY 02 '25 33.5 Put      the symbol above the contract
    15 JAN 21 20 / C 100           a C or P next to the contract size
    SPY250417C00500000             the standard option symbol
    AOBC / 381 shares              shares

Only a line that states a position produces a ticker. This keeps out the other
capital words on a screen, such as a currency in "P/L (NOK)" or "III Columns".
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone
from typing import NamedTuple

from extract_tickers import RENAMED, STOPWORDS

CALL, PUT, SHARES = "call", "put", "shares"
MONTHS = {m: i + 1 for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())}
MAX_DATE_AGE_DAYS = 400

OCC_RE = re.compile(r"\b([A-Z]{1,6})(\d{6})([CP])(\d{8})\b")
SYMBOL_STRIKE_SUFFIX_RE = re.compile(r"\b([A-Z]{1,5})\s+\$?\d+(?:\.\d+)?([CP])\b")
SYMBOL_STRIKE_TYPE_RE = re.compile(r"\(?\b([A-Z]{1,5})\b\)?\s+\$\d+(?:\.\d+)?\s+(Call|Put|CALL|PUT)s?\b")
TYPE_WORD_RE = re.compile(r"(?<![A-Za-z])(Calls?|Puts?|CALLS?|PUTS?)(?![A-Za-z])")
LOWER_TYPE_RE = re.compile(r"\d\s+(call|put)s?\b")
CONTRACT_SIZE_RE = re.compile(r"^([CP])\s+100\b")
SHARE_COUNT_RE = re.compile(r"(?<![$\d.,])\d[\d,]*(?:\.\d+)?\s+shares?\b(?!\s*price|\s*,\s*(?:call|put))", re.I)
SYMBOL_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9$/&'.-])\(?([A-Z]{2,5})\)?(?![A-Za-z0-9&'/])")

# Words on broker screens that are also listed symbols.
SCREEN_WORDS = set("""
ALL ASK AVG BID BOX BUY DAY FILL HIGH LOW LTE MAX MKT OPEN PL QTY SELL TOTAL TRADE USD VOLUME YTD
""".split())

WORD_DATE_RE = re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(\d{1,2}),?\s+(20\d\d)\b", re.I)
DAY_FIRST_DATE_RE = re.compile(r"\b(\d{1,2})\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+'?(\d{2})\b", re.I)
SLASH_DATE_RE = re.compile(r"(?<![\d/])(\d{1,2})/(\d{1,2})/(20\d\d|\d{2})(?![\d/])")


class Position(NamedTuple):
    ticker: str | None
    kind: str


def _canonical(symbol: str | None) -> str | None:
    return RENAMED.get(symbol, symbol) if symbol else None


def _line_symbol(line: str, symbols: set[str]) -> str | None:
    """The first token on a line that can be a symbol, ignoring common screen words."""
    for token in SYMBOL_TOKEN_RE.findall(line):
        if token in symbols and token not in STOPWORDS and token not in SCREEN_WORDS:
            return token
    return None


def _kind(word: str) -> str:
    return CALL if word[0] in "cC" else PUT


def parse_positions(text: str, symbols: set[str]) -> list[Position]:
    """All distinct positions stated on a screenshot, in reading order."""
    found: list[Position] = []
    current: str | None = None
    for line in (raw.strip() for raw in (text or "").splitlines()):
        if not line:
            continue
        symbol = _line_symbol(line, symbols)
        if symbol:
            current = symbol

        occ = list(OCC_RE.finditer(line))
        if occ:
            found += [Position(_canonical(m.group(1)), _kind(m.group(3))) for m in occ]
            continue
        # The symbol-and-strike forms are strong enough to accept delisted symbols not in the lists.
        strong = SYMBOL_STRIKE_TYPE_RE.search(line) or SYMBOL_STRIKE_SUFFIX_RE.search(line)
        if strong:
            current = strong.group(1)
            found.append(Position(_canonical(current), _kind(strong.group(2))))
            continue
        kind_word = TYPE_WORD_RE.search(line) or LOWER_TYPE_RE.search(line) or CONTRACT_SIZE_RE.match(line)
        if kind_word:
            found.append(Position(_canonical(current), _kind(kind_word.group(1))))
        elif SHARE_COUNT_RE.search(line):
            found.append(Position(_canonical(current), SHARES))
    return list(dict.fromkeys(found))


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year if year > 100 else 2000 + year, month, day)
    except ValueError:
        return None


def shown_dates(text: str) -> list[date]:
    """Every full date on a screenshot. A slash date with a first part over 12 makes them all day-first."""
    found = [_safe_date(int(y), MONTHS[m[:3].lower()], int(d)) for m, d, y in WORD_DATE_RE.findall(text or "")]
    found += [_safe_date(int(y), MONTHS[m[:3].lower()], int(d)) for d, m, y in DAY_FIRST_DATE_RE.findall(text or "")]
    slashes = SLASH_DATE_RE.findall(text or "")
    day_first = any(int(first) > 12 for first, _, _ in slashes)
    for first, second, year in slashes:
        month, day = (second, first) if day_first else (first, second)
        found.append(_safe_date(int(year), int(month), int(day)))
    return [d for d in found if d]


def post_delay_days(text: str, created_utc: int) -> int | None:
    """Days from the latest past date shown on a screenshot to the post; None if no date shows.

    Time zones can put a screenshot's date a day ahead of UTC, so that counts as zero.
    This gives a lower bound on how old a trade is: a screen may also list older ones.
    """
    posted = datetime.fromtimestamp(created_utc, tz=timezone.utc).date()
    past = [d for d in shown_dates(text)
            if d <= posted + timedelta(days=1) and (posted - d).days <= MAX_DATE_AGE_DAYS]
    return max((posted - max(past)).days, 0) if past else None
