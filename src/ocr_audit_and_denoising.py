#!/usr/bin/env python3
"""Pillar I & Tier B1: Multimodal OCR Audit, ML Information Ceiling, Parser V2,
Causal Empirical-Bayes / Heteroskedastic Kalman Denoising, and Dollar-Stake Audit.

Strictly PRE-TEST ONLY: all posts, prices, and VIX series are hard-sliced strictly
before ``2025-11-01`` BEFORE constructing any forward return, volatility, or
drawdown/rebound target. Never writes or prints raw WSB post text or usernames.

Outputs (written to ``results/deep_exploration/``):
  1. ``ocr_taxonomy.csv``          — 71,182 undecided readable OCR taxonomy, SPY
                                     breakdown, brokerages, hidden tickers, and
                                     ``SHORT_RE`` false-bear agreement audit.
  2. ``ocr_ml_and_parser_v2.csv``  — 5-fold stripped CV vs disjoint holdout ML
                                     information ceiling (5 model families +
                                     category breakdown) and Parser V2 ablation,
                                     era stability, and R3 vs R1+R2 composition.
  3. ``denoising_comparison.csv``  — Strictly causal EB-BB, Heteroskedastic Kalman,
                                     EWMA5(Laplace), EWMA5(EB), and 9.5x ALL_WSB
                                     pooling: noise share, 1-day r_{t-1} & 5-day r5
                                     echoes, causality perturbation proof, clipped
                                     Panel-8 (+/-5 & min_std=1e-2) recovery, and
                                     strict pre-test lead-lag & WF contrasts.
  4. ``dollar_stakes_tier_b1.csv`` — High-purity Tier 1 (labeled_stake) + Tier 2
                                     (signed_pnl) dollar-stake validation, separate
                                     T1 vs T2 controlled Date + PureTextTicker FE
                                     Gain% gradients, yearly stability, and strict
                                     pre-test whale-weighted SPY lead-lag & WF.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import betaln
from scipy.stats import spearmanr
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from build_index import Z_WINDOW, rolling_z  # noqa: E402
from extract_tickers import COMPANY_NAMES, MARKET, STOPWORDS, load_symbols, nyse_sessions  # noqa: E402
from label_direction import (  # noqa: E402
    BEAR,
    BULL,
    INVERSE_PRODUCTS,
    MIXED,
    PUT_RE,
    SHORT_RE,
    SYMBOL_THEN_OPTION,
    UNKNOWN,
    combine_layers,
    positions_direction,
)
from lead_lag import (  # noqa: E402
    LAG_ORDERS,
    MIN_SHIFT,
    classify,
    distinct_shifts,
    forward_test,
    future_return,
    lags_of,
    price_controls,
    reverse_test,
)
from parse_screenshots import (  # noqa: E402
    CALL,
    CONTRACT_SIZE_RE,
    LOWER_TYPE_RE,
    OCC_RE,
    PUT,
    SCREEN_WORDS,
    SHARE_COUNT_RE,
    SHARES,
    SYMBOL_STRIKE_SUFFIX_RE,
    SYMBOL_STRIKE_TYPE_RE,
    SYMBOL_TOKEN_RE,
    TYPE_WORD_RE,
    Position,
    _canonical,
    _kind,
    _line_symbol,
    parse_positions,
)
from text_sentiment import post_text  # noqa: E402
from train_models import (  # noqa: E402
    block_bootstrap_diff,
    make_models,
    make_target,
    out_of_fold_scores,
    price_features,
)

PRE_TEST_END = pd.Timestamp("2025-11-01")
PANEL_STOCKS = ["TSLA", "NVDA", "AAPL", "AMD", "GME", "AMZN", "PLTR", "AMC"]
SEED = 5800


# =============================================================================
# 1. OCR Taxonomy & Brokerage Classification Patterns
# =============================================================================
BROKER_PATTERNS = {
    "Robinhood": re.compile(
        r"\brobinhood\b|\bbuying\s+power\b|\bportfolio\s+diversity\b|\byour\s+position\b"
        r"|\byour\s+market\s+value\b|\bfree\s+stock\b|\btoday.{0,3}s?\s+return\b"
        r"|\bchance\s+of\s+profit\b|\byour\s+equity\b|\bgold\s+buying\s+power\b",
        re.I,
    ),
    "Webull": re.compile(
        r"\bwebull\b|\bopen\s+p&l\b|\bday.{0,2}s\s+p&l\b|\bnet\s+account\s+value\b"
        r"|\border\s+book\b|\btime\s*&\s*sales\b|\bmkt\s*val\b|\bpaper\s+trading\b"
        r"|\bp&l\s*%\b|\bunrealized\s+p&l\b.*\bwebull\b",
        re.I,
    ),
    "Schwab_TD_ToS": re.compile(
        r"\bschwab\b|\bameritrade\b|\bthinkorswim\b|\bp/l\s+open\b|\bp/l\s+day\b"
        r"|\bp/l\s+ytd\b|\bnet\s+liq\b|\bday\s+trades\s+left\b|\bmark\s+change\b"
        r"|\boption\s+buying\s+power\b|\bstock\s+buying\s+power\b|\btos\b",
        re.I,
    ),
    "Fidelity": re.compile(
        r"\bfidelity\b|\btotal\s+gain/loss\b|\btoday.{0,2}s\s+gain/loss\b"
        r"|\bcost\s+basis\b.*\bcurrent\s+value\b|\bcurrent\s+value\b.*\bcost\s+basis\b"
        r"|\bactive\s+trader\s+pro\b|\blast\s+price\b.*\btoday.{0,2}s\s+gain\b",
        re.I | re.S,
    ),
    "IBKR": re.compile(
        r"\bibkr\b|\binteractive\s+brokers\b|\bexcess\s+liquidity\b|\bnet\s+liquidation\b"
        r"|\bunrealized\s+p&?l\b|\brealized\s+p&?l\b|\bdaily\s+p&?l\b|\bmaint\s+margin\b",
        re.I,
    ),
    "ETrade": re.compile(
        r"\be\*?trade\b|\bpower\s+e\*?trade\b|\bprice\s+paid\b|\bday.{0,2}s?\s+gain\s*\$\b",
        re.I,
    ),
    "Vanguard": re.compile(r"\bvanguard\b|\bsettlement\s+fund\b|\btotal\s+credits\b", re.I),
    "Tastytrade": re.compile(r"\btastytrade\b|\btastyworks\b|\bext\s+val\b|\bpop\s+\d+%\b", re.I),
    "Other_Broker": re.compile(
        r"\bwealthsimple\b|\bquestrade\b|\btrading\s*212\b|\bdegiro\b|\bmoomoo\b"
        r"|\bsofi\s+invest\b|\bcash\s+app\b|\bcharles\s+schwab\b|\bmerrill\b"
        r"|\bchase\s+you\s+invest\b|\bpublic\.com\b|\bfirsttrade\b|\bfirstrade\b"
        r"|\btradestation\b|\bplus500\b|\betoro\b|\big\s+markets\b|\bsaxo\b",
        re.I,
    ),
}

TAX_PATTERNS = {
    "rh_your_position": re.compile(r"\byour\s+position\b", re.I),
    "standalone_shares_line": re.compile(r"(?m)^\s*shares\s*$", re.I),
    "any_shares_word": re.compile(r"\bshares?\b", re.I),
    "avg_cost": re.compile(r"\b(?:avg\.?|average)\s+(?:cost|price)\b|\bcost\s+basis\b|\bprice\s+paid\b", re.I),
    "portfolio_diversity": re.compile(r"\bportfolio\s+diversity\b", re.I),
    "market_value_or_equity": re.compile(r"\b(?:market\s+value|current\s+value|your\s+equity|equity|mkt\s*val)\b", re.I),
    "quantity_label": re.compile(r"(?m)^\s*(?:qty|quantity|pos(?:ition)?)\s*$", re.I),
    "total_or_todays_return": re.compile(
        r"\btotal\s+return\b|\btoday.{0,3}s?\s+return\b|\btotal\s+gain/?loss\b"
        r"|\btoday.{0,3}s?\s+gain/?loss\b|\bopen\s+p&?l\b|\bp/l\s+open\b|\bunrealized\s+p&?l\b",
        re.I,
    ),
    "opt_ui_terms": re.compile(
        r"\bcontracts?\b|\bexp(?:iration)?\s*date\b|\bbreakeven\b|\bchance\s+of\s+profit\b"
        r"|\bo[np]tions?\b|\bstrike\b|\bimplied\s+vol(?:atility)?\b|\btheta\b|\bdelta\b|\bgamma\b|\bvega\b"
        r"|\bopen\s+interest\b|\bbuy\s+to\s+open\b|\bsell\s+to\s+close\b|\bsell\s+to\s+open\b|\bbuy\s+to\s+close\b",
        re.I,
    ),
    "call_ocr_typo": re.compile(r"(?<![A-Za-z])(?:ca[1il|]{2}s?|c[a@]ll?s?|ca1s|cail[s]?|c4lls?)(?![A-Za-z])", re.I),
    "put_ocr_typo": re.compile(r"(?<![A-Za-z])(?:pu[1l7]s?|p[uv]t[5s]?|pvts?)(?![A-Za-z])", re.I),
    "lowercase_call_word": re.compile(r"(?<![A-Za-z])calls?(?![A-Za-z])"),
    "lowercase_put_word": re.compile(r"(?<![A-Za-z])puts?(?![A-Za-z])"),
    "date_strike_C": re.compile(
        r"(?:\d{1,2}/\d{1,2}(?:/\d{2,4})?|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\s+\d{1,2})\s+\$?\d+(?:\.\d+)?\s*C\b",
        re.I,
    ),
    "date_strike_P": re.compile(
        r"(?:\d{1,2}/\d{1,2}(?:/\d{2,4})?|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\s+\d{1,2})\s+\$?\d+(?:\.\d+)?\s*P\b",
        re.I,
    ),
    "occ_relaxed": re.compile(r"\b[A-Z]{1,6}\s*\d{6}\s*[CP]\s*\d{5,8}\b"),
    "portfolio_summary": re.compile(
        r"\binvesting\b|\bbuying\s+power\b|\baccount\s+value\b|\bnet\s+account\s+value\b"
        r"|\bnet\s+liq(?:uidation)?\b|\btotal\s+account\b|\bportfolio\s+value\b"
        r"|\ball\s+time\b|\bpast\s+(?:day|week|month|year)\b|\b1d\b.*\b1w\b.*\b1m\b",
        re.I | re.S,
    ),
    "time_range_tabs": re.compile(r"(?:\b1d\b.*\b1w\b|\b1w\b.*\b1m\b|\b1m\b.*\b3m\b|\b3m\b.*\b1y\b)", re.I | re.S),
    "quote_stats": re.compile(
        r"\btoday.{0,2}s\s+volume\b|\b52[- ]?w(?:ee)?k\b|\bmarket\s+cap\b|\bp/e\s+ratio\b"
        r"|\bavg\.?\s+vol(?:ume)?\b|\bdividend\s+yield\b|\bafter[- ]hours\b|\bpre[- ]market\b",
        re.I,
    ),
    "chart_ta": re.compile(
        r"\btradingview\b|\bvol\s+sma\b|\bmacd\b|\brsi\s*\(|\bema\s*\(|\bbollinger\b|\bvwap\b|\bheikin\b",
        re.I,
    ),
    "social_or_news": re.compile(
        r"\bretweets?\b|\breposts?\b|\bbookmarks\b|\br/wallstreetbets\b|\bupvote|\bcomments?\b.*\bshare\b"
        r"|\bcnbc\b|\bbloomberg\b|\breuters\b|\bwsj\b|\bbreaking\b|\bseeking\s+alpha\b",
        re.I | re.S,
    ),
    "has_dollar_amount": re.compile(r"\$\s*\d[\d,]*(?:\.\d{2})?"),
    "has_pct": re.compile(r"[+-]?\d+(?:\.\d+)?%"),
}


def find_any_ocr_tickers(text: str, symbols: set[str]) -> list[str]:
    """Scan lines of OCR text for recognized ticker symbols."""
    found: list[str] = []
    for line in (text or "").splitlines():
        sym = _line_symbol(line.strip(), symbols)
        if sym and sym not in found:
            found.append(sym)
    return found


def classify_undecided_row(text: str) -> str:
    """Assign mutually exclusive forensic category to an undecided OCR screenshot."""
    alnum = re.sub(r"[^A-Za-z0-9]", "", text or "")
    if len(alnum) < 20:
        return "1_tiny_or_garbled_ocr"

    has_opt_ui = bool(TAX_PATTERNS["opt_ui_terms"].search(text))
    has_missed_opt = bool(
        TAX_PATTERNS["call_ocr_typo"].search(text)
        or TAX_PATTERNS["put_ocr_typo"].search(text)
        or TAX_PATTERNS["lowercase_call_word"].search(text)
        or TAX_PATTERNS["lowercase_put_word"].search(text)
        or TAX_PATTERNS["date_strike_C"].search(text)
        or TAX_PATTERNS["date_strike_P"].search(text)
        or TAX_PATTERNS["occ_relaxed"].search(text)
    )
    has_shares_ui = bool(
        TAX_PATTERNS["standalone_shares_line"].search(text)
        or (TAX_PATTERNS["rh_your_position"].search(text) and TAX_PATTERNS["any_shares_word"].search(text))
        or (TAX_PATTERNS["any_shares_word"].search(text) and TAX_PATTERNS["avg_cost"].search(text))
        or (TAX_PATTERNS["quantity_label"].search(text) and TAX_PATTERNS["avg_cost"].search(text))
        or (TAX_PATTERNS["rh_your_position"].search(text) and TAX_PATTERNS["portfolio_diversity"].search(text))
    )
    has_pos_generic = bool(
        TAX_PATTERNS["rh_your_position"].search(text)
        or (TAX_PATTERNS["avg_cost"].search(text) and TAX_PATTERNS["market_value_or_equity"].search(text))
        or (TAX_PATTERNS["total_or_todays_return"].search(text) and TAX_PATTERNS["market_value_or_equity"].search(text))
    )
    has_port_summary = bool(TAX_PATTERNS["portfolio_summary"].search(text) or TAX_PATTERNS["time_range_tabs"].search(text))
    has_broker = any(rx.search(text) for rx in BROKER_PATTERNS.values())
    has_money = bool(TAX_PATTERNS["has_dollar_amount"].search(text) or TAX_PATTERNS["has_pct"].search(text))

    if has_opt_ui or has_missed_opt:
        return "2_unparsed_option_screen"
    if has_shares_ui:
        return "3_unparsed_equity_position_screen"
    if has_pos_generic:
        return "4_generic_position_pnl_screen"
    if has_port_summary and has_money:
        return "5_portfolio_summary_pnl_chart"
    if TAX_PATTERNS["quote_stats"].search(text) or TAX_PATTERNS["chart_ta"].search(text):
        return "6_quote_or_chart_screen"
    if has_broker or (TAX_PATTERNS["has_dollar_amount"].search(text) and TAX_PATTERNS["has_pct"].search(text)):
        return "7_other_broker_or_financial_screen"
    if TAX_PATTERNS["social_or_news"].search(text):
        return "8_social_or_news_screenshot"
    return "9_meme_or_non_brokerage_other"


# =============================================================================
# 2. OCR Masking, Structural Features & Domain-Aware Parser V2
# =============================================================================
STRIP_REGEXES = [
    OCC_RE,
    SYMBOL_STRIKE_SUFFIX_RE,
    SYMBOL_STRIKE_TYPE_RE,
    TYPE_WORD_RE,
    LOWER_TYPE_RE,
    CONTRACT_SIZE_RE,
    SHARE_COUNT_RE,
    re.compile(r"(?<![A-Za-z])(?:calls?|puts?|shares?)(?![A-Za-z])", re.I),
    re.compile(r"\$?\d+(?:\.\d+)?\s*[CP]\b"),
]
COMPANY_RE = re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(map(re.escape, COMPANY_NAMES)) + r")(?![A-Za-z0-9])", re.I)

STRUCT_RES = {
    "has_rh": re.compile(r"\brobinhood\b|\bbuying\s+power\b|\byour\s+position\b|\bportfolio\s+diversity\b|\btoday.{0,3}s?\s+return\b", re.I),
    "has_webull": re.compile(r"\bwebull\b|\bopen\s+p&l\b|\bmkt\s*val\b|\bnet\s+account\s+value\b", re.I),
    "has_schwab": re.compile(r"\bschwab\b|\bameritrade\b|\bthinkorswim\b|\bp/l\s+open\b|\bnet\s+liq\b", re.I),
    "has_fidelity": re.compile(r"\bfidelity\b|\bcost\s+basis\b|\btotal\s+gain/loss\b", re.I),
    "has_ibkr": re.compile(r"\bibkr\b|\binteractive\s+brokers\b|\bunrealized\s+p&?l\b|\bexcess\s+liquidity\b", re.I),
    "has_opt_ui": re.compile(r"\bcontracts?\b|\bexp(?:iration)?\s*date\b|\bbreakeven\b|\bchance\s+of\s+profit\b|\bo[np]tions?\b|\bstrike\b|\btheta\b|\bdelta\b", re.I),
    "has_eq_ui": re.compile(r"(?m)^\s*shares\s*$|\bportfolio\s+diversity\b|\baverage\s+cost\b|\bavg\s+cost\b|\bcost\s+basis\b", re.I),
    "has_port_sum": re.compile(r"\binvesting\b|\bbuying\s+power\b|\ball\s+time\b", re.I),
    "has_short_word": re.compile(r"\bshort(?:ed|ing|s|\s+sale|\s+pos)?\b", re.I),
    "has_strike_C": re.compile(r"(?:\$\d+(?:\.\d+)?\s*C\b|\b\d{2,4}(?:\.\d+)?\s*C\b(?:\s|$))", re.I),
    "has_strike_P": re.compile(r"(?:\$\d+(?:\.\d+)?\s*P\b|\b\d{2,4}(?:\.\d+)?\s*P\b(?:\s|$))", re.I),
    "has_date_C": re.compile(r"(?:\d{1,2}/\d{1,2}(?:/\d{2,4})?|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\s+\d{1,2})\s+\$?\d+(?:\.\d+)?\s*C\b", re.I),
    "has_date_P": re.compile(r"(?:\d{1,2}/\d{1,2}(?:/\d{2,4})?|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\s+\d{1,2})\s+\$?\d+(?:\.\d+)?\s*P\b", re.I),
    "has_call_typo": re.compile(r"(?<![A-Za-z])(?:ca[1il|]{2}s?|c[a@]ll?s?|ca1s|cail[s]?)(?![A-Za-z])", re.I),
    "has_put_typo": re.compile(r"(?<![A-Za-z])(?:pu[1l7]s?|p[uv]t[5s]?|pvts?)(?![A-Za-z])", re.I),
    "has_neg_qty": re.compile(r"(?m)^\s*-\d[\d,]*(?:\.\d+)?\s*$"),
    "has_plus_dollar": re.compile(r"\+\s*\$\s*\d"),
    "has_minus_dollar": re.compile(r"-\s*\$\s*\d"),
    "has_mkt_tok": re.compile(r"\b(?:SPY|QQQ|SPX|SPXW|IWM|DIA|VIX|UVXY|SQQQ|TQQQ|SPXS|SPXU|VXX)\b"),
    "has_inv_tok": re.compile(r"\b(?:" + "|".join(sorted(INVERSE_PRODUCTS)) + r")\b"),
}

OPT_UI_EXCLUDE_RE = re.compile(
    r"\bcontracts?\b|\bexp(?:iration)?\s*date\b|\bbreakeven\b|\bchance\s+of\s+profit\b"
    r"|\bo[np]tions?\b|\bstrike\b|\bimplied\s+vol(?:atility)?\b|\btheta\b|\bdelta\b|\bgamma\b|\bvega\b"
    r"|\bopen\s+interest\b|\bbuy\s+to\s+open\b|\bsell\s+to\s+close\b|\bsell\s+to\s+open\b|\bbuy\s+to\s+close\b"
    r"|\bcall\b|\bput\b|\bcalls\b|\bputs\b",
    re.I,
)
SHORT_EXCLUDE_RE = re.compile(
    r"\bshort(?:ed|ing|s|\s+sale|\s+pos(?:ition)?|\s+mkt|\s+market)?\b|\bsell\s+short\b|\bborrowed\b",
    re.I,
)
R1_DATE_STRIKE_CP = re.compile(
    r"(?:\b\d{1,2}/\d{1,2}(?:/\d{2,4})?|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:,?\s+'?\d{2,4})?|\b\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+'?\d{2,4})"
    r"\s+\$?\d+(?:\.\d+)?\s*([CP])\b(?![.\w])",
    re.I,
)
R1_DOLLAR_STRIKE_CP = re.compile(r"(?<![:\d])\$\d+(?:\.\d+)?\s*([CP])\b(?![.\w])")
R1_OCC_RELAXED = re.compile(r"\b([A-Z]{1,5})\s+(\d{6})\s*([CP])\s*(\d{5,8})\b")
R1_OPT_LINE_STRIKE_CP = re.compile(r"(?<![:\d$])\b\d{2,4}(?:\.\d{1,2})?\s*([CP])\b(?:\s|$)")
R2_CALL_TYPO = re.compile(r"(?<![A-Za-z])(?:Ca[1il|]{2}s?|C[a@]ll?s?|Ca1s|Cail[s]?|CA[1I][1I]S?)(?![A-Za-z])")
R2_PUT_TYPO = re.compile(r"(?<![A-Za-z])(?:Pu[1l7]s?|Pvt[s]?|PU[1L7]S?)(?![A-Za-z])")
R2_LOWER_OPT_CTX = re.compile(
    r"(?:\b(?:buy|bought|sell|sold|long|open|close|exp|strike|\$\d+(?:\.\d+)?)\s+(call|put)s?\b|\b(call|put)\s+options?\b)",
    re.I,
)
R3_STANDALONE_SHARES = re.compile(r"(?m)^\s*shares\s*$", re.I)
R3_SHARES_WORD = re.compile(r"\bshares?\b", re.I)
R3_AVG_COST = re.compile(r"\b(?:avg\.?|average)\s+(?:cost|price)\b|\bcost\s+basis\b|\bprice\s+paid\b", re.I)
R3_PORT_DIV = re.compile(r"\bportfolio\s+diversity\b", re.I)
R3_YOUR_POS = re.compile(r"\byour\s+position\b", re.I)
R3_NEG_SHARES_AFTER = re.compile(r"(?:shares|qty|quantity|pos(?:ition)?)\s*[\n:]\s*-\s*\d", re.I)
R4_EXPLICIT_SHORT = re.compile(
    r"\b(?:short\s+sale|sell\s+short|short\s+position|shares\s+short|short\s+market\s+value|short\s+qty|short\s+equity)\b",
    re.I,
)


def strip_ocr_triggers(text: str) -> str:
    """Mask explicit direction/instrument trigger regexes from OCR text."""
    s = text or ""
    for rx in STRIP_REGEXES:
        s = rx.sub(" ", s)
    return s


def strip_tickers(text: str, symbols: set[str]) -> str:
    """Mask company names and stock ticker tokens from OCR text."""
    s = COMPANY_RE.sub(" ", text or "")

    def _repl(m: re.Match) -> str:
        tok = m.group(1)
        if tok in symbols and tok not in STOPWORDS and tok not in SCREEN_WORDS:
            return " "
        return m.group(0)

    return SYMBOL_TOKEN_RE.sub(_repl, s)


def extract_struct_features(texts: list[str], include_triggers: bool = True, include_tickers: bool = True) -> np.ndarray:
    """Extract dense brokerage/layout structural OCR indicators (zero flair/title/body)."""
    keys = list(STRUCT_RES.keys())
    if not include_triggers:
        keys = [
            k for k in keys
            if k not in ("has_strike_C", "has_strike_P", "has_date_C", "has_date_P", "has_call_typo", "has_put_typo", "has_eq_ui")
        ]
    if not include_tickers:
        keys = [k for k in keys if k not in ("has_mkt_tok", "has_inv_tok")]
    X = np.zeros((len(texts), len(keys) + 5), dtype=np.float32)
    for i, t in enumerate(texts):
        for j, k in enumerate(keys):
            X[i, j] = 1.0 if STRUCT_RES[k].search(t) else 0.0
        X[i, len(keys)] = np.log1p(len(t))
        X[i, len(keys) + 1] = np.log1p(t.count("\n"))
        X[i, len(keys) + 2] = np.log1p(t.count("$"))
        X[i, len(keys) + 3] = np.log1p(t.count("%"))
        X[i, len(keys) + 4] = sum(c.isdigit() for c in t) / max(len(t), 1)
    return X


def parse_positions_v2(
    text: str,
    symbols: set[str],
    post_tickers: list[str],
    enable_r1: bool = True,
    enable_r2: bool = True,
    enable_r3: bool = True,
    enable_r4: bool = False,
) -> tuple[list[Position], str]:
    """Domain-aware upgraded OCR parser with modular rule switches (R1..R4)."""
    base = parse_positions(text, symbols)
    if base:
        return base, "v1_orig"
    if not text or not text.strip():
        return [], "none"

    found: list[Position] = []
    tags: set[str] = set()
    has_opt_ctx = bool(
        re.search(
            r"\b(?:contracts?|exp(?:iration)?\s*date|breakeven|chance\s+of\s+profit|o[np]tions?|strike|theta|delta|gamma|vega)\b",
            text,
            re.I,
        )
    )
    current: str | None = None
    ocr_syms: list[str] = []

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        sym = _line_symbol(line, symbols)
        if sym:
            current = sym
            if sym not in ocr_syms:
                ocr_syms.append(sym)

        if enable_r1:
            m_occ = R1_OCC_RELAXED.search(line)
            if m_occ and m_occ.group(1) in symbols:
                found.append(Position(_canonical(m_occ.group(1)), _kind(m_occ.group(3))))
                tags.add("R1_occ_relaxed")
                continue
            m_ds = R1_DATE_STRIKE_CP.search(line)
            if m_ds:
                found.append(Position(_canonical(current), _kind(m_ds.group(1))))
                tags.add("R1_date_strike_cp")
                continue
            m_dol = R1_DOLLAR_STRIKE_CP.search(line)
            if m_dol:
                found.append(Position(_canonical(current), _kind(m_dol.group(1))))
                tags.add("R1_dollar_strike_cp")
                continue
            if has_opt_ctx:
                m_opt_cp = R1_OPT_LINE_STRIKE_CP.search(line)
                if m_opt_cp:
                    found.append(Position(_canonical(current), _kind(m_opt_cp.group(1))))
                    tags.add("R1_optctx_strike_cp")
                    continue

        if enable_r2:
            if R2_CALL_TYPO.search(line):
                found.append(Position(_canonical(current), CALL))
                tags.add("R2_call_typo")
                continue
            if R2_PUT_TYPO.search(line):
                found.append(Position(_canonical(current), PUT))
                tags.add("R2_put_typo")
                continue
            m_low = R2_LOWER_OPT_CTX.search(line)
            if m_low:
                w = m_low.group(1) or m_low.group(2)
                found.append(Position(_canonical(current), _kind(w)))
                tags.add("R2_lower_opt_ctx")
                continue

    if found:
        return list(dict.fromkeys(found)), "+".join(sorted(tags))

    no_opt_ui = not bool(OPT_UI_EXCLUDE_RE.search(text))
    no_short_ui = not bool(SHORT_EXCLUDE_RE.search(text)) and not bool(R3_NEG_SHARES_AFTER.search(text))
    cand_tickers = [_canonical(t) for t in ocr_syms] if ocr_syms else [_canonical(t) for t in post_tickers]
    cand_tickers = [t for t in cand_tickers if t]

    if enable_r3 and no_opt_ui and no_short_ui:
        is_rh_equity = bool(
            R3_STANDALONE_SHARES.search(text)
            or (R3_SHARES_WORD.search(text) and R3_AVG_COST.search(text))
            or (R3_PORT_DIV.search(text) and (R3_YOUR_POS.search(text) or R3_AVG_COST.search(text) or R3_SHARES_WORD.search(text)))
        )
        if is_rh_equity:
            if cand_tickers:
                inv = [t in INVERSE_PRODUCTS for t in cand_tickers]
                if any(inv) and not all(inv):
                    return [
                        Position(cand_tickers[0], SHARES),
                        Position(next(t for t in cand_tickers if t in INVERSE_PRODUCTS), SHARES),
                    ], "R3_equity_mixed"
                return [Position(cand_tickers[0], SHARES)], "R3_equity_shares"
            return [Position(None, SHARES)], "R3_equity_shares"

    if enable_r4 and no_opt_ui and R4_EXPLICIT_SHORT.search(text):
        t0 = cand_tickers[0] if cand_tickers else None
        return [Position(t0, PUT)], "R4_explicit_short"

    return [], "none"


def is_clean_text_direction(text_direction: str, title: str, selftext: str, tickers: list[str]) -> bool:
    """True when text_direction is decided and NOT triggered solely by ambiguous SHORT_RE."""
    if text_direction not in (BULL, BEAR):
        return False
    if text_direction == BULL:
        return True
    txt = f"{title or ''}\n{selftext or ''}"
    if PUT_RE.search(txt):
        return True
    if any(m.group(0).split()[0].isupper() and m.group(1).lower() == "put" for m in SYMBOL_THEN_OPTION.finditer(txt)):
        return True
    return bool(tickers) and all(t in INVERSE_PRODUCTS for t in tickers)


# =============================================================================
# 3. Strictly Causal Denoisers (Empirical-Bayes Beta-Binomial & Kalman Filter)
# =============================================================================
def fit_betabinom_mle(k: np.ndarray, n: np.ndarray) -> tuple[float, float]:
    """Marginal MLE of Beta(alpha, beta) prior for k_t | p_t ~ Bin(n_t, p_t)."""
    mask = n > 0
    k_use, n_use = k[mask].astype(float), n[mask].astype(float)
    if len(k_use) < 20 or n_use.sum() == 0:
        return 0.5, 1.5
    mu_init = float(np.clip(k_use.sum() / n_use.sum(), 0.02, 0.98))

    def neg_ll(params: np.ndarray) -> float:
        logit_mu, log_M = params
        mu = 1.0 / (1.0 + np.exp(-np.clip(logit_mu, -6.0, 6.0)))
        M = np.exp(np.clip(log_M, -1.0, 5.5))
        a, b = M * mu, M * (1.0 - mu)
        return -float(np.sum(betaln(k_use + a, n_use - k_use + b) - betaln(a, b)))

    x0 = np.array([np.log(mu_init / (1.0 - mu_init)), np.log(5.0)])
    res = minimize(neg_ll, x0, method="Nelder-Mead", options={"maxiter": 400})
    logit_mu, log_M = res.x
    mu = float(1.0 / (1.0 + np.exp(-np.clip(logit_mu, -6.0, 6.0))))
    M = float(np.exp(np.clip(log_M, -1.0, 5.5)))
    return M * mu, M * (1.0 - mu)


def causal_eb_betabinom(
    k: np.ndarray, n: np.ndarray, min_history: int = 60, refit_every: int = 20
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal expanding-window Empirical-Bayes Beta-Binomial smoother."""
    T = len(k)
    post_mean = np.full(T, np.nan, dtype=float)
    post_var = np.full(T, np.nan, dtype=float)
    prior_M = np.full(T, np.nan, dtype=float)
    alpha, beta = 1.0, 1.0
    for t in range(T):
        if t < min_history:
            tot_n = float(n[:t].sum()) if t > 0 else 0.0
            mu0 = float(np.clip(k[:t].sum() / tot_n, 0.05, 0.95)) if tot_n > 0 else 0.35
            alpha, beta = 2.0 * mu0, 2.0 * (1.0 - mu0)
        elif (t - min_history) % refit_every == 0:
            alpha, beta = fit_betabinom_mle(k[:t], n[:t])
        M = alpha + beta
        pm = (k[t] + alpha) / (n[t] + M)
        pv = pm * (1.0 - pm) / (n[t] + M + 1.0)
        post_mean[t] = pm
        post_var[t] = pv
        prior_M[t] = M
    return post_mean, post_var, prior_M


def _kalman_filter_pass(k: np.ndarray, n: np.ndarray, mu: float, phi: float, Q: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Forward pass of heteroskedastic AR(1) state-space Kalman filter (R_t = v0 / n_t)."""
    T = len(k)
    k_list = k.tolist()
    n_list = n.tolist()
    x_filt = [0.0] * T
    P_filt = [0.0] * T
    v0 = mu * (1.0 - mu)
    if v0 < 0.05:
        v0 = 0.05
    phi2 = phi * phi
    denom = 1.0 - phi2
    P = Q / (denom if denom > 1e-4 else 1e-4)
    x = mu
    ll = 0.0
    _log = math.log
    two_pi = 6.283185307179586
    for t in range(T):
        x_pred = mu + phi * (x - mu)
        P_pred = phi2 * P + Q
        nt = n_list[t]
        if nt > 0.0:
            y = k_list[t] / nt
            R = v0 / nt
            S = P_pred + R
            innov = y - x_pred
            ll += -0.5 * (_log(two_pi * S) + (innov * innov) / S)
            K = P_pred / S
            x = x_pred + K * innov
            P = (1.0 - K) * P_pred
        else:
            x = x_pred
            P = P_pred
        x_filt[t] = x
        P_filt[t] = P
    return np.asarray(x_filt, dtype=float), np.asarray(P_filt, dtype=float), ll


def fit_kalman_mle(k: np.ndarray, n: np.ndarray) -> tuple[float, float, float]:
    """Estimate (mu, phi, Q) via marginal innovation MLE on strictly past history."""
    tot_n = float(n.sum())
    if tot_n < 30:
        return 0.35, 0.5, 0.005
    mu_hat = float(np.clip(k.sum() / tot_n, 0.02, 0.98))

    def neg_ll(params: np.ndarray) -> float:
        raw_phi, log_Q = params
        phi = 0.96 / (1.0 + np.exp(-np.clip(raw_phi, -5.0, 5.0)))
        Q = np.exp(np.clip(log_Q, -9.0, -1.5))
        _, _, ll = _kalman_filter_pass(k, n, mu_hat, phi, Q)
        return -ll

    res = minimize(neg_ll, np.array([0.5, np.log(0.005)]), method="Nelder-Mead", options={"maxiter": 250})
    raw_phi, log_Q = res.x
    phi = float(0.96 / (1.0 + np.exp(-np.clip(raw_phi, -5.0, 5.0))))
    Q = float(np.exp(np.clip(log_Q, -9.0, -1.5)))
    return mu_hat, phi, Q


def causal_heteroskedastic_kalman(
    k: np.ndarray, n: np.ndarray, min_history: int = 60, refit_every: int = 60
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Strictly causal expanding-window heteroskedastic Kalman filter (zero look-ahead)."""
    T = len(k)
    x_out = np.zeros(T, dtype=float)
    P_out = np.zeros(T, dtype=float)
    mu, phi, Q = 0.35, 0.5, 0.005
    v0 = 0.20
    x, P = mu, 0.02
    last_params: dict[str, float] = {}
    for t in range(T):
        if t >= min_history and (t - min_history) % refit_every == 0:
            mu, phi, Q = fit_kalman_mle(k[:t], n[:t])
            v0 = max(mu * (1.0 - mu), 0.05)
            xf_past, Pf_past, _ = _kalman_filter_pass(k[:t], n[:t], mu, phi, Q)
            x, P = xf_past[-1], Pf_past[-1]
            last_params = {"mu": mu, "phi": phi, "Q": Q}
        elif 0 < t < min_history:
            tot_n = float(n[:t].sum())
            if tot_n > 0:
                mu = float(np.clip(k[:t].sum() / tot_n, 0.05, 0.95))
                v0 = max(mu * (1.0 - mu), 0.05)

        x_pred = mu + phi * (x - mu)
        P_pred = phi * phi * P + Q
        if n[t] > 0:
            y = k[t] / n[t]
            R = v0 / n[t]
            K = P_pred / (P_pred + R)
            x = x_pred + K * (y - x_pred)
            P = (1.0 - K) * P_pred
        else:
            x = x_pred
            P = P_pred
        x_out[t] = x
        P_out[t] = P
    return x_out, P_out, last_params


def safe_rolling_z(
    series: pd.Series, window: int = 60, min_std: float = 1e-4, clip: float | None = None
) -> pd.Series:
    """Strictly causal rolling z-score with floor on trailing std and optional +/-clip."""
    past = series.shift(1).rolling(window)
    std = past.std()
    std = std.where(std > min_std, np.nan)
    z = (series - past.mean()) / std
    if clip is not None:
        z = z.clip(-float(clip), float(clip))
    return z


def aggregate_daily_counts(sub: pd.DataFrame, dir_col: str, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Aggregate directional Gain/Loss counts onto NYSE trading sessions."""
    outcome = sub["flair"].str.lower()
    keys = sub[dir_col] + "_" + outcome
    wanted = ["bull_gain", "bull_loss", "bear_gain", "bear_loss", "unknown_gain", "unknown_loss"]
    ct = pd.crosstab(sub["trade_date"], keys).reindex(index=sessions, columns=wanted, fill_value=0)
    ct.index.name = "trade_date"
    ct["posts"] = ct[wanted].sum(axis=1)
    ct["known"] = ct[["bull_gain", "bull_loss", "bear_gain", "bear_loss"]].sum(axis=1)
    ct["fear_cnt"] = ct["bull_loss"] + ct["bear_gain"]
    ct["gains"] = ct["bull_gain"] + ct["bear_gain"] + ct["unknown_gain"]
    return ct


def build_denoised_table(ct: pd.DataFrame, include_kalman: bool = True, clip_z: float | None = None) -> tuple[pd.DataFrame, dict]:
    """Build Laplace, Causal EB-BB, EWMA5(Laplace), EWMA5(EB), and Causal Kalman columns."""
    out = ct.copy()
    n = ct["known"].to_numpy(dtype=float)
    kg = ct["bull_gain"].to_numpy(dtype=float)
    kf = ct["fear_cnt"].to_numpy(dtype=float)

    out["greed_lap"] = (kg + 0.5) / (n + 2.0)
    out["fear_lap"] = (kf + 1.0) / (n + 2.0)
    out["gmf_lap"] = out["greed_lap"] - out["fear_lap"]
    out["coverage"] = (n + 0.5) / (ct["posts"].to_numpy(dtype=float) + 1.0)
    out["gain_share"] = (ct["gains"].to_numpy(dtype=float) + 0.5) / (ct["posts"].to_numpy(dtype=float) + 1.0)
    out["log_posts"] = np.log1p(ct["posts"].to_numpy(dtype=float))

    g_eb, g_eb_var, g_M = causal_eb_betabinom(kg, n)
    f_eb, f_eb_var, f_M = causal_eb_betabinom(kf, n)
    out["greed_eb"] = g_eb
    out["fear_eb"] = f_eb
    out["gmf_eb"] = g_eb - f_eb
    out["greed_eb_post_var"] = g_eb_var
    out["fear_eb_post_var"] = f_eb_var

    # Naive EWMA(5) on Laplace AND EWMA(5) on EB (Fix #4 apples-to-apples ablation)
    out["greed_ewma5_lap"] = out["greed_lap"].ewm(span=5, adjust=False).mean()
    out["fear_ewma5_lap"] = out["fear_lap"].ewm(span=5, adjust=False).mean()
    out["gmf_ewma5_lap"] = out["greed_ewma5_lap"] - out["fear_ewma5_lap"]

    out["greed_ewma5_eb"] = pd.Series(g_eb, index=out.index).ewm(span=5, adjust=False).mean()
    out["fear_ewma5_eb"] = pd.Series(f_eb, index=out.index).ewm(span=5, adjust=False).mean()
    out["gmf_ewma5_eb"] = out["greed_ewma5_eb"] - out["fear_ewma5_eb"]

    meta: dict[str, object] = {"eb_greed_final_M": float(g_M[-1]), "eb_fear_final_M": float(f_M[-1])}
    z_targets = [
        "greed_lap", "fear_lap", "gmf_lap",
        "greed_eb", "fear_eb", "gmf_eb",
        "greed_ewma5_lap", "fear_ewma5_lap", "gmf_ewma5_lap",
        "greed_ewma5_eb", "fear_ewma5_eb", "gmf_ewma5_eb",
        "coverage", "gain_share", "log_posts",
    ]
    if include_kalman:
        g_kf, g_kf_var, g_kpar = causal_heteroskedastic_kalman(kg, n)
        f_kf, f_kf_var, f_kpar = causal_heteroskedastic_kalman(kf, n)
        out["greed_kalman"] = g_kf
        out["fear_kalman"] = f_kf
        out["gmf_kalman"] = g_kf - f_kf
        out["greed_kalman_var"] = g_kf_var
        out["fear_kalman_var"] = f_kf_var
        meta["kalman_greed"] = g_kpar
        meta["kalman_fear"] = f_kpar
        z_targets += ["greed_kalman", "fear_kalman", "gmf_kalman"]

    for c in z_targets:
        out[f"{c}_z"] = safe_rolling_z(out[c], Z_WINDOW, min_std=1e-4, clip=clip_z)
    return out, meta


# =============================================================================
# 4. Dollar-Stake Extractor & Pure Text-Ticker Two-Way FE OLS
# =============================================================================
SIGNED_DOLLAR_RE = re.compile(
    r"([+-])\s*\$\s*(\d{1,3}(?:,\d{3})+|\d{1,7})(?:\.(\d{1,2}))?([kKmM])?(?!\s*(?:call|put|c\b|p\b))",
    re.I,
)
ANY_DOLLAR_RE = re.compile(
    r"(?<![A-Za-z0-9])\$\s*(\d{1,3}(?:,\d{3})+|\d{1,7})(?:\.(\d{1,2}))?([kKmM])?(?!\s*(?:calls?|puts?|c\b|p\b))",
    re.I,
)
STAKE_LABEL_RE = re.compile(
    r"\b(?:market\s+value|your\s+equity|equity|total\s+return|today.{0,3}s?\s+return|"
    r"buying\s+power|investing|net\s+liq(?:uidation)?|net\s+account\s+value|account\s+value|"
    r"current\s+value|cost\s+basis|total\s+cost|unrealized\s+p&?l|open\s+p&?l|p/l\s+open|"
    r"p/l\s+day|total\s+gain/?loss|today.{0,3}s?\s+gain/?loss|mkt\s*val|portfolio\s+value|"
    r"day.{0,2}s?\s+gain|total\s+gain)\b",
    re.I,
)
PRICE_LINE_EXCLUDE_RE = re.compile(
    r"\b(?:avg\.?\s*cost|average\s+cost|avg\.?\s*price|share\s+price|current\s+price|last\s+price|"
    r"mark\b|bid\b|ask\b|breakeven|strike|limit\s+price|52[- ]?w(?:ee)?k|price\s+paid|"
    r"calls?\b|puts?\b|open\s+price|day.{0,2}s\s+range|prev\s+close)\b|\$\d+(?:\.\d+)?\s*[CP]\b",
    re.I,
)
MIN_PLAUSIBLE_USD = 10.0
MAX_PLAUSIBLE_USD = 50_000_000.0


def _parse_usd_num(int_part: str, dec_part: str | None, suffix: str | None) -> float | None:
    try:
        val = float(int_part.replace(",", "") + ("." + dec_part if dec_part else ""))
    except ValueError:
        return None
    if suffix:
        s = suffix.lower()
        if s == "k":
            val *= 1_000.0
        elif s == "m":
            val *= 1_000_000.0
    return val if MIN_PLAUSIBLE_USD <= val <= MAX_PLAUSIBLE_USD else None


def extract_ocr_dollars(text: str) -> tuple[float, float, str]:
    """Return (stake_usd, abs_signed_pnl_usd, extraction_tier) from OCR text."""
    if not text or "$" not in text:
        return np.nan, np.nan, "none"

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    labeled_vals: list[float] = []
    signed_vals: list[float] = []
    fallback_vals: list[float] = []

    for i, ln in enumerate(lines):
        for m in SIGNED_DOLLAR_RE.finditer(ln):
            v = _parse_usd_num(m.group(2), m.group(3), m.group(4))
            if v is not None:
                signed_vals.append(v)

        is_price_line = bool(PRICE_LINE_EXCLUDE_RE.search(ln))
        prev_is_stake = (
            i > 0
            and bool(STAKE_LABEL_RE.search(lines[i - 1]))
            and not bool(PRICE_LINE_EXCLUDE_RE.search(lines[i - 1]))
        )
        curr_is_stake = bool(STAKE_LABEL_RE.search(ln)) and not is_price_line

        if curr_is_stake or prev_is_stake:
            for m in ANY_DOLLAR_RE.finditer(ln):
                v = _parse_usd_num(m.group(1), m.group(2), m.group(3))
                if v is not None:
                    labeled_vals.append(v)
        elif not is_price_line:
            for m in ANY_DOLLAR_RE.finditer(ln):
                v = _parse_usd_num(m.group(1), m.group(2), m.group(3))
                if v is not None:
                    fallback_vals.append(v)

    pnl_max = max(signed_vals) if signed_vals else np.nan
    if labeled_vals:
        stake = max(labeled_vals + ([pnl_max] if np.isfinite(pnl_max) else []))
        return float(stake), float(pnl_max) if np.isfinite(pnl_max) else np.nan, "labeled_stake"
    if signed_vals:
        return float(pnl_max), float(pnl_max), "signed_pnl"
    if fallback_vals:
        return float(max(fallback_vals)), np.nan, "fallback_clean"
    return np.nan, np.nan, "none"


def build_dollar_daily(sub: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Build equal-weighted, log-dollar-weighted, and whale (>=$10k) daily indices."""
    is_bull = (sub["direction"] == "bull").to_numpy()
    is_bear = (sub["direction"] == "bear").to_numpy()
    is_dec = is_bull | is_bear
    is_gain = (sub["flair"] == "Gain").to_numpy()
    is_loss = (sub["flair"] == "Loss").to_numpy()

    bg = (is_bull & is_gain).astype(float)
    bl = (is_bull & is_loss).astype(float)
    rg = (is_bear & is_gain).astype(float)
    rl = (is_bear & is_loss).astype(float)

    stake = sub["ocr_stake"].to_numpy(dtype=float)
    has_stake = np.isfinite(stake)
    med_stake = float(np.nanmedian(stake)) if has_stake.any() else 5000.0
    stake_filled = np.where(has_stake, stake, med_stake)
    w_log = np.log1p(stake_filled)
    is_whale10k = has_stake & (stake >= 10_000.0)

    tmp = pd.DataFrame(
        {
            "trade_date": sub["trade_date"].to_numpy(),
            "posts": 1.0,
            "known": is_dec.astype(float),
            "bg": bg,
            "bl": bl,
            "rg": rg,
            "rl": rl,
            "bg_log": bg * w_log,
            "fear_log": (bl + rg) * w_log,
            "kn_log": is_dec * w_log,
            "bg_w10k": bg * is_whale10k,
            "fear_w10k": (bl + rg) * is_whale10k,
            "kn_w10k": is_dec * is_whale10k,
            "total_dollars": np.where(has_stake, np.clip(stake, 0.0, 10_000_000.0), 0.0),
            "n_with_stake": has_stake.astype(float),
            "n_whale10k": is_whale10k.astype(float),
        }
    )
    agg = tmp.groupby("trade_date").sum().reindex(sessions, fill_value=0.0)
    mean_wlog = float(np.mean(w_log)) if len(w_log) else 8.0

    out = pd.DataFrame(index=sessions)
    out.index.name = "trade_date"
    out["posts"] = agg["posts"]
    out["known"] = agg["known"]
    out["greed_eq"] = (agg["bg"] + 0.5) / (agg["known"] + 2.0)
    out["fear_eq"] = (agg["bl"] + agg["rg"] + 1.0) / (agg["known"] + 2.0)
    out["greed_dw_log"] = (agg["bg_log"] + 0.5 * mean_wlog) / (agg["kn_log"] + 2.0 * mean_wlog)
    out["fear_dw_log"] = (agg["fear_log"] + 1.0 * mean_wlog) / (agg["kn_log"] + 2.0 * mean_wlog)
    out["greed_whale10k"] = (agg["bg_w10k"] + 0.5) / (agg["kn_w10k"] + 2.0)
    out["fear_whale10k"] = (agg["fear_w10k"] + 1.0) / (agg["kn_w10k"] + 2.0)
    out["log_total_dollars"] = np.log1p(agg["total_dollars"])
    out["whale10k_share"] = (agg["n_whale10k"] + 0.5) / (agg["n_with_stake"] + 1.0)

    for c in [
        "greed_eq",
        "fear_eq",
        "greed_dw_log",
        "fear_dw_log",
        "greed_whale10k",
        "fear_whale10k",
        "log_total_dollars",
        "whale10k_share",
    ]:
        out[f"{c}_z"] = rolling_z(out[c], Z_WINDOW)
    return out


def nw_wald_f_numpy(y: np.ndarray, X: np.ndarray, tested_idx: list[int], hac_lags: int) -> tuple[float, float]:
    """Exact Newey-West (Bartlett kernel) OLS joint Wald F-stat and coefficient sum."""
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    U = X * resid[:, None]
    S = U.T @ U
    for lag in range(1, hac_lags + 1):
        w = 1.0 - lag / (hac_lags + 1.0)
        G = U[lag:].T @ U[:-lag]
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    b_t = beta[tested_idx]
    V_t = V[np.ix_(tested_idx, tested_idx)]
    q = len(tested_idx)
    stat = float((b_t @ np.linalg.pinv(V_t) @ b_t) / q)
    return stat, float(b_t.sum())


def fast_granger_verdicts(
    columns: dict[str, pd.Series],
    returns: pd.Series,
    controls: pd.DataFrame,
    n_shifts: int = 500,
    lag_orders: tuple[int, ...] = LAG_ORDERS,
    seed: int = SEED,
) -> pd.DataFrame:
    """BIC-selected two-way circular-shift Granger verdicts using fast exact numpy Newey-West."""
    rows = []
    y_fwd_all = future_return(returns, 1)
    for name, idx_ser in columns.items():
        clean = idx_ser.dropna()
        common = clean.index[max(lag_orders) :]
        # Select BIC-optimal lag order on observed series (exact match to lead_lag.granger_table)
        fwd_by_L = [(forward_test(idx_ser, returns, lags=L, controls=controls, sample=common), L) for L in lag_orders]
        rev_by_L = [(reverse_test(idx_ser, returns, lags=L, sample=common), L) for L in lag_orders]
        fwd_res, fL = min(fwd_by_L, key=lambda pair: pair[0]["bic"])
        rev_res, rL = min(rev_by_L, key=lambda pair: pair[0]["bic"])

        shifts = distinct_shifts(len(clean), n_shifts, MIN_SHIFT, seed)
        vals = clean.to_numpy(dtype=float)

        # Forward circular shifts (BIC lag fL)
        f_data_base = pd.concat([y_fwd_all.reindex(common).rename("y"), controls.reindex(common)], axis=1).dropna()
        f_idx_dates = f_data_base.index
        y_f = f_data_base["y"].to_numpy(dtype=float)
        C_f = f_data_base[controls.columns].to_numpy(dtype=float)
        ones_f = np.ones((len(f_idx_dates), 1), dtype=float)
        hac_f = max(5, int(1.5 * 1))
        pos_in_clean = clean.index.get_indexer(f_idx_dates)
        # Map lag positions in clean for forward design
        valid_f = pos_in_clean >= (fL - 1)
        pos_f = pos_in_clean[valid_f]
        y_f, C_f, ones_f = y_f[valid_f], C_f[valid_f], ones_f[valid_f]

        def _f_stat(arr: np.ndarray) -> float:
            lags_mat = np.column_stack([arr[pos_f - k] for k in range(fL)])
            X = np.hstack([ones_f, lags_mat, C_f])
            return nw_wald_f_numpy(y_f, X, list(range(1, 1 + fL)), hac_f)[0]

        obs_f = _f_stat(vals)
        null_f = np.array([_f_stat(np.roll(vals, s)) for s in shifts])
        fwd_p = float((1 + np.sum(null_f >= obs_f)) / (1 + len(null_f)))

        # Reverse circular shifts (BIC lag rL)
        ret_lags_df = lags_of(returns, 1, rL, "ret").reindex(common).dropna()
        r_idx_dates = ret_lags_df.index.intersection(clean.index)
        pos_r = clean.index.get_indexer(r_idx_dates)
        valid_r = pos_r >= rL
        pos_r = pos_r[valid_r]
        R_mat = ret_lags_df.loc[r_idx_dates[valid_r]].to_numpy(dtype=float)
        ones_r = np.ones((len(pos_r), 1), dtype=float)
        hac_r = max(5, rL)

        def _r_stat(arr: np.ndarray) -> float:
            y_r = arr[pos_r]
            own_mat = np.column_stack([arr[pos_r - k] for k in range(1, rL + 1)])
            X = np.hstack([ones_r, R_mat, own_mat])
            return nw_wald_f_numpy(y_r, X, list(range(1, 1 + rL)), hac_r)[0]

        obs_r = _r_stat(vals)
        null_r = np.array([_r_stat(np.roll(vals, s)) for s in shifts])
        rev_p = float((1 + np.sum(null_r >= obs_r)) / (1 + len(null_r)))

        rows.append(
            {
                "column": name,
                "forward_lags": int(fL),
                "forward_p": fwd_p,
                "forward_coef_sum": float(fwd_res["coef_sum"]),
                "reverse_lags": int(rL),
                "reverse_p": rev_p,
                "reverse_coef_sum": float(rev_res["coef_sum"]),
                "n": int(fwd_res["n"]),
            }
        )
    tbl = pd.DataFrame(rows)
    tbl["forward_p_holm"] = multipletests(tbl["forward_p"], method="holm")[1]
    tbl["reverse_p_holm"] = multipletests(tbl["reverse_p"], method="holm")[1]
    tbl["verdict"] = [classify(f, r) for f, r in zip(tbl["forward_p_holm"], tbl["reverse_p_holm"])]
    return tbl


def _within_wald_fast(y: np.ndarray, X: np.ndarray, tk_codes: np.ndarray, dt_codes: np.ndarray, tested_idx: list[int]) -> tuple[float, float]:
    """Exact within-stock demeaned OLS + date-clustered Wald F-stat in pure numpy."""
    n, k = X.shape
    n_tk = int(tk_codes.max()) + 1
    cnt = np.bincount(tk_codes, minlength=n_tk).astype(float)
    cnt = np.maximum(cnt, 1.0)
    yw = y - (np.bincount(tk_codes, weights=y, minlength=n_tk) / cnt)[tk_codes]
    Xw = X.copy()
    for j in range(k):
        Xw[:, j] -= (np.bincount(tk_codes, weights=Xw[:, j], minlength=n_tk) / cnt)[tk_codes]
    XtX_inv = np.linalg.pinv(Xw.T @ Xw)
    beta = XtX_inv @ (Xw.T @ yw)
    resid = yw - Xw @ beta
    scores = Xw * resid[:, None]
    G = int(dt_codes.max()) + 1
    S = np.zeros((G, k), dtype=float)
    np.add.at(S, dt_codes, scores)
    adj = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
    V = adj * (XtX_inv @ (S.T @ S) @ XtX_inv)
    b_t = beta[tested_idx]
    V_t = V[np.ix_(tested_idx, tested_idx)]
    stat = float((b_t @ np.linalg.pinv(V_t) @ b_t) / len(tested_idx))
    return stat, float(b_t.sum())


def fast_panel_tests(
    index_by_ticker: dict[str, pd.Series],
    returns_by_ticker: dict[str, pd.Series],
    market: pd.Series,
    horizon: int = 20,
    lags: int = 5,
    n_shifts: int = 200,
    min_shift: int = MIN_SHIFT,
    seed: int = SEED,
) -> dict:
    """Fast pure-numpy equivalent of ``lead_lag.panel_tests`` with date-clustered within-stock Wald."""
    tickers = list(index_by_ticker.keys())
    wide = pd.DataFrame(index_by_ticker).sort_index()
    W_arr = wide.to_numpy(dtype=float)
    wide_idx = wide.index

    # Pre-align per-ticker forward & reverse templates once
    fwd_parts, rev_parts = [], []
    for t_i, tk in enumerate(tickers):
        adj = returns_by_ticker[tk].sub(market).dropna()
        ah = pd.concat([future_return(adj, horizon).rename("y"), price_controls(adj)], axis=1, sort=True).dropna()
        common_f = ah.index.intersection(wide_idx)
        pos_f = wide_idx.get_indexer(common_f)
        fwd_parts.append((t_i, pos_f, common_f, ah.loc[common_f, "y"].to_numpy(float), ah.loc[common_f].drop(columns="y").to_numpy(float)))

        pr = lags_of(adj, 1, lags, "ret").dropna()
        common_r = pr.index.intersection(wide_idx)
        pos_r = wide_idx.get_indexer(common_r)
        valid_r = pos_r >= lags
        rev_parts.append((t_i, pos_r[valid_r], common_r[valid_r], pr.loc[common_r[valid_r]].to_numpy(float)))

    def _eval(mat: np.ndarray) -> tuple[float, float, int, float, float]:
        # Forward
        ys_f, Xs_f, tks_f, dts_f = [], [], [], []
        for t_i, pos_f, dates_f, yf, cf in fwd_parts:
            xv = mat[pos_f, t_i]
            m = np.isfinite(xv)
            if not m.any():
                continue
            ys_f.append(yf[m])
            Xs_f.append(np.column_stack([cf[m], xv[m]]))
            tks_f.append(np.full(m.sum(), t_i, dtype=int))
            dts_f.append(dates_f[m].asi8)
        yf_all = np.concatenate(ys_f)
        Xf_all = np.vstack(Xs_f)
        tkf_all = np.concatenate(tks_f)
        dtf_all = pd.factorize(np.concatenate(dts_f))[0]
        f_stat, f_coef = _within_wald_fast(yf_all, Xf_all, tkf_all, dtf_all, [Xf_all.shape[1] - 1])

        # Reverse
        ys_r, Xs_r, tks_r, dts_r = [], [], [], []
        for t_i, pos_r, dates_r, rmat in rev_parts:
            yr = mat[pos_r, t_i]
            own = np.column_stack([mat[pos_r - k, t_i] for k in range(1, lags + 1)])
            m = np.isfinite(yr) & np.all(np.isfinite(own), axis=1)
            if not m.any():
                continue
            ys_r.append(yr[m])
            Xs_r.append(np.hstack([rmat[m], own[m]]))
            tks_r.append(np.full(m.sum(), t_i, dtype=int))
            dts_r.append(dates_r[m].asi8)
        yr_all = np.concatenate(ys_r)
        Xr_all = np.vstack(Xs_r)
        tkr_all = np.concatenate(tks_r)
        dtr_all = pd.factorize(np.concatenate(dts_r))[0]
        r_stat, r_coef = _within_wald_fast(yr_all, Xr_all, tkr_all, dtr_all, list(range(lags)))
        return f_stat, f_coef, int(len(yf_all)), r_stat, r_coef

    obs_f, f_coef, n_f, obs_r, r_coef = _eval(W_arr)
    shifts = distinct_shifts(len(wide), n_shifts, min_shift, seed)
    nf_ge, nr_ge = 0, 0
    for s in shifts:
        fs, _, _, rs, _ = _eval(np.roll(W_arr, s, axis=0))
        if fs >= obs_f:
            nf_ge += 1
        if rs >= obs_r:
            nr_ge += 1
    return {
        "forward_p": float((1 + nf_ge) / (1 + len(shifts))),
        "forward_coef": float(f_coef),
        "forward_stat": float(obs_f),
        "reverse_p": float((1 + nr_ge) / (1 + len(shifts))),
        "reverse_coef_sum": float(r_coef),
        "reverse_stat": float(obs_r),
        "n": int(n_f),
        "stocks": len(tickers),
    }


def ols_fe_cluster(df: pd.DataFrame, y_col: str, x_cols: list[str], fe_cols: list[str], cluster_col: str) -> dict:
    """Alternating-projection fixed-effects OLS with one-way cluster-robust SEs."""
    needed = list(dict.fromkeys([y_col] + x_cols + fe_cols + [cluster_col]))
    sub = df[needed].dropna().copy()
    W = sub[[y_col] + x_cols].astype(float).copy()
    if len(fe_cols) == 1:
        W = W - W.groupby(sub[fe_cols[0]]).transform("mean")
    else:
        for _ in range(50):
            prev = W.to_numpy().copy()
            for fc in fe_cols:
                W = W - W.groupby(sub[fc]).transform("mean")
            if np.max(np.abs(W.to_numpy() - prev)) < 1e-8:
                break
    y = W[y_col].to_numpy()
    X = W[x_cols].to_numpy()
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    clusters = pd.factorize(sub[cluster_col])[0]
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    scores = X * resid[:, None]
    G = int(clusters.max()) + 1
    S = np.zeros((G, k))
    np.add.at(S, clusters, scores)
    adj = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
    V = adj * (XtX_inv @ (S.T @ S) @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(V), 1e-18))
    t_stat = beta / se
    p_val = 2.0 * stats.norm.sf(np.abs(t_stat))
    return {"n": int(len(sub)), "beta": beta, "se": se, "t": t_stat, "p": p_val}


# =============================================================================
# 5. Pipeline Runners for Each Output CSV
# =============================================================================
def build_tfidf(max_char: int = 120_000):
    words = dict(ngram_range=(1, 2), min_df=3, sublinear_tf=True, token_pattern=r"(?u)\$?\b\w+\b", max_features=80_000)
    chars = dict(analyzer="char_wb", ngram_range=(2, 5), min_df=5, sublinear_tf=True, max_features=max_char)
    return make_union(TfidfVectorizer(**words), TfidfVectorizer(**chars))


def run_ocr_taxonomy(df: pd.DataFrame, symbols: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build ``ocr_taxonomy.csv`` and return (taxonomy_df, undecided_df_with_category)."""
    has_ocr = df[df["n_read"] > 0].copy()
    unk = has_ocr[has_ocr["screenshot_direction"] == UNKNOWN].copy()
    dec = has_ocr[has_ocr["screenshot_direction"].isin([BULL, BEAR])].copy()
    mixed = has_ocr[has_ocr["screenshot_direction"] == MIXED].copy()
    unk_txt = unk[unk["text_direction"].isin([BULL, BEAR])].copy()

    rows: list[dict] = []

    # Section 1: Pre-test OCR funnel
    funnel_items = [
        ("pre_test_total_posts", len(df), 1.0, np.nan),
        ("pre_test_image_posts", int(df["has_image"].sum()), float(df["has_image"].mean()), np.nan),
        ("pre_test_ocr_readable_posts", len(has_ocr), float(len(has_ocr) / len(df)), np.nan),
        ("ocr_ss_decided_total", len(dec), float(len(dec) / len(has_ocr)), int(dec["is_market"].sum())),
        ("ocr_ss_mixed", len(mixed), float(len(mixed) / len(has_ocr)), int(mixed["is_market"].sum())),
        ("ocr_ss_unknown", len(unk), float(len(unk) / len(has_ocr)), int(unk["is_market"].sum())),
        ("pre_test_combined_v1_decided", int(df["direction"].isin([BULL, BEAR]).sum()), float(df["direction"].isin([BULL, BEAR]).mean()), int(df[df["is_market"]]["direction"].isin([BULL, BEAR]).sum())),
    ]
    for name, cnt, share, mkt_n in funnel_items:
        rows.append(
            {
                "section": "funnel",
                "item": name,
                "count": int(cnt),
                "share_primary": float(share),
                "share_secondary": np.nan,
                "market_posts": mkt_n,
                "market_share": np.nan,
                "gain_flair_pct": np.nan,
                "median_alnum": np.nan,
                "txt_decided_n": np.nan,
                "txt_bull_rate": np.nan,
                "agreement_rate": np.nan,
            }
        )

    # Section 2: Mutually exclusive undecided OCR taxonomy (n = 71,182)
    unk["category"] = [classify_undecided_row(t) for t in unk["text"]]
    unk["alnum_len"] = unk["text"].str.replace(r"[^A-Za-z0-9]", "", regex=True).str.len()
    tot_unk_mkt = max(int(unk["is_market"].sum()), 1)
    for cat, g in unk.groupby("category"):
        gt = g[g["text_direction"].isin([BULL, BEAR])]
        mkt_n = int(g["is_market"].sum())
        rows.append(
            {
                "section": "category",
                "item": cat,
                "count": int(len(g)),
                "share_primary": float(len(g) / len(unk)),
                "share_secondary": float(len(g) / len(has_ocr)),
                "market_posts": mkt_n,
                "market_share": float(mkt_n / tot_unk_mkt),
                "gain_flair_pct": float((g["flair"] == "Gain").mean()),
                "median_alnum": float(g["alnum_len"].median()),
                "txt_decided_n": int(len(gt)),
                "txt_bull_rate": float((gt["text_direction"] == BULL).mean()) if len(gt) else np.nan,
                "agreement_rate": np.nan,
            }
        )

    # Section 3: Brokerage breakdown across 99,918 readable OCR screenshots
    for bname, rx in BROKER_PATTERNS.items():
        m_all = has_ocr["text"].str.contains(rx, regex=True)
        m_dec = dec["text"].str.contains(rx, regex=True)
        m_unk = unk["text"].str.contains(rx, regex=True)
        rows.append(
            {
                "section": "brokerage",
                "item": bname,
                "count": int(m_all.sum()),
                "share_primary": float(m_all.mean()),
                "share_secondary": float(m_dec.sum() / max(int(m_all.sum()), 1)),  # parse rate within broker
                "market_posts": int(unk.loc[m_unk, "is_market"].sum()),
                "market_share": float(m_unk.mean()),
                "gain_flair_pct": np.nan,
                "median_alnum": np.nan,
                "txt_decided_n": int(m_dec.sum()),
                "txt_bull_rate": float((dec.loc[m_dec, "screenshot_direction"] == BULL).mean()) if m_dec.sum() else np.nan,
                "agreement_rate": np.nan,
            }
        )

    # Section 4: SHORT_RE false-bear agreement audit on both-decided pre-test posts
    both_bear = df[(df["screenshot_direction"].isin([BULL, BEAR])) & (df["text_direction"] == BEAR)].copy()
    comb_txt = both_bear["title"].fillna("") + "\n" + both_bear["selftext"].fillna("")
    has_put = comb_txt.str.contains(PUT_RE) | comb_txt.map(
        lambda s: any(m.group(0).split()[0].isupper() and m.group(1).lower() == "put" for m in SYMBOL_THEN_OPTION.finditer(s))
    )
    is_inv_only = both_bear["tickers"].map(lambda ts: len(ts) > 0 and all(t in INVERSE_PRODUCTS for t in ts))
    has_shorts_plural = comb_txt.str.contains(r"\bshorts\b", case=False, regex=True)
    has_other_short = comb_txt.str.contains(r"\bshort(?:ed|ing)?\b", case=False, regex=True)

    short_only = (~has_put) & (~is_inv_only)
    shorts_plural_no_put = short_only & has_shorts_plural
    shorts_plural_only = short_only & has_shorts_plural & (~has_other_short)
    other_short_only = short_only & (~shorts_plural_no_put)
    for lbl, mask in [
        ("text_bear_all_both_decided", pd.Series(True, index=both_bear.index)),
        ("PUT_RE_match", has_put),
        ("inverse_etf_only", (~has_put) & is_inv_only),
        ("SHORT_RE_all_only", short_only),
        ("shorts_plural_no_put", shorts_plural_no_put),
        ("shorts_plural_only_strict", shorts_plural_only),
        ("other_SHORT_RE_only", other_short_only),
    ]:
        sub = both_bear[mask]
        agree = float((sub["screenshot_direction"] == BEAR).mean()) if len(sub) else np.nan
        rows.append(
            {
                "section": "short_re_audit",
                "item": lbl,
                "count": int(len(sub)),
                "share_primary": float(len(sub) / max(len(both_bear), 1)),
                "share_secondary": np.nan,
                "market_posts": int(sub["is_market"].sum()),
                "market_share": np.nan,
                "gain_flair_pct": np.nan,
                "median_alnum": np.nan,
                "txt_decided_n": int((sub["screenshot_direction"] == BEAR).sum()),
                "txt_bull_rate": float((sub["screenshot_direction"] == BULL).mean()) if len(sub) else np.nan,
                "agreement_rate": agree,
            }
        )

    # Section 5: Hidden tickers in undecided OCR screenshots
    ocr_tickers = [find_any_ocr_tickers(t, symbols) for t in unk["text"]]
    panel_set = set(PANEL_STOCKS)
    has_ocr_tk = np.array([len(ts) > 0 for ts in ocr_tickers])
    has_ocr_mkt = np.array([any(t in MARKET for t in ts) for ts in ocr_tickers])
    new_mkt = has_ocr_mkt & (~unk["is_market"].to_numpy(dtype=bool))
    has_ocr_panel = np.array([any(t in panel_set for t in ts) for ts in ocr_tickers])
    had_panel = unk["tickers"].map(lambda ts: any(t in panel_set for t in ts)).to_numpy(dtype=bool)
    new_panel = has_ocr_panel & (~had_panel)
    for lbl, cnt in [
        ("unk_has_ocr_ticker", int(has_ocr_tk.sum())),
        ("unk_NEW_market_ticker_from_ocr", int(new_mkt.sum())),
        ("unk_NEW_panel_ticker_from_ocr", int(new_panel.sum())),
    ]:
        rows.append(
            {
                "section": "hidden_tickers",
                "item": lbl,
                "count": cnt,
                "share_primary": float(cnt / len(unk)),
                "share_secondary": np.nan,
                "market_posts": np.nan,
                "market_share": np.nan,
                "gain_flair_pct": np.nan,
                "median_alnum": np.nan,
                "txt_decided_n": np.nan,
                "txt_bull_rate": np.nan,
                "agreement_rate": np.nan,
            }
        )

    return pd.DataFrame(rows), unk


def run_ocr_ml_and_parser_v2(
    df: pd.DataFrame, symbols: set[str], blind_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build ``ocr_ml_and_parser_v2.csv`` and return (results_df, upgraded_posts_df)."""
    blind_ids = set(blind_df["id"])
    unk_mask = (df["n_read"] > 0) & (df["screenshot_direction"] == UNKNOWN)
    holdout_all = df[unk_mask & df["text_direction"].isin([BULL, BEAR]) & (~df["id"].isin(blind_ids))].copy().reset_index(drop=True)
    holdout_all["is_clean_td"] = [
        is_clean_text_direction(td, ti, bo, list(tk))
        for td, ti, bo, tk in zip(holdout_all["text_direction"], holdout_all["title"], holdout_all["selftext"], holdout_all["tickers"])
    ]
    holdout_clean = holdout_all[holdout_all["is_clean_td"]].copy().reset_index(drop=True)
    train_ss = df[(df["n_read"] > 0) & df["screenshot_direction"].isin([BULL, BEAR]) & (~df["id"].isin(blind_ids))].copy().reset_index(drop=True)
    blind_ocr = blind_df[(blind_df["n_read"] > 0) & blind_df["label"].isin([BULL, BEAR])].copy().reset_index(drop=True)

    rows: list[dict] = []

    # Part A1: 5-fold CV on Train_SS where text_direction == unknown (n ~ 21,600)
    sec6e = train_ss[train_ss["text_direction"] == UNKNOWN].copy().reset_index(drop=True)
    y_6e = (sec6e["screenshot_direction"] == BEAR).astype(int).to_numpy()
    mkt_6e = sec6e["is_market"].to_numpy(dtype=bool)
    tb_6e = [post_text(t, b) for t, b in zip(sec6e["title"], sec6e["selftext"])]
    ocr_str_6e = [strip_ocr_triggers(t) for t in sec6e["text"]]
    ocr_str_notk_6e = [strip_tickers(t, symbols) for t in ocr_str_6e]
    combo_6e = [f"{tb}\n{oc}" for tb, oc in zip(tb_6e, ocr_str_6e)]

    rows.append(
        {
            "section": "cv_sec6e",
            "variant": "is_market_flag_only",
            "model": "flag",
            "eval_set": "CV5_Sec6E",
            "n": int(len(y_6e)),
            "roc_auc": float(roc_auc_score(y_6e, mkt_6e.astype(float))),
            "auc_market": 0.500,
            "auc_single_stock": 0.500,
            "pr_auc_bear": float(average_precision_score(y_6e, mkt_6e.astype(float))),
            "brier": np.nan,
            "decided_n": np.nan,
            "overall_prec": np.nan,
            "bull_n": np.nan,
            "bull_prec": np.nan,
            "bear_n": np.nan,
            "bear_prec": np.nan,
            "market_decided_n": np.nan,
            "market_prec": np.nan,
            "share": np.nan,
        }
    )
    for mod_name, txts in [
        ("title_body_only", tb_6e),
        ("ocr_stripped_no_tickers", ocr_str_notk_6e),
        ("ocr_stripped", ocr_str_6e),
        ("ocr_stripped_plus_title_body", combo_6e),
    ]:
        oof = np.zeros(len(y_6e))
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        for tr, va in skf.split(np.arange(len(y_6e)), y_6e):
            pipe = make_pipeline(build_tfidf(max_char=80_000), LogisticRegression(C=2.0, max_iter=2000, random_state=SEED))
            pipe.fit([txts[i] for i in tr], y_6e[tr])
            oof[va] = pipe.predict_proba([txts[i] for i in va])[:, 1]
        rows.append(
            {
                "section": "cv_sec6e",
                "variant": mod_name,
                "model": "Logit_L2",
                "eval_set": "CV5_Sec6E",
                "n": int(len(y_6e)),
                "roc_auc": float(roc_auc_score(y_6e, oof)),
                "auc_market": float(roc_auc_score(y_6e[mkt_6e], oof[mkt_6e])),
                "auc_single_stock": float(roc_auc_score(y_6e[~mkt_6e], oof[~mkt_6e])),
                "pr_auc_bear": float(average_precision_score(y_6e, oof)),
                "brier": float(brier_score_loss(y_6e, oof)),
                "decided_n": np.nan,
                "overall_prec": np.nan,
                "bull_n": np.nan,
                "bull_prec": np.nan,
                "bear_n": np.nan,
                "bear_prec": np.nan,
                "market_decided_n": np.nan,
                "market_prec": np.nan,
                "share": np.nan,
            }
        )

    # Part A2: Disjoint Cross-Source Holdout (5 ML families + Ensemble + no-ticker ablation)
    y_tr = (train_ss["screenshot_direction"] == BEAR).astype(int).to_numpy()
    y_ha = (holdout_all["text_direction"] == BEAR).astype(int).to_numpy()
    mkt_ha = holdout_all["is_market"].to_numpy(dtype=bool)
    y_hc = (holdout_clean["text_direction"] == BEAR).astype(int).to_numpy()
    mkt_hc = holdout_clean["is_market"].to_numpy(dtype=bool)
    y_bl = (blind_ocr["label"] == BEAR).astype(int).to_numpy()
    mkt_bl = blind_ocr["is_market"].to_numpy(dtype=bool)

    tr_full = train_ss["text"].tolist()
    ha_full = holdout_all["text"].tolist()
    hc_full = holdout_clean["text"].tolist()
    bl_full = blind_ocr["text"].tolist()

    tr_str = [strip_ocr_triggers(t) for t in tr_full]
    ha_str = [strip_ocr_triggers(t) for t in ha_full]
    hc_str = [strip_ocr_triggers(t) for t in hc_full]
    bl_str = [strip_ocr_triggers(t) for t in bl_full]

    tr_snt = [strip_tickers(t, symbols) for t in tr_str]
    ha_snt = [strip_tickers(t, symbols) for t in ha_str]
    hc_snt = [strip_tickers(t, symbols) for t in hc_str]

    for ename, y_ev, m_ev in [("Holdout_UnkTxt_All", y_ha, mkt_ha), ("Holdout_UnkTxt_Clean", y_hc, mkt_hc)]:
        rows.append(
            {
                "section": "ml_holdout",
                "variant": "is_market_only",
                "model": "flag",
                "eval_set": ename,
                "n": int(len(y_ev)),
                "roc_auc": float(roc_auc_score(y_ev, m_ev.astype(float))),
                "auc_market": 0.500,
                "auc_single_stock": 0.500,
                "pr_auc_bear": float(average_precision_score(y_ev, m_ev.astype(float))),
                "brier": np.nan,
                "decided_n": np.nan,
                "overall_prec": np.nan,
                "bull_n": np.nan,
                "bull_prec": np.nan,
                "bear_n": np.nan,
                "bear_prec": np.nan,
                "market_decided_n": np.nan,
                "market_prec": np.nan,
                "share": np.nan,
            }
        )

    def _fit_variant(
        vname: str,
        tr_txts: list[str],
        eval_dict: dict[str, tuple[list[str], np.ndarray, np.ndarray]],
        include_triggers: bool,
        include_tickers: bool,
        all_families: bool,
    ) -> dict[str, dict[str, np.ndarray]]:
        vec = build_tfidf()
        X_tr = vec.fit_transform(tr_txts)
        X_ev = {k: vec.transform(v[0]) for k, v in eval_dict.items()}
        sparse_models = {"Logit_L2": LogisticRegression(C=2.0, max_iter=2000, random_state=SEED)}
        if all_families:
            sparse_models["Logit_L1"] = LogisticRegression(
                C=1.0, l1_ratio=1.0, solver="liblinear", max_iter=2000, random_state=SEED
            )
            sparse_models["LinearSVM_Calib"] = CalibratedClassifierCV(
                LinearSVC(C=0.5, random_state=SEED), cv=3, method="sigmoid"
            )
        preds: dict[str, dict[str, np.ndarray]] = {m: {} for m in sparse_models}
        for mname, clf in sparse_models.items():
            clf.fit(X_tr, y_tr)
            for ename in eval_dict:
                preds[mname][ename] = clf.predict_proba(X_ev[ename])[:, 1]
        if all_families:
            svd = TruncatedSVD(n_components=96, random_state=SEED)
            D_tr = np.hstack(
                [
                    svd.fit_transform(X_tr).astype(np.float32),
                    extract_struct_features(tr_txts, include_triggers=include_triggers, include_tickers=include_tickers),
                ]
            )
            D_ev = {
                ename: np.hstack(
                    [
                        svd.transform(X_ev[ename]).astype(np.float32),
                        extract_struct_features(etxt, include_triggers=include_triggers, include_tickers=include_tickers),
                    ]
                )
                for ename, (etxt, _, _) in eval_dict.items()
            }
            gbdt = HistGradientBoostingClassifier(
                max_iter=250, max_depth=6, learning_rate=0.06, min_samples_leaf=30, l2_regularization=1.0, random_state=SEED
            )
            gbdt.fit(D_tr, y_tr)
            preds["HistGBDT_SVD"] = {ename: gbdt.predict_proba(D_ev[ename])[:, 1] for ename in eval_dict}
            mlp = make_pipeline(
                StandardScaler(),
                MLPClassifier(hidden_layer_sizes=(128, 64), alpha=0.05, max_iter=40, early_stopping=True, random_state=SEED),
            )
            mlp.fit(D_tr, y_tr)
            preds["MLP_SVD"] = {ename: mlp.predict_proba(D_ev[ename])[:, 1] for ename in eval_dict}
            preds["Ensemble_OCR"] = {
                ename: (preds["Logit_L2"][ename] + preds["LinearSVM_Calib"][ename] + preds["HistGBDT_SVD"][ename]) / 3.0
                for ename in eval_dict
            }
        for mname, ed in preds.items():
            for ename, (_, y_ev, m_ev) in eval_dict.items():
                p = ed[ename]
                if len(np.unique(y_ev)) < 2:
                    continue
                auc_m = float(roc_auc_score(y_ev[m_ev], p[m_ev])) if m_ev.sum() > 10 and len(np.unique(y_ev[m_ev])) == 2 else np.nan
                auc_s = float(roc_auc_score(y_ev[~m_ev], p[~m_ev])) if (~m_ev).sum() > 10 and len(np.unique(y_ev[~m_ev])) == 2 else np.nan
                rows.append(
                    {
                        "section": "ml_holdout",
                        "variant": vname,
                        "model": mname,
                        "eval_set": ename,
                        "n": int(len(y_ev)),
                        "roc_auc": float(roc_auc_score(y_ev, p)),
                        "auc_market": auc_m,
                        "auc_single_stock": auc_s,
                        "pr_auc_bear": float(average_precision_score(y_ev, p)),
                        "brier": float(brier_score_loss(y_ev, p)),
                        "decided_n": np.nan,
                        "overall_prec": np.nan,
                        "bull_n": np.nan,
                        "bull_prec": np.nan,
                        "bear_n": np.nan,
                        "bear_prec": np.nan,
                        "market_decided_n": np.nan,
                        "market_prec": np.nan,
                        "share": np.nan,
                    }
                )
        return preds

    preds_full = _fit_variant(
        "ocr_full",
        tr_full,
        {"Holdout_UnkTxt_All": (ha_full, y_ha, mkt_ha), "Holdout_UnkTxt_Clean": (hc_full, y_hc, mkt_hc), "Blind_50_OCR": (bl_full, y_bl, mkt_bl)},
        include_triggers=True,
        include_tickers=True,
        all_families=True,
    )
    preds_str = _fit_variant(
        "ocr_stripped",
        tr_str,
        {"Holdout_UnkTxt_All": (ha_str, y_ha, mkt_ha), "Holdout_UnkTxt_Clean": (hc_str, y_hc, mkt_hc), "Blind_50_OCR": (bl_str, y_bl, mkt_bl)},
        include_triggers=False,
        include_tickers=True,
        all_families=True,
    )
    _fit_variant(
        "ocr_stripped_no_tickers",
        tr_snt,
        {"Holdout_UnkTxt_All": (ha_snt, y_ha, mkt_ha), "Holdout_UnkTxt_Clean": (hc_snt, y_hc, mkt_hc)},
        include_triggers=False,
        include_tickers=False,
        all_families=False,
    )

    # Part A3: Category-level ROC-AUC on Holdout_UnkTxt_Clean (proving 0.509 on portfolio curves!)
    holdout_clean["category"] = [classify_undecided_row(t) for t in holdout_clean["text"]]
    p_hc_l2 = preds_full["Logit_L2"]["Holdout_UnkTxt_Clean"]
    p_hc_str = preds_str["Logit_L2"]["Holdout_UnkTxt_Clean"]
    for cat, g in holdout_clean.groupby("category"):
        idx = g.index.to_numpy()
        yc = y_hc[idx]
        if len(np.unique(yc)) < 2 or len(yc) < 20:
            continue
        rows.append(
            {
                "section": "ml_by_category",
                "variant": cat,
                "model": "Logit_L2",
                "eval_set": "Holdout_UnkTxt_Clean",
                "n": int(len(yc)),
                "roc_auc": float(roc_auc_score(yc, p_hc_l2[idx])),
                "auc_market": float(roc_auc_score(yc, g["is_market"].to_numpy(dtype=float))),
                "auc_single_stock": float(roc_auc_score(yc, p_hc_str[idx])),  # stripped AUC for comparison
                "pr_auc_bear": float(yc.mean()),
                "brier": np.nan,
                "decided_n": np.nan,
                "overall_prec": np.nan,
                "bull_n": np.nan,
                "bull_prec": np.nan,
                "bear_n": np.nan,
                "bear_prec": np.nan,
                "market_decided_n": np.nan,
                "market_prec": np.nan,
                "share": np.nan,
            }
        )

    # Part B1: Parser V2 Rule-by-Rule Ablation on Holdout_UnkTxt_All & Clean
    rule_configs = [
        ("R1_only_missed_options", dict(enable_r1=True, enable_r2=False, enable_r3=False, enable_r4=False)),
        ("R2_only_typos_lower", dict(enable_r1=False, enable_r2=True, enable_r3=False, enable_r4=False)),
        ("R3_only_equity_shares", dict(enable_r1=False, enable_r2=False, enable_r3=True, enable_r4=False)),
        ("R4_only_explicit_short", dict(enable_r1=False, enable_r2=False, enable_r3=False, enable_r4=True)),
        ("V2_R1_R2_options", dict(enable_r1=True, enable_r2=True, enable_r3=False, enable_r4=False)),
        ("V2_R1_R2_R3_full", dict(enable_r1=True, enable_r2=True, enable_r3=True, enable_r4=False)),
    ]
    for rname, kw in rule_configs:
        for hname, hdf in [("Holdout_UnkTxt_All", holdout_all), ("Holdout_UnkTxt_Clean", holdout_clean)]:
            preds_dir = [positions_direction(parse_positions_v2(txt, symbols, list(tks), **kw)[0]) for txt, tks in zip(hdf["text"], hdf["tickers"])]
            preds_s = pd.Series(preds_dir)
            dec_m = preds_s.isin([BULL, BEAR])
            bull_m = preds_s == BULL
            bear_m = preds_s == BEAR
            mkt_m = dec_m & hdf["is_market"].to_numpy(dtype=bool)
            truth = hdf["text_direction"]
            rows.append(
                {
                    "section": "parser_v2_ablation",
                    "variant": rname,
                    "model": "Parser_V2",
                    "eval_set": hname,
                    "n": int(len(hdf)),
                    "roc_auc": np.nan,
                    "auc_market": np.nan,
                    "auc_single_stock": np.nan,
                    "pr_auc_bear": np.nan,
                    "brier": np.nan,
                    "decided_n": int(dec_m.sum()),
                    "overall_prec": float((preds_s[dec_m] == truth[dec_m]).mean()) if dec_m.any() else np.nan,
                    "bull_n": int(bull_m.sum()),
                    "bull_prec": float((truth[bull_m] == BULL).mean()) if bull_m.any() else np.nan,
                    "bear_n": int(bear_m.sum()),
                    "bear_prec": float((truth[bear_m] == BEAR).mean()) if bear_m.any() else np.nan,
                    "market_decided_n": int(mkt_m.sum()),
                    "market_prec": float((preds_s[mkt_m] == truth[mkt_m]).mean()) if mkt_m.any() else np.nan,
                    "share": float(dec_m.mean()),
                }
            )

    # Part B2: Parser V2 Era Stability (2020-2021 vs 2022-2025) on ALL clean undecided-OCR posts with clean text_direction
    hc_era = df[unk_mask & df["text_direction"].isin([BULL, BEAR])].copy().reset_index(drop=True)
    hc_era["is_clean_td"] = [
        is_clean_text_direction(td, ti, bo, list(tk))
        for td, ti, bo, tk in zip(hc_era["text_direction"], hc_era["title"], hc_era["selftext"], hc_era["tickers"])
    ]
    hc_era = hc_era[hc_era["is_clean_td"]].copy().reset_index(drop=True)
    hc_era["v2_pred"] = [
        positions_direction(parse_positions_v2(txt, symbols, list(tks), True, True, True, False)[0])
        for txt, tks in zip(hc_era["text"], hc_era["tickers"])
    ]
    hc_era["era"] = np.where(hc_era["trade_date"].dt.year <= 2021, "2020_2021", "2022_2025")
    for era_lbl, g in hc_era[hc_era["v2_pred"].isin([BULL, BEAR])].groupby("era"):
        bm = g["v2_pred"] == BULL
        rm = g["v2_pred"] == BEAR
        mm = g["is_market"].to_numpy(dtype=bool)
        rows.append(
            {
                "section": "parser_v2_era",
                "variant": f"V2_R1_R2_R3_{era_lbl}",
                "model": "Parser_V2",
                "eval_set": era_lbl,
                "n": int(len(g)),
                "roc_auc": np.nan,
                "auc_market": np.nan,
                "auc_single_stock": np.nan,
                "pr_auc_bear": np.nan,
                "brier": np.nan,
                "decided_n": int(len(g)),
                "overall_prec": float((g["v2_pred"] == g["text_direction"]).mean()),
                "bull_n": int(bm.sum()),
                "bull_prec": float((g.loc[bm, "text_direction"] == BULL).mean()) if bm.any() else np.nan,
                "bear_n": int(rm.sum()),
                "bear_prec": float((g.loc[rm, "text_direction"] == BEAR).mean()) if rm.any() else np.nan,
                "market_decided_n": int(mm.sum()),
                "market_prec": float((g.loc[mm, "v2_pred"] == g.loc[mm, "text_direction"]).mean()) if mm.any() else np.nan,
                "share": np.nan,
            }
        )

    # Part C: Apply Parser V2 (R1+R2+R3, excluding R4) across all 310,220 pre-test posts + Fix #5 composition disclosure!
    v2_ss_dir = df["screenshot_direction"].to_numpy(dtype=object).copy()
    v2_ss_tag = np.where(df["screenshot_direction"].isin([BULL, BEAR]), "v1_orig", "none").astype(object)
    v2_tickers = [list(ts) for ts in df["tickers"]]
    for idx in np.flatnonzero((df["n_read"] > 0) & (df["screenshot_direction"] == UNKNOWN)):
        pos, tag = parse_positions_v2(df.at[idx, "text"], symbols, v2_tickers[idx], True, True, True, False)
        d = positions_direction(pos)
        if d in (BULL, BEAR, MIXED):
            v2_ss_dir[idx] = d
            v2_ss_tag[idx] = tag
            new_tks = [p.ticker for p in pos if p.ticker]
            if new_tks:
                v2_tickers[idx] = list(dict.fromkeys(v2_tickers[idx] + new_tks))

    text_src_clean = np.where(df["text_direction"].isin([BULL, BEAR]), "text", "none")
    v2_dir = np.array([combine_layers(td, ts, ss)[0] for td, ts, ss in zip(df["text_direction"], text_src_clean, v2_ss_dir)], dtype=object)
    v2_is_market = np.array([any(t in MARKET for t in ts) for ts in v2_tickers], dtype=bool)

    up = pd.DataFrame(
        {
            "id": df["id"],
            "trade_date": df["trade_date"],
            "flair": df["flair"],
            "n_read": df["n_read"],
            "is_market_v1": df["is_market"],
            "is_market_v2": v2_is_market,
            "tickers_v1": df["tickers"],
            "tickers_v2": v2_tickers,
            "dir_v1": df["direction"],
            "dir_v2": v2_dir,
            "v2_ss_tag": v2_ss_tag,
        }
    )

    # Explicit Fix #5 disclosure: R3_equity_shares vs R1+R2_options across newly decided posts + yearly breakdown
    newly = up[(up["dir_v1"] == UNKNOWN) & (up["dir_v2"].isin([BULL, BEAR]))].copy()
    newly["year"] = newly["trade_date"].dt.year
    newly["is_r3"] = newly["v2_ss_tag"].str.contains("R3", na=False)
    v1_dec_n = int(up["dir_v1"].isin([BULL, BEAR]).sum())
    v2_dec_n = int(up["dir_v2"].isin([BULL, BEAR]).sum())
    comp_items = [
        ("net_decided_gain_corpus", v2_dec_n - v1_dec_n, (v2_dec_n - v1_dec_n) / max(v1_dec_n, 1), np.nan, np.nan),
        ("newly_decided_total", len(newly), 1.0, int((newly["dir_v2"] == BULL).sum()), int((newly["dir_v2"] == BEAR).sum())),
        ("newly_decided_R3_equity_shares", int(newly["is_r3"].sum()), float(newly["is_r3"].mean()), int(((newly["is_r3"]) & (newly["dir_v2"] == BULL)).sum()), int(((newly["is_r3"]) & (newly["dir_v2"] == BEAR)).sum())),
        ("newly_decided_R1_R2_options", int((~newly["is_r3"]).sum()), float((~newly["is_r3"]).mean()), int(((~newly["is_r3"]) & (newly["dir_v2"] == BULL)).sum()), int(((~newly["is_r3"]) & (newly["dir_v2"] == BEAR)).sum())),
        ("newly_decided_R3_in_2021", int(((newly["is_r3"]) & (newly["year"] == 2021)).sum()), float(((newly["is_r3"]) & (newly["year"] == 2021)).sum() / max(len(newly), 1)), np.nan, np.nan),
    ]
    for yr in sorted(newly["year"].unique()):
        sub_y = newly[newly["year"] == yr]
        comp_items.append((f"newly_R3_year_{yr}", int(sub_y["is_r3"].sum()), float(sub_y["is_r3"].mean()), np.nan, np.nan))
        comp_items.append((f"newly_R1_R2_year_{yr}", int((~sub_y["is_r3"]).sum()), float((~sub_y["is_r3"]).mean()), np.nan, np.nan))
    for lbl, cnt, sh, bn, rn in comp_items:
        rows.append(
            {
                "section": "parser_v2_composition",
                "variant": lbl,
                "model": "Parser_V2",
                "eval_set": "All_Pretest_310k",
                "n": int(len(newly)),
                "roc_auc": np.nan,
                "auc_market": np.nan,
                "auc_single_stock": np.nan,
                "pr_auc_bear": np.nan,
                "brier": np.nan,
                "decided_n": int(cnt),
                "overall_prec": np.nan,
                "bull_n": bn,
                "bull_prec": np.nan,
                "bear_n": rn,
                "bear_prec": np.nan,
                "market_decided_n": np.nan,
                "market_prec": np.nan,
                "share": float(sh),
            }
        )

    return pd.DataFrame(rows), up


def run_denoising_comparison(
    up: pd.DataFrame,
    spy_pre: pd.DataFrame,
    vix_pre: pd.Series,
    prices_dir: Path,
    orig_idx: pd.DataFrame,
    sessions: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Build ``denoising_comparison.csv`` enforcing Fixes #3 & #4 and strict < 2025-11-01."""
    spy_ret = np.log(spy_pre["adj_close"]).diff()
    r1_lag = spy_ret.shift(1)
    r5_sum = spy_ret.rolling(5).sum()
    start_dt = pd.Timestamp("2020-03-31")

    ct_mkt_v1 = aggregate_daily_counts(up[up["is_market_v1"]], "dir_v1", sessions)
    ct_mkt_v2 = aggregate_daily_counts(up[up["is_market_v2"]], "dir_v2", sessions)
    ct_all_v1 = aggregate_daily_counts(up, "dir_v1", sessions)
    ct_all_v2 = aggregate_daily_counts(up, "dir_v2", sessions)

    print("  [3a] Building market/WSB denoised tables & causality proof...", flush=True)
    idx_mkt_v1, _ = build_denoised_table(ct_mkt_v1, include_kalman=True)
    idx_mkt_v2, _ = build_denoised_table(ct_mkt_v2, include_kalman=True)
    idx_all_v1, _ = build_denoised_table(ct_all_v1, include_kalman=True)
    idx_all_v2, _ = build_denoised_table(ct_all_v2, include_kalman=True)

    rows: list[dict] = []

    # Section 1: Strict Causality Perturbation Proof (EB-BB & Kalman_Het)
    k_test = idx_mkt_v2["fear_cnt"].to_numpy(dtype=float)
    n_test = idx_mkt_v2["known"].to_numpy(dtype=float)
    half = len(k_test) // 2
    k_pert, n_pert = k_test.copy(), n_test.copy()
    k_pert[half:] = 0.0
    n_pert[half:] = 50.0
    eb1, _, _ = causal_eb_betabinom(k_test, n_test)
    eb2, _, _ = causal_eb_betabinom(k_pert, n_pert)
    kf1, _, _ = causal_heteroskedastic_kalman(k_test, n_test)
    kf2, _, _ = causal_heteroskedastic_kalman(k_pert, n_pert)
    eb_diff = float(np.nanmax(np.abs(eb1[:half] - eb2[:half])))
    kf_diff = float(np.nanmax(np.abs(kf1[:half] - kf2[:half])))
    assert eb_diff == 0.0 and kf_diff == 0.0, "Causality leak detected!"
    for dname, mdiff in [("EB_BetaBinom", eb_diff), ("Kalman_Het", kf_diff)]:
        rows.append(
            {
                "section": "causality_proof",
                "scope": "MARKET_V2",
                "denoiser": dname,
                "metric_name": "max_abs_diff_first_half",
                "n": int(half),
                "mean_decided": float(mdiff),
                "greed_noise_share": np.nan,
                "fear_noise_share": np.nan,
                "corr_greed_r1lag": np.nan,
                "corr_fear_r1lag": np.nan,
                "corr_greed_r5": np.nan,
                "corr_fear_r5": np.nan,
                "max_abs_z": np.nan,
                "forward_p": np.nan,
                "forward_p_holm": np.nan,
                "reverse_p": np.nan,
                "reverse_p_holm": np.nan,
                "verdict": "STRICTLY_CAUSAL",
                "wf_diff": np.nan,
                "wf_low": np.nan,
                "wf_high": np.nan,
            }
        )

    # Section 2: Variance Decomposition + Apples-to-Apples 1d r_{t-1} & 5d r5 Echoes (Fix #4!)
    for idx_name, tbl in [
        ("MARKET_V1_Baseline", idx_mkt_v1),
        ("MARKET_V2_Parser", idx_mkt_v2),
        ("ALL_WSB_V1", idx_all_v1),
        ("ALL_WSB_V2_Parser", idx_all_v2),
    ]:
        sub = tbl[tbl.index >= start_dt]
        n_arr = sub["known"].to_numpy(dtype=float)
        p_g = float(sub["bull_gain"].sum() / max(sub["known"].sum(), 1.0))
        p_f = float(sub["fear_cnt"].sum() / max(sub["known"].sum(), 1.0))
        binom_g = float(np.mean(n_arr * p_g * (1.0 - p_g) / ((n_arr + 2.0) ** 2)))
        binom_f = float(np.mean(n_arr * p_f * (1.0 - p_f) / ((n_arr + 2.0) ** 2)))
        for dname, gc, fc, vg_col, vf_col in [
            ("Laplace", "greed_lap", "fear_lap", None, None),
            ("EB_BetaBinom", "greed_eb", "fear_eb", "greed_eb_post_var", "fear_eb_post_var"),
            ("EWMA5_Laplace", "greed_ewma5_lap", "fear_ewma5_lap", None, None),
            ("EWMA5_EB", "greed_ewma5_eb", "fear_ewma5_eb", None, None),
            ("Kalman_Het", "greed_kalman", "fear_kalman", "greed_kalman_var", "fear_kalman_var"),
        ]:
            vg = float(sub[gc].var())
            vf = float(sub[fc].var())
            if dname == "Laplace":
                ns_g, ns_f = binom_g / vg, binom_f / vf
            elif vg_col is not None:
                ng, nf = float(sub[vg_col].mean()), float(sub[vf_col].mean())
                ns_g, ns_f = ng / (vg + ng), nf / (vf + nf)
            else:
                ns_g, ns_f = np.nan, np.nan
            gz, fz = sub[f"{gc}_z"], sub[f"{fc}_z"]
            rows.append(
                {
                    "section": "variance_and_echo",
                    "scope": idx_name,
                    "denoiser": dname,
                    "metric_name": "2020-03-31_to_2025-10-31",
                    "n": int(len(sub)),
                    "mean_decided": float(sub["known"].mean()),
                    "greed_noise_share": ns_g,
                    "fear_noise_share": ns_f,
                    "corr_greed_r1lag": float(gz.corr(r1_lag.reindex(sub.index))),
                    "corr_fear_r1lag": float(fz.corr(r1_lag.reindex(sub.index))),
                    "corr_greed_r5": float(gz.corr(r5_sum.reindex(sub.index))),
                    "corr_fear_r5": float(fz.corr(r5_sum.reindex(sub.index))),
                    "max_abs_z": float(max(gz.abs().max(), fz.abs().max())),
                    "forward_p": np.nan,
                    "forward_p_holm": np.nan,
                    "reverse_p": np.nan,
                    "reverse_p_holm": np.nan,
                    "verdict": "",
                    "wf_diff": np.nan,
                    "wf_low": np.nan,
                    "wf_high": np.nan,
                }
            )

    # Section 3: Strict Pre-Test (< 2025-11-01 hard-sliced) SPY Circular-Shift Lead-Lag (500 shifts)
    print("  [3b] Running strict <2025-11-01 SPY 500-shift lead-lag...", flush=True)
    ctrl_pre = price_controls(spy_ret)
    ctrl_pre["log_vix"] = np.log(vix_pre).reindex(spy_ret.index)
    spy_ll_cols = {
        "mkt_v1_greed_lap_z": idx_mkt_v1["greed_lap_z"].reindex(spy_ret.index),
        "mkt_v1_fear_lap_z": idx_mkt_v1["fear_lap_z"].reindex(spy_ret.index),
        "mkt_v2_greed_lap_z": idx_mkt_v2["greed_lap_z"].reindex(spy_ret.index),
        "mkt_v2_fear_lap_z": idx_mkt_v2["fear_lap_z"].reindex(spy_ret.index),
        "mkt_v2_greed_eb_z": idx_mkt_v2["greed_eb_z"].reindex(spy_ret.index),
        "mkt_v2_fear_eb_z": idx_mkt_v2["fear_eb_z"].reindex(spy_ret.index),
        "mkt_v2_greed_kalman_z": idx_mkt_v2["greed_kalman_z"].reindex(spy_ret.index),
        "mkt_v2_fear_kalman_z": idx_mkt_v2["fear_kalman_z"].reindex(spy_ret.index),
        "mkt_v2_fear_ewma5_eb_z": idx_mkt_v2["fear_ewma5_eb_z"].reindex(spy_ret.index),
        "allwsb_v2_greed_eb_z": idx_all_v2["greed_eb_z"].reindex(spy_ret.index),
        "allwsb_v2_fear_eb_z": idx_all_v2["fear_eb_z"].reindex(spy_ret.index),
        "allwsb_v2_greed_kalman_z": idx_all_v2["greed_kalman_z"].reindex(spy_ret.index),
        "allwsb_v2_fear_kalman_z": idx_all_v2["fear_kalman_z"].reindex(spy_ret.index),
    }
    vd_spy = fast_granger_verdicts(spy_ll_cols, spy_ret, ctrl_pre, n_shifts=500, seed=SEED)
    for _, r in vd_spy.iterrows():
        rows.append(
            {
                "section": "spy_leadlag_strict",
                "scope": "SPY_PRETEST",
                "denoiser": r["column"],
                "metric_name": "granger_500shifts_holm",
                "n": int(r["n"]),
                "mean_decided": np.nan,
                "greed_noise_share": np.nan,
                "fear_noise_share": np.nan,
                "corr_greed_r1lag": np.nan,
                "corr_fear_r1lag": np.nan,
                "corr_greed_r5": np.nan,
                "corr_fear_r5": np.nan,
                "max_abs_z": np.nan,
                "forward_p": float(r["forward_p"]),
                "forward_p_holm": float(r["forward_p_holm"]),
                "reverse_p": float(r["reverse_p"]),
                "reverse_p_holm": float(r["reverse_p_holm"]),
                "verdict": str(r["verdict"]),
                "wf_diff": np.nan,
                "wf_low": np.nan,
                "wf_high": np.nan,
            }
        )

    # Section 4: Panel-8 Clipped +/-5 & min_std=1e-2 Recovery (Fix #3!)
    print("  [3c] Building Panel-8 denoised tables & clipped +/-5 recovery...", flush=True)
    panel_v1: dict[str, pd.DataFrame] = {}
    panel_v2: dict[str, pd.DataFrame] = {}
    panel_ret: dict[str, pd.Series] = {}
    panel_prices_pre: dict[str, pd.DataFrame] = {}
    for stk in PANEL_STOCKS:
        m1 = up["tickers_v1"].map(lambda ts: stk in ts)
        m2 = up["tickers_v2"].map(lambda ts: stk in ts)
        ct1 = aggregate_daily_counts(up[m1], "dir_v1", sessions)
        ct2 = aggregate_daily_counts(up[m2], "dir_v2", sessions)
        t1, _ = build_denoised_table(ct1, include_kalman=False, clip_z=None)
        t2, _ = build_denoised_table(ct2, include_kalman=True, clip_z=None)
        for tbl in (t1, t2):
            for col in ["greed_lap", "fear_lap", "greed_eb", "fear_eb", "greed_kalman", "fear_kalman"]:
                if col in tbl.columns:
                    tbl[f"{col}_z_c5"] = tbl[f"{col}_z"].clip(-5.0, 5.0)
                    tbl[f"{col}_z_m2"] = safe_rolling_z(tbl[col], Z_WINDOW, min_std=1e-2)
        panel_v1[stk], panel_v2[stk] = t1, t2
        sdf = pd.read_csv(prices_dir / f"{stk}.csv", parse_dates=["date"], index_col="date").sort_index()
        sdf = sdf[sdf.index < PRE_TEST_END].copy()
        panel_prices_pre[stk] = sdf
        panel_ret[stk] = np.log(sdf["adj_close"]).diff()
        abn_r5 = (panel_ret[stk] - spy_ret).rolling(5).sum()

        for tag, r5_val, mz in [
            ("v1_lap_c5", float(t1["fear_lap_z_c5"].corr(abn_r5)), float(t1["fear_lap_z_c5"].abs().max())),
            ("v2_eb_c5", float(t2["fear_eb_z_c5"].corr(abn_r5)), float(t2["fear_eb_z_c5"].abs().max())),
            ("v2_kf_unclipped_bug", float(t2["fear_kalman_z"].corr(abn_r5)), float(t2["fear_kalman_z"].abs().max())),
            ("v2_kf_clipped_5", float(t2["fear_kalman_z_c5"].corr(abn_r5)), float(t2["fear_kalman_z_c5"].abs().max())),
            ("v2_kf_minstd_1e2", float(t2["fear_kalman_z_m2"].corr(abn_r5)), float(t2["fear_kalman_z_m2"].abs().max())),
        ]:
            rows.append(
                {
                    "section": "panel8_clip_fix",
                    "scope": stk,
                    "denoiser": tag,
                    "metric_name": "abn_r5_fear_echo",
                    "n": int(len(t2)),
                    "mean_decided": float(t2["known"].mean() if tag.startswith("v2") else t1["known"].mean()),
                    "greed_noise_share": np.nan,
                    "fear_noise_share": np.nan,
                    "corr_greed_r1lag": np.nan,
                    "corr_fear_r1lag": np.nan,
                    "corr_greed_r5": np.nan,
                    "corr_fear_r5": r5_val,
                    "max_abs_z": mz,
                    "forward_p": np.nan,
                    "forward_p_holm": np.nan,
                    "reverse_p": np.nan,
                    "reverse_p_holm": np.nan,
                    "verdict": "",
                    "wf_diff": np.nan,
                    "wf_low": np.nan,
                    "wf_high": np.nan,
                }
            )

    # Panel-8 clipped lead-lag verdicts (strict < 2025-11-01, n_shifts=200)
    print("  [3d] Running clipped Panel-8 200-shift lead-lag...", flush=True)
    p_specs = [
        ("v1_greed_lap_c5", panel_v1, "greed_lap_z_c5"),
        ("v1_fear_lap_c5", panel_v1, "fear_lap_z_c5"),
        ("v2_greed_eb_c5", panel_v2, "greed_eb_z_c5"),
        ("v2_fear_eb_c5", panel_v2, "fear_eb_z_c5"),
        ("v2_greed_kf_c5", panel_v2, "greed_kalman_z_c5"),
        ("v2_fear_kf_c5", panel_v2, "fear_kalman_z_c5"),
        ("v2_greed_kf_m2", panel_v2, "greed_kalman_z_m2"),
        ("v2_fear_kf_m2", panel_v2, "fear_kalman_z_m2"),
    ]
    p_ll_raw = []
    for lbl, pdct, col in p_specs:
        by_tk = {stk: pdct[stk][col].dropna() for stk in PANEL_STOCKS}
        res = fast_panel_tests(by_tk, panel_ret, spy_ret, horizon=20, lags=5, n_shifts=200, seed=SEED)
        p_ll_raw.append({"column": lbl, "max_abs_z": float(max(s.abs().max() for s in by_tk.values())), **res})
    p_ll_df = pd.DataFrame(p_ll_raw)
    p_ll_df["forward_p_holm"] = multipletests(p_ll_df["forward_p"], method="holm")[1]
    p_ll_df["reverse_p_holm"] = multipletests(p_ll_df["reverse_p"], method="holm")[1]
    p_ll_df["verdict"] = [classify(f, r) for f, r in zip(p_ll_df["forward_p_holm"], p_ll_df["reverse_p_holm"])]
    for _, r in p_ll_df.iterrows():
        rows.append(
            {
                "section": "panel8_leadlag_clipped",
                "scope": "PANEL8_PRETEST",
                "denoiser": r["column"],
                "metric_name": "panel_200shifts_holm",
                "n": int(r["n"]),
                "mean_decided": np.nan,
                "greed_noise_share": np.nan,
                "fear_noise_share": np.nan,
                "corr_greed_r1lag": np.nan,
                "corr_fear_r1lag": np.nan,
                "corr_greed_r5": np.nan,
                "corr_fear_r5": np.nan,
                "max_abs_z": float(r["max_abs_z"]),
                "forward_p": float(r["forward_p"]),
                "forward_p_holm": float(r["forward_p_holm"]),
                "reverse_p": float(r["reverse_p"]),
                "reverse_p_holm": float(r["reverse_p_holm"]),
                "verdict": str(r["verdict"]),
                "wf_diff": np.nan,
                "wf_low": np.nan,
                "wf_high": np.nan,
            }
        )

    # Subsample robustness check on v2_greed_kf_c5 (excl GME/AMC & 2022-2025)
    for sub_lbl, stks, s_dt in [
        ("v2_greed_kf_c5_excl_GME_AMC", [s for s in PANEL_STOCKS if s not in ("GME", "AMC")], "2020-01-01"),
        ("v2_greed_kf_c5_2022_2025", PANEL_STOCKS, "2022-01-01"),
    ]:
        by_tk = {s: panel_v2[s]["greed_kalman_z_c5"].dropna().loc[lambda x: x.index >= pd.Timestamp(s_dt)] for s in stks}
        res = fast_panel_tests(by_tk, {s: panel_ret[s] for s in stks}, spy_ret, horizon=20, lags=5, n_shifts=100, seed=SEED)
        rows.append(
            {
                "section": "panel8_leadlag_subsample",
                "scope": "PANEL8_PRETEST",
                "denoiser": sub_lbl,
                "metric_name": "panel_100shifts_check",
                "n": int(res["n"]),
                "mean_decided": np.nan,
                "greed_noise_share": np.nan,
                "fear_noise_share": np.nan,
                "corr_greed_r1lag": np.nan,
                "corr_fear_r1lag": np.nan,
                "corr_greed_r5": np.nan,
                "corr_fear_r5": np.nan,
                "max_abs_z": 5.0,
                "forward_p": float(res["forward_p"]),
                "forward_p_holm": np.nan,
                "reverse_p": float(res["reverse_p"]),
                "reverse_p_holm": np.nan,
                "verdict": classify(float(res["forward_p"]), float(res["reverse_p"])),
                "wf_diff": float(res.get("forward_coef", np.nan)),
                "wf_low": np.nan,
                "wf_high": np.nan,
            }
        )

    # Section 5: Strict Pre-Test (< 2025-11-01) Walk-Forward Contrasts (SPY 5% + Clipped Panel-8 15%)
    print("  [3e] Running strict <2025-11-01 SPY & Panel-8 walk-forward contrasts...", flush=True)
    orig_mkt = orig_idx[orig_idx["scope"] == "MARKET"].set_index("trade_date").sort_index()
    pf = price_features(spy_pre, vix_pre)
    pcols = list(pf.columns)
    mkt_design = (
        pf.join(orig_mkt[["finbert_z", "gain_share_z", "log_posts_z"]], how="inner")
        .join(
            idx_mkt_v1[["coverage_z", "greed_lap_z", "fear_lap_z"]].rename(
                columns={"coverage_z": "v1_cov_z", "greed_lap_z": "v1_g_z", "fear_lap_z": "v1_f_z"}
            ),
            how="inner",
        )
        .join(
            idx_mkt_v2[["coverage_z", "greed_lap_z", "fear_lap_z", "greed_eb_z", "fear_eb_z", "greed_kalman_z", "fear_kalman_z"]].rename(
                columns={
                    "coverage_z": "v2_cov_z",
                    "greed_lap_z": "v2_g_z",
                    "fear_lap_z": "v2_f_z",
                    "greed_eb_z": "v2_geb_z",
                    "fear_eb_z": "v2_feb_z",
                    "greed_kalman_z": "v2_gkf_z",
                    "fear_kalman_z": "v2_fkf_z",
                }
            ),
            how="inner",
        )
        .join(
            idx_all_v2[["greed_eb_z", "fear_eb_z", "greed_kalman_z", "fear_kalman_z"]].rename(
                columns={"greed_eb_z": "all_geb_z", "fear_eb_z": "all_feb_z", "greed_kalman_z": "all_gkf_z", "fear_kalman_z": "all_fkf_z"}
            ),
            how="inner",
        )
        .dropna()
    )
    mkt_groups = {
        "tone_gain": pcols + ["finbert_z", "gain_share_z", "log_posts_z"],
        "v1_dir": pcols + ["finbert_z", "gain_share_z", "log_posts_z", "v1_cov_z", "v1_g_z", "v1_f_z"],
        "v2_dir": pcols + ["finbert_z", "gain_share_z", "log_posts_z", "v2_cov_z", "v2_g_z", "v2_f_z"],
        "v2_eb": pcols + ["finbert_z", "gain_share_z", "log_posts_z", "v2_cov_z", "v2_geb_z", "v2_feb_z"],
        "v2_kalman": pcols + ["finbert_z", "gain_share_z", "log_posts_z", "v2_cov_z", "v2_gkf_z", "v2_fkf_z"],
        "allwsb_v2_eb": pcols + ["finbert_z", "gain_share_z", "log_posts_z", "all_geb_z", "all_feb_z"],
        "allwsb_v2_kalman": pcols + ["finbert_z", "gain_share_z", "log_posts_z", "all_gkf_z", "all_fkf_z"],
    }
    models_all = {k: v for k, v in make_models(SEED).items() if k in ("logit_l2", "logit_l1", "svm_rbf")}
    for kind in ("drawdown", "rebound"):
        # spy_pre is ALREADY strictly < 2025-11-01 -> last 20 rows are NaN -> zero Nov-2025 overlap!
        y_s = make_target(spy_pre["adj_close"], kind, 0.05, 20).reindex(mkt_design.index)
        fin = y_s.notna()
        fr, y_arr, d_arr = mkt_design[fin], y_s[fin].to_numpy(), mkt_design[fin].index.to_numpy()
        preds = {}
        for gn, gc in mkt_groups.items():
            Xg = fr[gc].to_numpy(dtype=float)
            for mn, mod in models_all.items():
                preds[(gn, mn)] = out_of_fold_scores(Xg, y_arr, mod, 252, 63, 20, dates=d_arr, seed=SEED)
        for mn in models_all:
            for gn in ("v1_dir", "v2_dir", "v2_eb", "v2_kalman", "allwsb_v2_eb", "allwsb_v2_kalman"):
                diff = block_bootstrap_diff(y_arr, preds[(gn, mn)], preds[("tone_gain", mn)], dates=d_arr, seed=SEED)
                rows.append(
                    {
                        "section": "wf_contrasts_strict",
                        "scope": "MARKET",
                        "denoiser": gn,
                        "metric_name": f"{kind}_{mn}_vs_tone_gain",
                        "n": int(diff["n"]),
                        "mean_decided": np.nan,
                        "greed_noise_share": np.nan,
                        "fear_noise_share": np.nan,
                        "corr_greed_r1lag": np.nan,
                        "corr_fear_r1lag": np.nan,
                        "corr_greed_r5": np.nan,
                        "corr_fear_r5": np.nan,
                        "max_abs_z": np.nan,
                        "forward_p": np.nan,
                        "forward_p_holm": np.nan,
                        "reverse_p": np.nan,
                        "reverse_p_holm": np.nan,
                        "verdict": "SPAN_ZERO" if (diff["low"] <= 0.0 <= diff["high"]) else "NONZERO",
                        "wf_diff": float(diff["diff"]),
                        "wf_low": float(diff["low"]),
                        "wf_high": float(diff["high"]),
                    }
                )

    # Clipped Panel-8 linear walk-forward (15%, strict < 2025-11-01)
    panel_frames = []
    for stk in PANEL_STOCKS:
        sdf = panel_prices_pre[stk]
        spf = price_features(sdf, vix_pre)
        osub = orig_idx[orig_idx["scope"] == stk].set_index("trade_date").sort_index()
        f = (
            spf.join(osub[["finbert_z", "gain_share_z", "log_posts_z"]], how="inner")
            .join(
                panel_v1[stk][["coverage_z", "greed_lap_z_c5", "fear_lap_z_c5"]].rename(
                    columns={"coverage_z": "v1_cov_z", "greed_lap_z_c5": "v1_g_z", "fear_lap_z_c5": "v1_f_z"}
                ),
                how="inner",
            )
            .join(
                panel_v2[stk][["coverage_z", "greed_eb_z_c5", "fear_eb_z_c5", "greed_kalman_z_c5", "fear_kalman_z_c5"]].rename(
                    columns={
                        "coverage_z": "v2_cov_z",
                        "greed_eb_z_c5": "v2_geb_z",
                        "fear_eb_z_c5": "v2_feb_z",
                        "greed_kalman_z_c5": "v2_gkf_z",
                        "fear_kalman_z_c5": "v2_fkf_z",
                    }
                ),
                how="inner",
            )
            .dropna()
        )
        for kind in ("drawdown", "rebound"):
            f[f"target_{kind}"] = make_target(sdf["adj_close"], kind, 0.15, 20).reindex(f.index)
        panel_frames.append(f.assign(ticker=stk))
    p_design = pd.concat(panel_frames).sort_index(kind="stable")
    p_groups = {
        "tone_gain": pcols + ["finbert_z", "gain_share_z", "log_posts_z"],
        "v1_dir": pcols + ["finbert_z", "gain_share_z", "log_posts_z", "v1_cov_z", "v1_g_z", "v1_f_z"],
        "v2_eb_c5": pcols + ["finbert_z", "gain_share_z", "log_posts_z", "v2_cov_z", "v2_geb_z", "v2_feb_z"],
        "v2_kalman_c5": pcols + ["finbert_z", "gain_share_z", "log_posts_z", "v2_cov_z", "v2_gkf_z", "v2_fkf_z"],
    }
    lin_models = {k: v for k, v in models_all.items() if k in ("logit_l2", "logit_l1")}
    for kind in ("drawdown", "rebound"):
        fin = p_design[f"target_{kind}"].notna()
        fr, y_arr, d_arr = p_design[fin], p_design.loc[fin, f"target_{kind}"].to_numpy(), p_design.loc[fin].index.to_numpy()
        preds = {}
        for gn, gc in p_groups.items():
            Xg = fr[gc].to_numpy(dtype=float)
            for mn, mod in lin_models.items():
                preds[(gn, mn)] = out_of_fold_scores(Xg, y_arr, mod, 252, 63, 20, dates=d_arr, seed=SEED)
        for mn in lin_models:
            for gn in ("v1_dir", "v2_eb_c5", "v2_kalman_c5"):
                diff = block_bootstrap_diff(y_arr, preds[(gn, mn)], preds[("tone_gain", mn)], dates=d_arr, seed=SEED)
                rows.append(
                    {
                        "section": "wf_contrasts_strict",
                        "scope": "PANEL8_CLIP5",
                        "denoiser": gn,
                        "metric_name": f"{kind}_{mn}_vs_tone_gain",
                        "n": int(diff["n"]),
                        "mean_decided": np.nan,
                        "greed_noise_share": np.nan,
                        "fear_noise_share": np.nan,
                        "corr_greed_r1lag": np.nan,
                        "corr_fear_r1lag": np.nan,
                        "corr_greed_r5": np.nan,
                        "corr_fear_r5": np.nan,
                        "max_abs_z": 5.0,
                        "forward_p": np.nan,
                        "forward_p_holm": np.nan,
                        "reverse_p": np.nan,
                        "reverse_p_holm": np.nan,
                        "verdict": "SPAN_ZERO" if (diff["low"] <= 0.0 <= diff["high"]) else "NONZERO",
                        "wf_diff": float(diff["diff"]),
                        "wf_low": float(diff["low"]),
                        "wf_high": float(diff["high"]),
                    }
                )

    return pd.DataFrame(rows)


def run_dollar_stakes_tier_b1(
    df: pd.DataFrame,
    spy_pre: pd.DataFrame,
    vix_pre: pd.Series,
    orig_idx: pd.DataFrame,
    sessions: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Build ``dollar_stakes_tier_b1.csv`` enforcing Fix #6 (T1 vs T2 & strict < 2025-11-01)."""
    stakes = np.full(len(df), np.nan, dtype=float)
    pnls = np.full(len(df), np.nan, dtype=float)
    tiers = np.full(len(df), "none", dtype=object)
    for i in np.flatnonzero(df["n_read"] > 0):
        st, pn, tr = extract_ocr_dollars(df.at[i, "text"])
        stakes[i], pnls[i], tiers[i] = st, pn, tr

    ds_all = df.copy()
    ds_all["ocr_stake"] = stakes
    ds_all["ocr_abs_pnl"] = pnls
    ds_all["stake_tier"] = tiers

    has_ocr = ds_all[ds_all["n_read"] > 0]
    ds = has_ocr[has_ocr["ocr_stake"].notna()].copy()
    rem = ds["removed_by_category"].fillna("").astype(str).str.strip()
    ds["rem_group"] = np.where(rem.isin(["", "None"]), "unremoved", np.where(rem == "moderator", "mod_removed", "other_removed"))
    ds["year"] = ds["trade_date"].dt.year
    ds["is_gain"] = (ds["flair"] == "Gain").astype(float)
    ds["log_stake"] = np.log10(ds["ocr_stake"])
    # Pure text-only ticker FE (ZERO OCR collider!)
    ds["txt_ticker"] = np.where(
        ds["ticker_source"].isin(["title", "body"]),
        ds["tickers"].map(lambda ts: ts[0] if (ts is not None and len(ts) > 0) else "NONE"),
        "NONE",
    )
    bins = [0, 1_000, 10_000, 50_000, 250_000, 50_000_001]
    labels = ["<$1k", "$1k-$10k", "$10k-$50k", "$50k-$250k", ">=$250k"]
    ds["bucket"] = pd.cut(ds["ocr_stake"], bins=bins, labels=labels, right=False)

    hi = ds[ds["stake_tier"].isin(["labeled_stake", "signed_pnl"])].copy()
    hi_u = hi[hi["rem_group"] == "unremoved"].copy()
    t1_u = ds[(ds["stake_tier"] == "labeled_stake") & (ds["rem_group"] == "unremoved")].copy()
    t2_u = ds[(ds["stake_tier"] == "signed_pnl") & (ds["rem_group"] == "unremoved")].copy()
    fb_u = ds[(ds["stake_tier"] == "fallback_clean") & (ds["rem_group"] == "unremoved")].copy()
    all_u = ds[ds["rem_group"] == "unremoved"].copy()

    rows: list[dict] = []

    # Section 1: Extraction & Spearman engagement summary
    for lbl, sub_df, share_den in [
        ("All_Extracted_T1T2FB", ds, len(has_ocr)),
        ("HighPurity_T1T2", hi, len(ds)),
        ("Tier1_LabeledStake", ds[ds["stake_tier"] == "labeled_stake"], len(ds)),
        ("Tier2_SignedPnL", ds[ds["stake_tier"] == "signed_pnl"], len(ds)),
        ("Tier3_FallbackClean", ds[ds["stake_tier"] == "fallback_clean"], len(ds)),
        ("HighPurity_T1T2_Unremoved", hi_u, len(hi)),
    ]:
        rho_sc = float(spearmanr(sub_df["log_stake"], sub_df["score"])[0])
        rho_cm = float(spearmanr(sub_df["log_stake"], sub_df["num_comments"])[0])
        rows.append(
            {
                "section": "extraction_summary",
                "subset": lbl,
                "bucket_or_item": "ALL",
                "n": int(len(sub_df)),
                "share": float(len(sub_df) / max(share_den, 1)),
                "gain_pct": float(sub_df["is_gain"].mean()),
                "median_score": float(sub_df["score"].median()),
                "mean_score": float(sub_df["score"].mean()),
                "spearman_score": rho_sc,
                "spearman_comments": rho_cm,
                "fe_beta_pp_per_10x": np.nan,
                "fe_se_pp": np.nan,
                "fe_t": np.nan,
                "forward_p_holm": np.nan,
                "reverse_p_holm": np.nan,
                "verdict": "",
                "wf_diff": np.nan,
                "wf_low": np.nan,
                "wf_high": np.nan,
            }
        )

    # Section 2: Buckets by Tier (separating HighPurity T1+T2, Tier 1, Tier 2 signed_pnl, Fallback, All)
    for sname, sub_df in [
        ("HighPurity_T1T2_Unrem", hi_u),
        ("Tier1_LabeledStake_Unrem", t1_u),
        ("Tier2_SignedPnL_Unrem", t2_u),
        ("Fallback_Clean_Unrem", fb_u),
        ("All_Tiers_Unrem", all_u),
    ]:
        for bkt, g in sub_df.groupby("bucket", observed=False):
            rows.append(
                {
                    "section": "buckets_by_tier",
                    "subset": sname,
                    "bucket_or_item": str(bkt),
                    "n": int(len(g)),
                    "share": float(len(g) / max(len(sub_df), 1)),
                    "gain_pct": float(g["is_gain"].mean()) if len(g) else np.nan,
                    "median_score": float(g["score"].median()) if len(g) else np.nan,
                    "mean_score": float(g["score"].mean()) if len(g) else np.nan,
                    "spearman_score": np.nan,
                    "spearman_comments": np.nan,
                    "fe_beta_pp_per_10x": np.nan,
                    "fe_se_pp": np.nan,
                    "fe_t": np.nan,
                    "forward_p_holm": np.nan,
                    "reverse_p_holm": np.nan,
                    "verdict": "",
                    "wf_diff": np.nan,
                    "wf_low": np.nan,
                    "wf_high": np.nan,
                }
            )

    # Section 3: Controlled P(Gain) ~ log10(stake) with exact trade_date FE + pure text-only ticker FE
    for tag, sub_df in [
        ("All_Tiers_Unrem", all_u),
        ("HighPurity_T1T2_Unrem", hi_u),
        ("Tier1_LabeledStake_Unrem", t1_u),
        ("Tier2_SignedPnL_Unrem", t2_u),
    ]:
        r_fe = ols_fe_cluster(sub_df, "is_gain", ["log_stake"], ["trade_date", "txt_ticker"], "trade_date")
        rows.append(
            {
                "section": "fe_gain_gradient",
                "subset": tag,
                "bucket_or_item": "Date_plus_PureTextTicker_FE",
                "n": int(r_fe["n"]),
                "share": np.nan,
                "gain_pct": float(sub_df["is_gain"].mean()),
                "median_score": float(sub_df["score"].median()),
                "mean_score": float(sub_df["score"].mean()),
                "spearman_score": float(spearmanr(sub_df["log_stake"], sub_df["score"])[0]),
                "spearman_comments": np.nan,
                "fe_beta_pp_per_10x": float(r_fe["beta"][0] * 100.0),
                "fe_se_pp": float(r_fe["se"][0] * 100.0),
                "fe_t": float(r_fe["t"][0]),
                "forward_p_holm": np.nan,
                "reverse_p_holm": np.nan,
                "verdict": "",
                "wf_diff": np.nan,
                "wf_low": np.nan,
                "wf_high": np.nan,
            }
        )

    # Section 4: Yearly High-Purity T1+T2 Unremoved Stability (2020..2025)
    for yr, g in hi_u.groupby("year"):
        g_lo = float(g[g["ocr_stake"] < 1_000]["is_gain"].mean())
        g_hi = float(g[g["ocr_stake"] >= 50_000]["is_gain"].mean())
        rows.append(
            {
                "section": "yearly_stability",
                "subset": "HighPurity_T1T2_Unrem",
                "bucket_or_item": str(int(yr)),
                "n": int(len(g)),
                "share": g_lo,
                "gain_pct": g_hi,
                "median_score": float(g["score"].median()),
                "mean_score": np.nan,
                "spearman_score": float(spearmanr(g["log_stake"], g["score"])[0]),
                "spearman_comments": np.nan,
                "fe_beta_pp_per_10x": float((g_hi - g_lo) * 100.0),  # >=$50k minus <$1k gap in pp
                "fe_se_pp": np.nan,
                "fe_t": np.nan,
                "forward_p_holm": np.nan,
                "reverse_p_holm": np.nan,
                "verdict": "",
                "wf_diff": np.nan,
                "wf_low": np.nan,
                "wf_high": np.nan,
            }
        )

    # Section 5: Strict Pre-Test (< 2025-11-01) SPY Dollar-Weighted & Whale Lead-Lag (500 shifts)
    mkt_dw = build_dollar_daily(ds_all[ds_all["is_market"]], sessions)
    spy_ret = np.log(spy_pre["adj_close"]).diff()
    ctrl_pre = price_controls(spy_ret)
    ctrl_pre["log_vix"] = np.log(vix_pre).reindex(spy_ret.index)
    ll_cols = {
        c: mkt_dw[c].reindex(spy_ret.index)
        for c in [
            "greed_eq_z",
            "fear_eq_z",
            "greed_dw_log_z",
            "fear_dw_log_z",
            "greed_whale10k_z",
            "fear_whale10k_z",
            "log_total_dollars_z",
            "whale10k_share_z",
        ]
    }
    vd_dw = fast_granger_verdicts(ll_cols, spy_ret, ctrl_pre, n_shifts=500, seed=SEED)
    for _, r in vd_dw.iterrows():
        rows.append(
            {
                "section": "spy_leadlag_strict",
                "subset": "SPY_PRETEST",
                "bucket_or_item": r["column"],
                "n": int(r["n"]),
                "share": np.nan,
                "gain_pct": np.nan,
                "median_score": np.nan,
                "mean_score": np.nan,
                "spearman_score": np.nan,
                "spearman_comments": np.nan,
                "fe_beta_pp_per_10x": np.nan,
                "fe_se_pp": np.nan,
                "fe_t": np.nan,
                "forward_p_holm": float(r["forward_p_holm"]),
                "reverse_p_holm": float(r["reverse_p_holm"]),
                "verdict": str(r["verdict"]),
                "wf_diff": np.nan,
                "wf_low": np.nan,
                "wf_high": np.nan,
            }
        )

    # Section 6: Strict Pre-Test (< 2025-11-01, n=1,115, max_d=2025-10-03) SPY WF Contrasts
    orig_mkt = orig_idx[orig_idx["scope"] == "MARKET"].set_index("trade_date").sort_index()
    pf = price_features(spy_pre, vix_pre)
    base_cols = list(pf.columns)
    design = (
        pf.join(orig_mkt[["finbert_z", "gain_share_z", "log_posts_z", "coverage_z", "greed_z", "fear_z"]], how="inner")
        .join(
            mkt_dw[["greed_dw_log_z", "fear_dw_log_z", "greed_whale10k_z", "fear_whale10k_z", "log_total_dollars_z", "whale10k_share_z"]],
            how="inner",
        )
        .dropna()
    )
    groups = {
        "tone_gain": base_cols + ["finbert_z", "gain_share_z", "log_posts_z"],
        "eq": base_cols + ["finbert_z", "gain_share_z", "log_posts_z", "coverage_z", "greed_z", "fear_z"],
        "dw_log": base_cols + ["finbert_z", "gain_share_z", "log_posts_z", "coverage_z", "greed_dw_log_z", "fear_dw_log_z"],
        "whale": base_cols
        + [
            "finbert_z",
            "gain_share_z",
            "log_posts_z",
            "coverage_z",
            "greed_whale10k_z",
            "fear_whale10k_z",
            "log_total_dollars_z",
            "whale10k_share_z",
        ],
    }
    models = {k: v for k, v in make_models(SEED).items() if k in ("logit_l2", "logit_l1")}
    for kind in ("drawdown", "rebound"):
        y_s = make_target(spy_pre["adj_close"], kind, 0.05, 20).reindex(design.index)
        fin = y_s.notna()
        fr, y_arr, d_arr = design[fin], y_s[fin].to_numpy(), design[fin].index.to_numpy()
        preds = {}
        for gn, gc in groups.items():
            Xg = fr[gc].to_numpy(dtype=float)
            for mn, mod in models.items():
                preds[(gn, mn)] = out_of_fold_scores(Xg, y_arr, mod, 252, 63, 20, dates=d_arr, seed=SEED)
        for mn in models:
            for gn in ("dw_log", "whale"):
                for base_g in ("tone_gain", "eq"):
                    diff = block_bootstrap_diff(y_arr, preds[(gn, mn)], preds[(base_g, mn)], dates=d_arr, seed=SEED)
                    rows.append(
                        {
                            "section": "spy_wf_strict",
                            "subset": f"{kind}_{mn}",
                            "bucket_or_item": f"{gn}_vs_{base_g}",
                            "n": int(diff["n"]),
                            "share": np.nan,
                            "gain_pct": np.nan,
                            "median_score": np.nan,
                            "mean_score": np.nan,
                            "spearman_score": np.nan,
                            "spearman_comments": np.nan,
                            "fe_beta_pp_per_10x": np.nan,
                            "fe_se_pp": np.nan,
                            "fe_t": np.nan,
                            "forward_p_holm": np.nan,
                            "reverse_p_holm": np.nan,
                            "verdict": "SPAN_ZERO" if (diff["low"] <= 0.0 <= diff["high"]) else "NONZERO",
                            "wf_diff": float(diff["diff"]),
                            "wf_low": float(diff["low"]),
                            "wf_high": float(diff["high"]),
                        }
                    )

    return pd.DataFrame(rows)


def apply_parser_v2_corpus(df: pd.DataFrame, symbols: set[str]) -> pd.DataFrame:
    """Apply verified Parser V2 (R1+R2+R3, excluding R4) across all pre-test posts."""
    v2_ss_dir = df["screenshot_direction"].to_numpy(dtype=object).copy()
    v2_ss_tag = np.where(df["screenshot_direction"].isin([BULL, BEAR]), "v1_orig", "none").astype(object)
    v2_tickers = [list(ts) for ts in df["tickers"]]
    for idx in np.flatnonzero((df["n_read"] > 0) & (df["screenshot_direction"] == UNKNOWN)):
        pos, tag = parse_positions_v2(df.at[idx, "text"], symbols, v2_tickers[idx], True, True, True, False)
        d = positions_direction(pos)
        if d in (BULL, BEAR, MIXED):
            v2_ss_dir[idx] = d
            v2_ss_tag[idx] = tag
            new_tks = [p.ticker for p in pos if p.ticker]
            if new_tks:
                v2_tickers[idx] = list(dict.fromkeys(v2_tickers[idx] + new_tks))

    text_src_clean = np.where(df["text_direction"].isin([BULL, BEAR]), "text", "none")
    v2_dir = np.array([combine_layers(td, ts, ss)[0] for td, ts, ss in zip(df["text_direction"], text_src_clean, v2_ss_dir)], dtype=object)
    v2_is_market = np.array([any(t in MARKET for t in ts) for ts in v2_tickers], dtype=bool)
    return pd.DataFrame(
        {
            "id": df["id"],
            "trade_date": df["trade_date"],
            "flair": df["flair"],
            "n_read": df["n_read"],
            "is_market_v1": df["is_market"],
            "is_market_v2": v2_is_market,
            "tickers_v1": df["tickers"],
            "tickers_v2": v2_tickers,
            "dir_v1": df["direction"],
            "dir_v2": v2_dir,
            "v2_ss_tag": v2_ss_tag,
        }
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pillar I & Tier B1: OCR audit, ML ceiling, Parser V2, causal denoising, and dollar stakes.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "deep_exploration")
    parser.add_argument("--skip-ml", action="store_true", help="Skip 5-family ML fit if ocr_ml_and_parser_v2.csv is already fresh.")
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading pre-test posts, OCR text, prices, and VIX (< 2025-11-01)...", flush=True)
    posts = pd.read_parquet(
        ROOT / "data/interim/posts_labeled.parquet",
        columns=[
            "id", "trade_date", "flair", "title", "selftext", "is_market", "tickers", "ticker_source",
            "direction", "direction_source", "text_direction", "screenshot_direction",
            "n_read", "image_urls", "score", "num_comments", "removed_by_category",
        ],
    )
    posts["trade_date"] = pd.to_datetime(posts["trade_date"])
    pre = posts[posts["trade_date"] < PRE_TEST_END].copy().reset_index(drop=True)
    pre["has_image"] = pre["image_urls"].map(lambda u: isinstance(u, (list, np.ndarray)) and len(u) > 0)
    pre = pre.drop(columns=["image_urls"])

    ocr = pd.read_json(ROOT / "data/interim/ocr_text.jsonl", lines=True, dtype={"id": str})[["id", "text"]]
    df = pre.merge(ocr, on="id", how="left")
    df["text"] = df["text"].fillna("")
    symbols, _ = load_symbols(ROOT / "data/raw/symbols")

    gc_s = pd.read_csv(ROOT / "data/interim/gold_check_sample.csv", dtype={"id": str})
    gc_l = pd.read_csv(ROOT / "data/interim/gold_check_labels.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    blind_df = gc_s[["id"]].merge(gc_l[["id", "label"]], on="id").merge(df, on="id", how="inner")

    # Hard-slice SPY & VIX strictly < 2025-11-01 BEFORE any target/control computation!
    prices_dir = ROOT / "data/raw/prices"
    spy_pre = pd.read_csv(prices_dir / "SPY.csv", parse_dates=["date"], index_col="date").sort_index()
    spy_pre = spy_pre[spy_pre.index < PRE_TEST_END].copy()
    vix_pre = pd.read_csv(prices_dir / "^VIX.csv", parse_dates=["date"], index_col="date").sort_index()["close"]
    vix_pre = vix_pre[vix_pre.index < PRE_TEST_END].copy()
    orig_idx = pd.read_parquet(ROOT / "data/processed/index_daily.parquet")
    orig_idx["trade_date"] = pd.to_datetime(orig_idx["trade_date"])
    orig_idx = orig_idx[orig_idx["trade_date"] < PRE_TEST_END].copy()

    all_sessions, _ = nyse_sessions()
    sessions = all_sessions[(all_sessions >= df["trade_date"].min()) & (all_sessions < PRE_TEST_END)]

    print("[1/4] Computing OCR taxonomy & SHORT_RE audit...", flush=True)
    tax_df, _ = run_ocr_taxonomy(df, symbols)
    tax_df.to_csv(args.out_dir / "ocr_taxonomy.csv", index=False)

    if args.skip_ml:
        print("[2/4] Skipping 5-family ML (--skip-ml); applying Parser V2 across corpus...", flush=True)
        up = apply_parser_v2_corpus(df, symbols)
        ml_v2_df = pd.read_csv(args.out_dir / "ocr_ml_and_parser_v2.csv")
    else:
        print("[2/4] Computing OCR ML information ceiling & Parser V2 validation...", flush=True)
        ml_v2_df, up = run_ocr_ml_and_parser_v2(df, symbols, blind_df)
        ml_v2_df.to_csv(args.out_dir / "ocr_ml_and_parser_v2.csv", index=False)

    print("[3/4] Computing causal EB/Kalman denoising, EWMA5 contrast & clipped Panel-8...", flush=True)
    denoise_df = run_denoising_comparison(up, spy_pre, vix_pre, prices_dir, orig_idx, sessions)
    denoise_df.to_csv(args.out_dir / "denoising_comparison.csv", index=False)

    print("[4/4] Computing high-purity Tier B1 dollar-stake & strict pre-test whale audit...", flush=True)
    stakes_df = run_dollar_stakes_tier_b1(df, spy_pre, vix_pre, orig_idx, sessions)
    stakes_df.to_csv(args.out_dir / "dollar_stakes_tier_b1.csv", index=False)

    print(
        f"Done! Wrote 4 CSVs to {args.out_dir}: "
        f"ocr_taxonomy ({len(tax_df)}), ocr_ml_and_parser_v2 ({len(ml_v2_df)}), "
        f"denoising_comparison ({len(denoise_df)}), dollar_stakes_tier_b1 ({len(stakes_df)}).",
        flush=True,
    )


if __name__ == "__main__":
    main()
