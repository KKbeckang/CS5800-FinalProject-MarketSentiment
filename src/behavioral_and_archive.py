#!/usr/bin/env python3
"""Production analysis for Behavioral Mechanisms, Archive Forensics, and Global Multiplicity.

Strictly pre-test (< 2025-11-01): every post, price series, and VIX observation is hard-sliced
strictly before 2025-11-01 BEFORE computing any forward return, volatility window, or event target.

Reads ONLY from committed repository inputs (`data/interim/`, `data/raw/`) and writes 5 clean
aggregated CSVs (zero raw post text, zero usernames) to `results/deep_exploration/`:
  1. transmission_inversion.csv       -- 48-stock self-enhancement vs SPY options put-bragging inversion
  2. options_0dte_and_clock.csv       -- Options dominance (93.6%), 0DTE surge + CBOE break, sub-daily clock
  3. reporting_delay_clean.csv        -- "Brag Fast, Confess Slow" with adversarial UI/DTE controls & validation
  4. archive_forensics_and_removed.csv-- Jul-Aug 2023 break, pure text-ticker FE loss self-censorship,
                                         ex-post look-ahead null (0/48), and removed-post robustness
  5. global_multiplicity_ledger.csv   -- Unified 7,242-hypothesis multiplicity ledger across all 4 tracks

Example
-------
    python src/behavioral_and_archive.py
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import time
from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LogisticRegression
from statsmodels.stats.multitest import multipletests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from build_index import build_scope  # noqa: E402
from extract_tickers import load_symbols, nyse_sessions  # noqa: E402
from label_direction import (  # noqa: E402
    CALL_RE,
    LONG_RE,
    LONG_SYMBOL_RE,
    PUT_RE,
    SHORT_RE,
    SYMBOL_THEN_OPTION,
    UNREMOVED,
)
from lead_lag import (  # noqa: E402
    LAG_ORDERS,
    classify,
    column_families,
    distinct_shifts,
    forward_test,
    price_controls,
    reverse_test,
)
from parse_screenshots import CALL, MONTHS, OCC_RE, PUT, SHARES, parse_positions  # noqa: E402
from train_models import (  # noqa: E402
    CONTRASTS,
    TARGETS,
    feature_groups,
    make_target,
    out_of_fold_scores,
    price_features,
)

PRE_END = pd.Timestamp("2025-11-01")
START_DATE = pd.Timestamp("2019-10-01")
ET = ZoneInfo("America/New_York")

# ---------------------------------------------------------------------------
# Deterministic Regex Patterns (Options, DTE, Broker UI, Chart Windows)
# ---------------------------------------------------------------------------

TEXT_OPT_EXTRA_RE = re.compile(
    r"\b(?:0\s*dte|1\s*dte|\d+dte|options?|leaps?|fd[s]?|weekl(?:y|ies)|"
    r"iron\s+condor|straddle|strangle|spreads?|contracts?)\b",
    re.I,
)
TEXT_SHARES_EXPLICIT_RE = re.compile(
    r"\b(?:shares?|common\s+stock|equity\s+position|holding\s+\d+\s+shares?)\b",
    re.I,
)
TEXT_0DTE_MENTION_RE = re.compile(r"\b0\s*-?\s*dte\b|\bsame[\s-]day\b", re.I)

OPT_LINE_RE = re.compile(r"\b(calls?|puts?)\b|^[CP]\s+100\b|\$\d+(?:\.\d+)?\s*[CP]\b", re.I)
MDY_SLASH_RE = re.compile(r"(?<![\d/])(\d{1,2})/(\d{1,2})(?:/(20\d\d|\d{2}))?(?![\d/])")
MON_DAY_YR_RE = re.compile(
    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(\d{1,2})(?:,?\s+'?(20\d\d|\d{2}))?\b",
    re.I,
)
DAY_MON_YR_RE = re.compile(
    r"\b(\d{1,2})\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+'?(20\d\d|\d{2})\b",
    re.I,
)

MULTI_PERIOD_RE = re.compile(
    r"\b(?:all\s*time|past\s+year|1\s*y(?:ear)?|ytd|year\s+to\s+date|3\s*m(?:onths?)?|"
    r"1\s*m(?:onth)?|past\s+month|past\s+3\s+months|realized\s+gain|tax\s+lot|"
    r"statement|history|activity)\b",
    re.I,
)
TODAY_UI_RE = re.compile(r"\b(?:today'?s\s+return|day'?s\s+p&l|p/l\s+day|daily\s+p&l|1\s*d\b)\b", re.I)

RH_RE = re.compile(r"buying\s+power|robinhood|today'?s\s+return|total\s+return|your\s+position|average\s+cost", re.I)
WB_RE = re.compile(r"webull|open\s+p&l|day'?s\s+p&l|mkt\s+val|net\s+account", re.I)
FID_RE = re.compile(r"fidelity|total\s+gain/loss|cost\s+basis\s+total", re.I)
SCHW_RE = re.compile(r"schwab|thinkorswim|td\s+ameritrade|p/l\s+open|p/l\s+day|p/l\s+ytd", re.I)
IBKR_RE = re.compile(r"interactive\s+brokers|ibkr|unrealized\s+p&l|daily\s+p&l", re.I)
OCR_OPT_RE = re.compile(r"\b(?:calls?|puts?)\b|\b[A-Z]{1,5}\d{6}[CP]\d{8}\b|\$\d+(?:\.\d+)?\s*[CP]\b", re.I)
OCR_SHR_RE = re.compile(r"\bshares?\b|average\s+cost|avg\s+cost", re.I)


# ---------------------------------------------------------------------------
# Pure Exported Helper Functions (Unit-Testable Offline on Synthetic Data)
# ---------------------------------------------------------------------------

def demean_fe(
    df: pd.DataFrame,
    cols: list[str],
    fe_cols: list[str],
    tol: float = 1e-8,
    max_iter: int = 50,
) -> pd.DataFrame:
    """Alternating projections (within-transformation) for 1-way or 2-way fixed effects."""
    arr = df[cols].to_numpy(dtype=float, copy=True)
    codes_and_cnts = []
    for fc in fe_cols:
        codes, _ = pd.factorize(df[fc], sort=False)
        cnts = np.bincount(codes).astype(float)
        codes_and_cnts.append((codes, cnts))

    n_cols = arr.shape[1]
    if len(codes_and_cnts) == 1:
        codes, cnts = codes_and_cnts[0]
        for j in range(n_cols):
            arr[:, j] -= (np.bincount(codes, weights=arr[:, j]) / cnts)[codes]
        return pd.DataFrame(arr, index=df.index, columns=cols)

    for _ in range(max_iter):
        prev = arr.copy()
        for codes, cnts in codes_and_cnts:
            for j in range(n_cols):
                arr[:, j] -= (np.bincount(codes, weights=arr[:, j]) / cnts)[codes]
        if np.max(np.abs(arr - prev)) < tol:
            break
    return pd.DataFrame(arr, index=df.index, columns=cols)


def cluster_vcov(X: np.ndarray, resid: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    """One-way Liang-Zeger cluster-robust covariance matrix with finite-sample scaling."""
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    scores = X * resid[:, None]
    _, inv = np.unique(clusters, return_inverse=True)
    G = int(inv.max()) + 1
    S = np.zeros((G, k))
    np.add.at(S, inv, scores)
    adj = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
    return adj * (XtX_inv @ (S.T @ S) @ XtX_inv)


def ols_fe_cluster(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    fe_cols: list[str],
    c1_col: str,
    c2_col: str | None = None,
) -> dict:
    """OLS with 1-way or 2-way FE and 1-way or Cameron-Gelbach-Miller 2-way clustered SEs."""
    needed = list(dict.fromkeys([y_col] + x_cols + fe_cols + [c1_col] + ([c2_col] if c2_col else [])))
    sub = df[needed].dropna().copy()
    if len(sub) < len(x_cols) + 2:
        nan_arr = np.full(len(x_cols), np.nan)
        return {
            "n": int(len(sub)),
            "beta": nan_arr,
            "se": nan_arr,
            "t": nan_arr,
            "p": nan_arr,
            "V": np.full((len(x_cols), len(x_cols)), np.nan),
            "cols": list(x_cols),
        }
    W = demean_fe(sub, [y_col] + x_cols, fe_cols)
    y = W[y_col].to_numpy()
    X = W[x_cols].to_numpy()
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta

    c1 = pd.factorize(sub[c1_col])[0]
    V = cluster_vcov(X, resid, c1)
    if c2_col is not None:
        c2 = pd.factorize(sub[c2_col])[0]
        c12 = c1 * (int(c2.max()) + 1) + c2
        V2 = cluster_vcov(X, resid, c2)
        V12 = cluster_vcov(X, resid, c12)
        V_tw = V + V2 - V12
        diag = np.maximum(np.diag(V_tw), np.maximum(np.diag(V), np.diag(V2)))
        V_use = V_tw.copy()
        np.fill_diagonal(V_use, diag)
    else:
        V_use = V

    se = np.sqrt(np.maximum(np.diag(V_use), 1e-18))
    t = beta / se
    p = 2.0 * stats.norm.sf(np.abs(t))
    return {"n": int(len(sub)), "beta": beta, "se": se, "t": t, "p": p, "V": V_use, "cols": list(x_cols)}


def _safe_date(y: int, m: int, d: int) -> date | None:
    try:
        if y < 100:
            y += 2000
        if 2019 <= y <= 2030:
            return date(y, m, d)
    except ValueError:
        pass
    return None


def extract_option_expiry_dte(ocr_text: str, post_date: date) -> int | None:
    """Extract nearest plausible option expiry date from OCR text and return DTE = (expiry - post_date).days."""
    if not ocr_text:
        return None
    expiries: list[date] = []
    for m in OCC_RE.finditer(ocr_text):
        yymmdd = m.group(2)
        dt = _safe_date(int(yymmdd[:2]), int(yymmdd[2:4]), int(yymmdd[4:6]))
        if dt:
            expiries.append(dt)
    if not expiries:
        lines = [ln.strip() for ln in ocr_text.splitlines() if ln.strip()]
        for ln in lines:
            if not OPT_LINE_RE.search(ln):
                continue
            for dm in DAY_MON_YR_RE.finditer(ln):
                dt = _safe_date(int(dm.group(3)), MONTHS[dm.group(2)[:3].lower()], int(dm.group(1)))
                if dt:
                    expiries.append(dt)
            for md in MON_DAY_YR_RE.finditer(ln):
                yr = int(md.group(3)) if md.group(3) else post_date.year
                dt = _safe_date(yr, MONTHS[md.group(1)[:3].lower()], int(md.group(2)))
                if dt:
                    if not md.group(3) and (post_date - dt).days > 180:
                        dt = _safe_date(yr + 1, MONTHS[md.group(1)[:3].lower()], int(md.group(2)))
                    if dt:
                        expiries.append(dt)
            for sl in MDY_SLASH_RE.finditer(ln):
                m_num, d_num = int(sl.group(1)), int(sl.group(2))
                if not (1 <= m_num <= 12 and 1 <= d_num <= 31):
                    continue
                yr = int(sl.group(3)) if sl.group(3) else post_date.year
                dt = _safe_date(yr, m_num, d_num)
                if dt:
                    if not sl.group(3) and (post_date - dt).days > 180:
                        dt = _safe_date(yr + 1, m_num, d_num)
                    if dt:
                        expiries.append(dt)
    plausible = [(e - post_date).days for e in expiries if -30 <= (e - post_date).days <= 1100]
    if not plausible:
        return None
    nonneg = [d for d in plausible if d >= 0]
    return min(nonneg) if nonneg else max(plausible)


def classify_image_host(urls) -> str:
    """Classify the primary image host of a post's image URL list."""
    if urls is None or len(urls) == 0:
        return "none"
    u = str(urls[0])
    if "i.redd.it" in u:
        return "i.redd.it"
    if "preview.redd.it" in u:
        return "preview.redd.it"
    if "imgur" in u:
        return "imgur"
    return "other"


def extract_pure_text_ticker(ticker_source: str | None, tickers) -> str:
    """Return the primary ticker ONLY if extracted from post title or body (NEVER OCR).

    Conditioning on OCR-derived tickers (`ticker_source == 'none'`) creates a collider trap
    whenever OCR missingness is the dependent variable.
    """
    if ticker_source in ("title", "body") and tickers is not None and len(tickers) > 0:
        return str(tickers[0])
    return "NO_TEXT_TICKER"


def classify_text_instrument(title: str | None, body: str | None) -> tuple[bool, bool, bool]:
    """Return (has_opt_text, has_shares_explicit, has_long_short_only) from title + non-removed body."""
    t = title or ""
    b = "" if UNREMOVED.match(body or "") else (body or "")
    comb = t + "\n" + b
    has_opt = bool(CALL_RE.search(comb) or PUT_RE.search(comb) or TEXT_OPT_EXTRA_RE.search(comb))
    if not has_opt:
        for m in SYMBOL_THEN_OPTION.finditer(comb):
            if m.group(0).split()[0].isupper():
                has_opt = True
                break
    has_shr = bool(TEXT_SHARES_EXPLICIT_RE.search(comb))
    has_ls = bool(LONG_RE.search(comb) or LONG_SYMBOL_RE.search(comb) or SHORT_RE.search(comb))
    return has_opt, has_shr, has_ls


def classify_rem_group(removed_by_category: pd.Series) -> pd.Series:
    """Map raw Reddit `removed_by_category` into 4 mutually exclusive archival groups."""
    rem = removed_by_category.fillna("unremoved")
    return pd.Series(
        np.where(
            rem == "unremoved",
            "unremoved",
            np.where(
                rem.isin(["deleted", "author"]),
                "author_deleted",
                np.where(rem.isin(["moderator", "automod_filtered"]), "mod_removed", "other_removed"),
            ),
        ),
        index=removed_by_category.index,
    )


def classify_session_bucket(et_dow: int, et_time_float: float) -> str:
    """Assign US/Eastern posting timestamp to one of 7 market session buckets."""
    if et_dow >= 5:
        return "weekend"
    if 4.0 <= et_time_float < 9.5:
        return "premarket_0400_0930"
    if 9.5 <= et_time_float < 11.0:
        return "open_0930_1100"
    if 11.0 <= et_time_float < 15.0:
        return "midday_1100_1500"
    if 15.0 <= et_time_float < 16.0:
        return "power_hr_1500_1600"
    if 16.0 <= et_time_float < 18.0:
        return "postclose_1600_1800"
    return "evening_overnight_1800_0400"


# ---------------------------------------------------------------------------
# Single-Pass Data & OCR Loading (Strictly Hard-Sliced < 2025-11-01)
# ---------------------------------------------------------------------------

def load_pretest_data(repo: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, dict[str, pd.DataFrame]]:
    """Load pre-test posts, SPY, VIX, and 48 single-stock price panels strictly < 2025-11-01."""
    df = pd.read_parquet(repo / "data/interim/posts_labeled.parquet")
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df[df["trade_date"] < PRE_END].copy()
    df["year"] = df["trade_date"].dt.year
    df["ym"] = df["trade_date"].dt.to_period("M").astype(str)
    df["rem_group"] = classify_rem_group(df["removed_by_category"])
    df["is_loss"] = (df["flair"] == "Loss").astype(float)
    df["is_gain"] = (df["flair"] == "Gain").astype(float)
    df["is_deleted"] = (df["rem_group"] == "author_deleted").astype(float)
    df["is_mod"] = (df["rem_group"] == "mod_removed").astype(float)
    df["is_other"] = (df["rem_group"] == "other_removed").astype(float)
    df["has_image"] = df["image_urls"].map(lambda x: len(x) > 0 if x is not None else False)
    df["n_urls"] = df["image_urls"].map(lambda x: len(x) if x is not None else 0)
    df["is_gallery"] = (df["n_urls"] > 1).astype(float)
    df["ocr_missing"] = (df["has_image"] & (df["n_read"] == 0)).astype(float)
    df["title_len"] = df["title"].fillna("").str.len().astype(float)
    df["host"] = df["image_urls"].map(classify_image_host)
    df["main_ticker"] = df["tickers"].map(lambda ts: ts[0] if (ts is not None and len(ts) > 0) else "NONE")
    df["pure_text_ticker"] = [
        extract_pure_text_ticker(src, ts) for src, ts in zip(df["ticker_source"], df["tickers"])
    ]
    df["quad"] = np.where(
        df["direction"].isin(["bull", "bear"]),
        df["direction"] + "_" + df["flair"].str.lower(),
        "unknown_" + df["flair"].str.lower(),
    )

    dt_et = pd.to_datetime(df["created_utc"], unit="s", utc=True).dt.tz_convert(ET)
    df["post_date_et"] = dt_et.dt.date
    df["et_hour"] = dt_et.dt.hour
    df["et_time_float"] = dt_et.dt.hour + dt_et.dt.minute / 60.0
    df["et_dow"] = dt_et.dt.day_of_week
    df["is_weekend"] = df["et_dow"] >= 5
    df["is_intraday"] = (~df["is_weekend"]) & (df["et_time_float"] >= 9.5) & (df["et_time_float"] < 16.0)
    df["session"] = [classify_session_bucket(d, t) for d, t in zip(df["et_dow"], df["et_time_float"])]

    # Load prices & VIX strictly < PRE_END BEFORE computing any forward returns/targets
    prices_dir = repo / "data/raw/prices"
    vix_raw = pd.read_csv(prices_dir / "^VIX.csv", parse_dates=["date"]).sort_values("date")
    vix_raw = vix_raw[vix_raw["date"] < PRE_END].set_index("date")
    vix = vix_raw["close"].copy()

    spy = pd.read_csv(prices_dir / "SPY.csv", parse_dates=["date"]).sort_values("date")
    spy = spy[spy["date"] < PRE_END].set_index("date")
    spy["ret"] = np.log(spy["adj_close"]).diff()
    adj_ratio = spy["adj_close"] / spy["close"]
    spy["adj_open"] = spy["open"] * adj_ratio
    spy["ret_overnight"] = np.log(spy["adj_open"] / spy["adj_close"].shift(1))
    spy["ret_intraday"] = np.log(spy["adj_close"] / spy["adj_open"])
    spy["vol20"] = spy["ret"].shift(1).rolling(20).std()
    spy["z_ret"] = spy["ret"] / spy["vol20"]
    spy["log_vix"] = np.log(vix).reindex(spy.index)

    stock_panels: dict[str, pd.DataFrame] = {}
    for p in sorted(glob.glob(str(prices_dir / "*.csv"))):
        sym = Path(p).stem
        if sym in ("^VIX", "SPY", "QQQ"):
            continue
        sp = pd.read_csv(p, parse_dates=["date"]).sort_values("date")
        sp = sp[sp["date"] < PRE_END].set_index("date")
        sp["ret"] = np.log(sp["adj_close"]).diff()
        stock_panels[sym] = sp

    return df, spy, vix, stock_panels


def scan_ocr_once(df: pd.DataFrame, repo: Path) -> pd.DataFrame:
    """Single pass over ocr_text.jsonl extracting instrument, DTE, broker, and chart-window flags."""
    symbols, _ = load_symbols(repo / "data/raw/symbols")
    pre_dates = dict(zip(df["id"], df["post_date_et"]))
    mkt_ids = set(df.loc[df["is_market"], "id"])
    del_ids = set(df.loc[df["post_delay_days"].notna(), "id"])

    ocr_inst: dict[str, str] = {}
    ocr_dte_opt: dict[str, int] = {}
    ocr_dte_any: dict[str, int] = {}
    ocr_has_occ: dict[str, bool] = {}
    broker_map: dict[str, str] = {}
    ocr_has_opt_map: dict[str, bool] = {}
    ocr_has_shr_map: dict[str, bool] = {}
    multi_chart_map: dict[str, bool] = {}
    today_ui_map: dict[str, bool] = {}
    expired_opt_map: dict[str, bool] = {}
    wk_0_7_map: dict[str, bool] = {}

    with open(repo / "data/interim/ocr_text.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            pid = obj["id"]
            if pid not in pre_dates:
                continue
            txt = obj.get("text") or ""
            pdate = pre_dates[pid]

            is_del = pid in del_ids
            is_mkt = pid in mkt_ids

            if txt:
                pos = parse_positions(txt, symbols)
                kinds = {p.kind for p in pos}
                has_opt = bool(kinds & {CALL, PUT})
                has_shr = SHARES in kinds
                if has_opt and has_shr:
                    ocr_inst[pid] = "both"
                elif has_opt:
                    ocr_inst[pid] = "options"
                elif has_shr:
                    ocr_inst[pid] = "shares"
                elif OCR_SHR_RE.search(txt) and not re.search(r"\bcalls?\b|\bputs?\b", txt, re.I):
                    ocr_inst[pid] = "shares_ui_only"

                need_dte = has_opt or is_mkt or is_del
                dte = extract_option_expiry_dte(txt, pdate) if need_dte else None
                if has_opt and dte is not None:
                    ocr_dte_opt[pid] = dte
                if dte is not None:
                    ocr_dte_any[pid] = dte
                if is_mkt:
                    ocr_has_occ[pid] = bool(OCC_RE.search(txt))

                if is_del:
                    if RH_RE.search(txt):
                        broker = "robinhood"
                    elif WB_RE.search(txt):
                        broker = "webull"
                    elif SCHW_RE.search(txt):
                        broker = "schwab_tos"
                    elif FID_RE.search(txt):
                        broker = "fidelity"
                    elif IBKR_RE.search(txt):
                        broker = "ibkr"
                    else:
                        broker = "other"
                    broker_map[pid] = broker
                    ocr_has_opt_map[pid] = bool(OCR_OPT_RE.search(txt))
                    ocr_has_shr_map[pid] = bool(OCR_SHR_RE.search(txt))
                    multi_chart_map[pid] = bool(MULTI_PERIOD_RE.search(txt))
                    today_ui_map[pid] = bool(TODAY_UI_RE.search(txt))
                    expired_opt_map[pid] = dte is not None and dte < 0
                    wk_0_7_map[pid] = dte is not None and 0 <= dte <= 7
            elif is_del:
                broker_map[pid] = "other"
                ocr_has_opt_map[pid] = False
                ocr_has_shr_map[pid] = False
                multi_chart_map[pid] = False
                today_ui_map[pid] = False
                expired_opt_map[pid] = False
                wk_0_7_map[pid] = False

    out = df.copy()
    out["ocr_inst"] = out["id"].map(ocr_inst).fillna("none")
    out["ocr_dte_opt"] = out["id"].map(ocr_dte_opt)
    out["ocr_dte_any"] = out["id"].map(ocr_dte_any)
    out["ocr_has_occ"] = out["id"].map(ocr_has_occ).fillna(False).astype(bool)
    out["broker"] = out["id"].map(broker_map).fillna("other")
    out["ocr_has_opt"] = out["id"].map(ocr_has_opt_map).fillna(False).astype(bool)
    out["ocr_has_shr"] = out["id"].map(ocr_has_shr_map).fillna(False).astype(bool)
    out["is_multi_chart"] = out["id"].map(multi_chart_map).fillna(False).astype(bool)
    out["is_today_ui"] = out["id"].map(today_ui_map).fillna(False).astype(bool)
    out["has_expired_opt"] = out["id"].map(expired_opt_map).fillna(False).astype(bool)
    out["is_0dte_wk"] = out["id"].map(wk_0_7_map).fillna(False).astype(bool)

    # Combine OCR + text instrument layers deterministically
    insts: list[str] = []
    for oi, title, body in zip(out["ocr_inst"], out["title"], out["selftext"]):
        if oi in ("options", "shares", "both"):
            insts.append(oi)
            continue
        ho, hs, hls = classify_text_instrument(title, body)
        if ho and hs:
            insts.append("both")
        elif ho:
            insts.append("options")
        elif hs:
            insts.append("shares")
        elif oi == "shares_ui_only":
            insts.append("shares_ui_only")
        elif hls:
            insts.append("equity_long_short_unspec")
        else:
            insts.append("unclassified")
    out["inst"] = insts
    out["inst_clean"] = np.where(
        out["inst"] == "options",
        "options",
        np.where(out["inst"].isin(["shares", "shares_ui_only", "equity_long_short_unspec"]), "shares_equity", out["inst"]),
    )
    return out


def _build_daily_quad_counts(sub_df: pd.DataFrame, idx: pd.DatetimeIndex) -> pd.DataFrame:
    ct = pd.crosstab(sub_df["trade_date"], sub_df["quad"]).reindex(index=idx, fill_value=0)
    for c in ["bull_gain", "bull_loss", "bear_gain", "bear_loss", "unknown_gain", "unknown_loss"]:
        if c not in ct.columns:
            ct[c] = 0
    ct["gain"] = ct["bull_gain"] + ct["bear_gain"] + ct["unknown_gain"]
    ct["loss"] = ct["bull_loss"] + ct["bear_loss"] + ct["unknown_loss"]
    ct["total"] = ct["gain"] + ct["loss"]
    ct["fear_cnt"] = ct["bull_loss"] + ct["bear_gain"]
    ct["known"] = ct["bull_gain"] + ct["bull_loss"] + ct["bear_gain"] + ct["bear_loss"]
    ct["gain_share"] = (ct["gain"] + 0.5) / (ct["total"] + 1.0)
    ct["greed_share"] = (ct["bull_gain"] + 0.5) / (ct["known"] + 2.0)
    ct["fear_share"] = (ct["fear_cnt"] + 1.0) / (ct["known"] + 2.0)
    for col in ["total", "gain", "loss", "bull_gain", "bull_loss", "bear_gain", "bear_loss", "fear_cnt"]:
        ct[f"log_{col}"] = np.log1p(ct[col])
    return ct


# ---------------------------------------------------------------------------
# Deliverable 1: transmission_inversion.csv
# ---------------------------------------------------------------------------

def run_transmission_inversion(
    df: pd.DataFrame,
    spy: pd.DataFrame,
    stock_panels: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Compute 48-stock self-enhancement vs SPY options put-bragging inversion & equal-|ret| buckets."""
    rows: list[dict] = []
    spy20 = spy[spy.index >= "2020-01-02"].copy()
    mkt_ct = _build_daily_quad_counts(df[df["is_market"]], spy20.index)

    # --- PART A: 48-Stock Panel Classic Self-Enhancement ---
    ss_set = set(stock_panels.keys())
    recs = [
        (t, td, q)
        for td, q, ts in zip(df["trade_date"], df["quad"], df["tickers"])
        if ts is not None
        for t in ts
        if t in ss_set
    ]
    ss_ct = pd.DataFrame(recs, columns=["ticker", "trade_date", "quad"]).groupby(
        ["ticker", "trade_date", "quad"]
    ).size().unstack(fill_value=0)
    for c in ["bull_gain", "bull_loss", "bear_gain", "bear_loss", "unknown_gain", "unknown_loss"]:
        if c not in ss_ct.columns:
            ss_ct[c] = 0
    ss_ct["gain"] = ss_ct["bull_gain"] + ss_ct["bear_gain"] + ss_ct["unknown_gain"]
    ss_ct["loss"] = ss_ct["bull_loss"] + ss_ct["bear_loss"] + ss_ct["unknown_loss"]
    ss_ct["total"] = ss_ct["gain"] + ss_ct["loss"]
    ss_ct["fear_cnt"] = ss_ct["bull_loss"] + ss_ct["bear_gain"]

    panel_parts = []
    for sym, sp in sorted(stock_panels.items()):
        r = sp["ret"]
        ex_r = r - spy20["ret"].reindex(sp.index)
        vol20 = ex_r.shift(1).rolling(20).std()
        z_ex = (ex_r / vol20).clip(-8.0, 8.0)
        sub_p = pd.DataFrame(
            {"ticker": sym, "trade_date": sp.index, "z_ex": z_ex.to_numpy(), "vol20": vol20.to_numpy()}
        )
        sub_p = sub_p[sub_p["trade_date"] >= "2020-01-02"].copy()
        sub_p["zp0"] = sub_p["z_ex"].clip(lower=0.0)
        sub_p["zn0"] = (-sub_p["z_ex"]).clip(lower=0.0)
        sub_p["zp1"] = sub_p["zp0"].shift(1)
        sub_p["zn1"] = sub_p["zn0"].shift(1)
        sub_p["zp2"] = sub_p["zp0"].shift(2)
        sub_p["zn2"] = sub_p["zn0"].shift(2)
        if sym in ss_ct.index.get_level_values(0):
            cnts = ss_ct.loc[sym].reindex(sub_p["trade_date"], fill_value=0).reset_index()
            sub_p = sub_p.merge(cnts, on="trade_date", how="left")
        else:
            for c in ["total", "gain", "loss", "bull_gain", "bull_loss", "bear_gain", "bear_loss", "fear_cnt"]:
                sub_p[c] = 0
        for col in ["total", "gain", "loss", "bull_gain", "bull_loss", "bear_gain", "bear_loss", "fear_cnt"]:
            sub_p[f"log_{col}"] = np.log1p(sub_p[col])
            sub_p[f"log_{col}_lag1"] = sub_p[f"log_{col}"].shift(1)
        panel_parts.append(sub_p)
    panel = pd.concat(panel_parts, ignore_index=True)
    panel["year"] = panel["trade_date"].dt.year
    panel["ym"] = panel["trade_date"].dt.to_period("M").astype(str)

    pan_regimes = [
        ("Full_2020_2025", panel),
        ("Excl_GME_2021Q1", panel[~((panel["trade_date"] >= "2021-01-01") & (panel["trade_date"] < "2021-03-01"))]),
        ("BullMeme_2020_2021", panel[panel["year"].isin([2020, 2021])]),
        ("Bear_2022", panel[panel["year"] == 2022]),
        ("Bull_2023_2025", panel[panel["year"].isin([2023, 2024, 2025])]),
    ]
    for reg_name, pdf in pan_regimes:
        for y_col in ["log_total", "log_gain", "log_loss", "log_bull_gain", "log_bull_loss", "log_bear_gain", "log_fear_cnt"]:
            xcols = ["zp0", "zn0", "zp1", "zn1", "zp2", "zn2", f"{y_col}_lag1", "vol20"]
            res = ols_fe_cluster(pdf, y_col, xcols, ["ticker", "trade_date"], "ticker", "ym")
            b, V = res["beta"], res["V"]
            p01 = float(b[0] + b[2])
            n01 = float(b[1] + b[3])
            c_d = np.array([1.0, -1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0])
            cp = np.array([1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            cn = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
            se_d = float(np.sqrt(max(c_d @ V @ c_d, 1e-18)))
            diff = p01 - n01
            rows.append({
                "part": "part_a_panel48",
                "scope": "PANEL_48_STOCKS",
                "regime": reg_name,
                "spec": "Stock+Date_FE_2wayCluster_exRet_clip8SD",
                "outcome": y_col,
                "n": res["n"],
                "b_pos_k0": float(b[0]),
                "b_pos_k1": float(b[2]),
                "b_pos_01": p01,
                "se_pos_01": float(np.sqrt(max(cp @ V @ cp, 1e-18))),
                "b_neg_k0": float(b[1]),
                "b_neg_k1": float(b[3]),
                "b_neg_01": n01,
                "se_neg_01": float(np.sqrt(max(cn @ V @ cn, 1e-18))),
                "diff_pos_minus_neg_01": diff,
                "se_diff_01": se_d,
                "p_diff_01": float(2.0 * stats.norm.sf(abs(diff / se_d))),
                "ratio_pos_to_neg": p01 / n01 if abs(n01) > 1e-9 else np.nan,
            })

    # Direct paired self-enhancement contrast on 48-stock panel: log_bull_gain(+1SD) vs log_bull_loss(-1SD)
    for reg_name, pdf in pan_regimes[:2]:
        sub = pdf[
            ["ticker", "trade_date", "ym", "log_bull_gain", "log_bull_loss",
             "log_bull_gain_lag1", "log_bull_loss_lag1", "zp0", "zn0", "zp1", "zn1", "zp2", "zn2", "vol20"]
        ].dropna().copy()
        W = demean_fe(
            sub,
            ["log_bull_gain", "log_bull_loss", "log_bull_gain_lag1", "log_bull_loss_lag1",
             "zp0", "zn0", "zp1", "zn1", "zp2", "zn2", "vol20"],
            ["ticker", "trade_date"],
        )
        X1 = W[["zp0", "zn0", "zp1", "zn1", "zp2", "zn2", "log_bull_gain_lag1", "vol20"]].to_numpy()
        X2 = W[["zp0", "zn0", "zp1", "zn1", "zp2", "zn2", "log_bull_loss_lag1", "vol20"]].to_numpy()
        y1, y2 = W["log_bull_gain"].to_numpy(), W["log_bull_loss"].to_numpy()
        b1 = np.linalg.lstsq(X1, y1, rcond=None)[0]
        b2 = np.linalg.lstsq(X2, y2, rcond=None)[0]
        r1, r2 = y1 - X1 @ b1, y2 - X2 @ b2
        eff_bg = float(b1[0] + b1[2])
        eff_bl = float(b2[1] + b2[3])
        c1_v = np.array([1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        c2_v = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        psi = (X1 @ (np.linalg.pinv(X1.T @ X1) @ c1_v)) * r1 - (X2 @ (np.linalg.pinv(X2.T @ X2) @ c2_v)) * r2

        def _cl_var(cl_arr: np.ndarray) -> float:
            G = int(cl_arr.max()) + 1
            S = np.zeros(G)
            np.add.at(S, cl_arr, psi)
            return float((G / max(G - 1, 1)) * np.sum(S ** 2))

        cl1 = pd.factorize(sub["ticker"])[0]
        cl2 = pd.factorize(sub["ym"])[0]
        cl12 = cl1 * (int(cl2.max()) + 1) + cl2
        v_tw = max(_cl_var(cl1) + _cl_var(cl2) - _cl_var(cl12), _cl_var(cl1), _cl_var(cl2))
        se_tw = float(np.sqrt(max(v_tw, 1e-18)))
        diff_bg_bl = eff_bg - eff_bl
        rows.append({
            "part": "part_a_panel48_paired",
            "scope": "PANEL_48_STOCKS",
            "regime": reg_name,
            "spec": "Paired_SUR_2wayCluster_bull_gain_pos_vs_bull_loss_neg",
            "outcome": "log_bull_gain_pos_vs_log_bull_loss_neg",
            "n": int(len(sub)),
            "b_pos_01": eff_bg,
            "b_neg_01": eff_bl,
            "diff_pos_minus_neg_01": diff_bg_bl,
            "se_diff_01": se_tw,
            "p_diff_01": float(2.0 * stats.norm.sf(abs(diff_bg_bl / se_tw))),
            "ratio_pos_to_neg": eff_bg / eff_bl if abs(eff_bl) > 1e-9 else np.nan,
        })

    # --- PART B: MARKET_SPY Put-Bragging Inversion (Winsorized Robustness + Yearly + Cross-Outcome) ---
    no_extreme_mask = ~(
        ((spy20.index >= "2020-02-20") & (spy20.index <= "2020-04-15"))
        | ((spy20.index >= "2021-01-01") & (spy20.index <= "2021-03-01"))
        | ((spy20.index >= "2025-04-01") & (spy20.index <= "2025-04-20"))
    )
    no_apr25_mask = ~((spy20.index >= "2025-04-01") & (spy20.index <= "2025-04-20"))

    rob_specs = [
        ("Full_winsor3.5SD", spy20["z_ret"].clip(-3.5, 3.5), np.ones(len(spy20), dtype=bool)),
        ("NoCOVID_NoGME_NoApr25_winsor3.5", spy20["z_ret"].clip(-3.5, 3.5), no_extreme_mask),
        ("Post2021_2022_2025_NoApr25", spy20["z_ret"].clip(-3.5, 3.5), (spy20.index >= "2022-01-01") & no_apr25_mask),
        ("2023_2025_NoApr25", spy20["z_ret"].clip(-3.5, 3.5), (spy20.index >= "2023-01-01") & no_apr25_mask),
    ]
    for label, z_ser, mask in rob_specs:
        rp = z_ser.clip(lower=0.0)
        rn = (-z_ser).clip(lower=0.0)
        for ycol in ["log_total", "log_gain", "log_loss", "log_bull_gain", "log_bull_loss", "log_bear_gain"]:
            rdf = pd.DataFrame({
                "y": mkt_ct[ycol],
                "yl1": mkt_ct[ycol].shift(1),
                "yl2": mkt_ct[ycol].shift(2),
                "yl5": mkt_ct[ycol].shift(5),
                "rp0": rp, "rn0": rn,
                "rp1": rp.shift(1), "rn1": rn.shift(1),
                "rp2": rp.shift(2), "rn2": rn.shift(2),
                "vol20": spy20["vol20"],
                "ym": spy20.index.to_period("M").astype(str),
            })[mask].dropna()
            nc = [c for c in rdf.columns if c != "ym"]
            W = rdf[nc] - rdf.groupby("ym")[nc].transform("mean")
            X = W.drop(columns=["y"])
            fit = sm.OLS(W["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
            cov = fit.cov_params().to_numpy()
            p01 = float(fit.params["rp0"] + fit.params["rp1"])
            n01 = float(fit.params["rn0"] + fit.params["rn1"])
            cv = np.zeros(len(X.columns))
            cv[X.columns.get_loc("rp0")] = 1.0
            cv[X.columns.get_loc("rp1")] = 1.0
            cv[X.columns.get_loc("rn0")] = -1.0
            cv[X.columns.get_loc("rn1")] = -1.0
            cp = np.zeros(len(X.columns))
            cp[X.columns.get_loc("rp0")] = 1.0
            cp[X.columns.get_loc("rp1")] = 1.0
            cn = np.zeros(len(X.columns))
            cn[X.columns.get_loc("rn0")] = 1.0
            cn[X.columns.get_loc("rn1")] = 1.0
            se_d = float(np.sqrt(max(cv @ cov @ cv, 1e-18)))
            diff = p01 - n01
            rows.append({
                "part": "part_b_spy_robustness",
                "scope": "MARKET_SPY",
                "regime": label,
                "spec": "YM_FE_HAC10_lags0_2_winsor3.5SD",
                "outcome": ycol,
                "n": int(fit.nobs),
                "b_pos_k0": float(fit.params["rp0"]),
                "b_pos_k1": float(fit.params["rp1"]),
                "b_pos_01": p01,
                "se_pos_01": float(np.sqrt(max(cp @ cov @ cp, 1e-18))),
                "b_neg_k0": float(fit.params["rn0"]),
                "b_neg_k1": float(fit.params["rn1"]),
                "b_neg_01": n01,
                "se_neg_01": float(np.sqrt(max(cn @ cov @ cn, 1e-18))),
                "diff_pos_minus_neg_01": diff,
                "se_diff_01": se_d,
                "p_diff_01": float(2.0 * stats.norm.sf(abs(diff / se_d))),
                "ratio_pos_to_neg": p01 / n01 if abs(n01) > 1e-9 else np.nan,
            })

    # Year-by-year (2020..2025) + Full_2020_2025 distributed lag IRF (lags 0..5, YM FE, HAC 10)
    rp_raw = spy20["z_ret"].clip(lower=0.0)
    rn_raw = (-spy20["z_ret"]).clip(lower=0.0)
    yr_specs = [("Full_2020_2025", np.ones(len(spy20), dtype=bool))] + [
        (f"Year_{yr}", spy20.index.year == yr) for yr in [2020, 2021, 2022, 2023, 2024, 2025]
    ]
    for reg_name, rmask in yr_specs:
        for ycol in ["log_total", "log_gain", "log_loss", "log_bull_gain", "log_bull_loss", "log_bear_gain"]:
            rdf = pd.DataFrame({
                "y": mkt_ct[ycol],
                "yl1": mkt_ct[ycol].shift(1),
                "yl2": mkt_ct[ycol].shift(2),
                "yl5": mkt_ct[ycol].shift(5),
                "rp0": rp_raw, "rn0": rn_raw,
                "rp1": rp_raw.shift(1), "rn1": rn_raw.shift(1),
                "rp2": rp_raw.shift(2), "rn2": rn_raw.shift(2),
                "rp3": rp_raw.shift(3), "rn3": rn_raw.shift(3),
                "rp4": rp_raw.shift(4), "rn4": rn_raw.shift(4),
                "rp5": rp_raw.shift(5), "rn5": rn_raw.shift(5),
                "vol20": spy20["vol20"],
                "ym": spy20.index.to_period("M").astype(str),
            })[rmask].dropna()
            nc = [c for c in rdf.columns if c != "ym"]
            W = rdf[nc] - rdf.groupby("ym")[nc].transform("mean")
            X = W.drop(columns=["y"])
            fit = sm.OLS(W["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
            cov = fit.cov_params().to_numpy()
            p01 = float(fit.params["rp0"] + fit.params["rp1"])
            n01 = float(fit.params["rn0"] + fit.params["rn1"])
            cv = np.zeros(len(X.columns))
            cv[X.columns.get_loc("rp0")] = 1.0
            cv[X.columns.get_loc("rp1")] = 1.0
            cv[X.columns.get_loc("rn0")] = -1.0
            cv[X.columns.get_loc("rn1")] = -1.0
            cp = np.zeros(len(X.columns))
            cp[X.columns.get_loc("rp0")] = 1.0
            cp[X.columns.get_loc("rp1")] = 1.0
            cn = np.zeros(len(X.columns))
            cn[X.columns.get_loc("rn0")] = 1.0
            cn[X.columns.get_loc("rn1")] = 1.0
            se_d = float(np.sqrt(max(cv @ cov @ cv, 1e-18)))
            diff = p01 - n01
            rows.append({
                "part": "part_b_spy_yearly",
                "scope": "MARKET_SPY",
                "regime": reg_name,
                "spec": "YM_FE_HAC10_lags0_5_per1SD",
                "outcome": ycol,
                "n": int(fit.nobs),
                "b_pos_k0": float(fit.params["rp0"]),
                "b_pos_k1": float(fit.params["rp1"]),
                "b_pos_01": p01,
                "se_pos_01": float(np.sqrt(max(cp @ cov @ cp, 1e-18))),
                "b_neg_k0": float(fit.params["rn0"]),
                "b_neg_k1": float(fit.params["rn1"]),
                "b_neg_01": n01,
                "se_neg_01": float(np.sqrt(max(cn @ cov @ cn, 1e-18))),
                "diff_pos_minus_neg_01": diff,
                "se_diff_01": se_d,
                "p_diff_01": float(2.0 * stats.norm.sf(abs(diff / se_d))),
                "ratio_pos_to_neg": p01 / n01 if abs(n01) > 1e-9 else np.nan,
            })

    # Direct cross-outcome block-bootstrap tests on MARKET_SPY (Full_2020_2025)
    base_cross = pd.DataFrame({
        "rp0": rp_raw, "rn0": rn_raw,
        "rp1": rp_raw.shift(1), "rn1": rn_raw.shift(1),
        "rp2": rp_raw.shift(2), "rn2": rn_raw.shift(2),
        "vol20": spy20["vol20"],
        "ym": spy20.index.to_period("M").astype(str),
    })
    for ya_col, yb_col in [
        ("log_bull_gain", "log_bull_loss"),
        ("log_bull_gain", "log_bear_gain"),
        ("log_bull_gain", "log_fear_cnt"),
        ("log_gain", "log_loss"),
    ]:
        sub = base_cross.join(mkt_ct[[ya_col, yb_col]]).dropna()
        cnum = ["rp0", "rn0", "rp1", "rn1", "rp2", "rn2", "vol20", ya_col, yb_col]
        W = sub[cnum] - sub.groupby("ym")[cnum].transform("mean")
        X = W[["rp0", "rn0", "rp1", "rn1", "rp2", "rn2", "vol20"]].to_numpy()
        ya, yb = W[ya_col].to_numpy(), W[yb_col].to_numpy()
        ba = np.linalg.lstsq(X, ya, rcond=None)[0]
        bb = np.linalg.lstsq(X, yb, rcond=None)[0]
        eff_a, eff_b = float(ba[0] + ba[2]), float(bb[1] + bb[3])
        rng = np.random.default_rng(5800)
        n_obs, blk = len(X), 10
        nb = int(np.ceil(n_obs / blk))
        diffs = []
        for _ in range(500):
            starts = rng.integers(0, n_obs, size=nb)
            idx_b = (starts[:, None] + np.arange(blk)).ravel()[:n_obs] % n_obs
            Xb = X[idx_b]
            b_ab = np.linalg.lstsq(Xb, ya[idx_b], rcond=None)[0]
            b_bb = np.linalg.lstsq(Xb, yb[idx_b], rcond=None)[0]
            diffs.append((b_ab[0] + b_ab[2]) - (b_bb[1] + b_bb[3]))
        se_b = float(np.std(diffs))
        diff = eff_a - eff_b
        rows.append({
            "part": "part_b_spy_cross_outcome",
            "scope": "MARKET_SPY",
            "regime": "Full_2020_2025",
            "spec": "YM_FE_BlockBoot10d_500",
            "outcome": f"{ya_col}_pos_vs_{yb_col}_neg",
            "n": n_obs,
            "b_pos_01": eff_a,
            "b_neg_01": eff_b,
            "diff_pos_minus_neg_01": diff,
            "se_diff_01": se_b,
            "p_diff_01": float(2.0 * stats.norm.sf(abs(diff / max(se_b, 1e-18)))),
            "ratio_pos_to_neg": eff_a / eff_b if abs(eff_b) > 1e-9 else np.nan,
        })

    # --- PART C: Equal-Magnitude |ret| Buckets (Zero Equity-Skewness Artifact) ---
    sub_eq = pd.DataFrame({
        "ret": spy20["ret"],
        "bg": mkt_ct["bull_gain"] + mkt_ct["bull_gain"].shift(-1),
        "bl": mkt_ct["bull_loss"] + mkt_ct["bull_loss"].shift(-1),
        "brg": mkt_ct["bear_gain"] + mkt_ct["bear_gain"].shift(-1),
        "tot": mkt_ct["total"] + mkt_ct["total"].shift(-1),
        "gain": mkt_ct["gain"] + mkt_ct["gain"].shift(-1),
    })[no_extreme_mask].dropna()
    for lo, hi, blbl in [(0.01, 0.02, "|1%-2%|"), (0.02, 0.04, "|2%-4%|")]:
        up = sub_eq[(sub_eq["ret"] >= lo) & (sub_eq["ret"] < hi)]
        dn = sub_eq[(sub_eq["ret"] <= -lo) & (sub_eq["ret"] > -hi)]
        for side, g in [("UP", up), ("DOWN", dn)]:
            rows.append({
                "part": "part_c_equal_magnitude_buckets",
                "scope": "MARKET_SPY",
                "regime": "Excl_COVID_2021Q1_Apr25",
                "spec": "2day_t_t1_raw_counts_equal_abs_ret",
                "outcome": f"bucket_{blbl}_{side}",
                "n": int(len(g)),
                "bucket_label": blbl,
                "direction_side": side,
                "mean_ret_pct": float(g["ret"].mean() * 100.0),
                "mean_tot_2d": float(g["tot"].mean()),
                "mean_gain_2d": float(g["gain"].mean()),
                "mean_bull_gain_2d": float(g["bg"].mean()),
                "mean_bull_loss_2d": float(g["bl"].mean()),
                "mean_bear_gain_2d": float(g["brg"].mean()),
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Deliverable 2: options_0dte_and_clock.csv
# ---------------------------------------------------------------------------

def run_options_0dte_and_clock(df: pd.DataFrame, spy: pd.DataFrame) -> pd.DataFrame:
    """Compute options dominance, 0DTE explosion (OCR + text + CBOE break), and sub-daily echo clock."""
    rows: list[dict] = []
    dec = df[df["direction"].isin(["bull", "bear"])].copy()
    ocr_dec = df[df["direction_source"] == "ocr"].copy()
    mkt_dec = dec[dec["is_market"]].copy()
    ss_dec = dec[~dec["is_market"]].copy()
    mkt_all = df[df["is_market"]].copy()

    # --- PART A: Options Share by Year (2020..2025 + ALL) ---
    pops = [
        ("market_decided", mkt_dec),
        ("single_stock_decided", ss_dec),
        ("all_decided", dec),
        ("ocr_decided", ocr_dec),
    ]
    for pop_name, pop_df in pops:
        periods = [(str(yr), pop_df[pop_df["year"] == yr]) for yr in [2020, 2021, 2022, 2023, 2024, 2025]]
        periods.append(("ALL_2020_2025", pop_df))
        for per_lbl, sub in periods:
            n_tot = int(len(sub))
            n_opt = int((sub["inst"] == "options").sum())
            n_shr_s = int((sub["inst"] == "shares").sum())
            n_shr_a = int((sub["inst_clean"] == "shares_equity").sum())
            n_both = int((sub["inst"] == "both").sum())
            opt_ge0 = sub[(sub["inst"] == "options") & sub["ocr_dte_opt"].notna() & (sub["ocr_dte_opt"] >= 0)]["ocr_dte_opt"]
            opt_gem1 = sub[(sub["inst"] == "options") & sub["ocr_dte_opt"].notna() & (sub["ocr_dte_opt"] >= -1)]["ocr_dte_opt"]
            rows.append({
                "part": "part_a_options_share",
                "population": pop_name,
                "period": per_lbl,
                "slice_or_metric": "instrument_composition",
                "n": n_tot,
                "opt_pct": n_opt / max(n_tot, 1) * 100.0,
                "shr_strict_pct": n_shr_s / max(n_tot, 1) * 100.0,
                "shr_all_pct": n_shr_a / max(n_tot, 1) * 100.0,
                "both_pct": n_both / max(n_tot, 1) * 100.0,
                "n_dte_ge0": int(len(opt_ge0)),
                "dte_coverage_pct": len(opt_ge0) / max(n_tot, 1) * 100.0,
                "pct_0dte_ge0": float((opt_ge0 == 0).mean() * 100.0) if len(opt_ge0) else np.nan,
                "pct_le7d_ge0": float((opt_ge0 <= 7).mean() * 100.0) if len(opt_ge0) else np.nan,
                "median_dte_ge0": float(opt_ge0.median()) if len(opt_ge0) else np.nan,
                "n_dte_ge_m1": int(len(opt_gem1)),
                "pct_0dte_incl_m1": float(opt_gem1.isin([-1, 0]).mean() * 100.0) if len(opt_gem1) else np.nan,
            })

    # --- PART B1: SPY/Market 0DTE Explosion (OCR DTE: market_decided & market_all_ocr) ---
    for pop_name, base_df, dte_col in [
        ("market_decided_opt_ocr", mkt_dec[mkt_dec["inst"] == "options"], "ocr_dte_opt"),
        ("market_all_ocr", mkt_all, "ocr_dte_any"),
    ]:
        denom_base = mkt_dec if pop_name == "market_decided_opt_ocr" else mkt_all
        for per_lbl, sub, den in (
            [(str(yr), base_df[base_df["year"] == yr], denom_base[denom_base["year"] == yr]) for yr in range(2020, 2026)]
            + [("ALL_2020_2025", base_df, denom_base)]
        ):
            g_ge0 = sub[sub[dte_col].notna() & (sub[dte_col] >= 0)][dte_col]
            g_gem1 = sub[sub[dte_col].notna() & (sub[dte_col] >= -1)][dte_col]
            rows.append({
                "part": "part_b_0dte_ocr_yearly",
                "population": pop_name,
                "period": per_lbl,
                "slice_or_metric": "ocr_dte_distribution",
                "n": int(len(den)),
                "n_dte_ge0": int(len(g_ge0)),
                "dte_coverage_pct": len(g_ge0) / max(len(den), 1) * 100.0,
                "pct_0dte_ge0": float((g_ge0 == 0).mean() * 100.0) if len(g_ge0) else np.nan,
                "pct_le7d_ge0": float((g_ge0 <= 7).mean() * 100.0) if len(g_ge0) else np.nan,
                "median_dte_ge0": float(g_ge0.median()) if len(g_ge0) else np.nan,
                "n_dte_ge_m1": int(len(g_gem1)),
                "pct_0dte_incl_m1": float(g_gem1.isin([-1, 0]).mean() * 100.0) if len(g_gem1) else np.nan,
            })

    # --- PART B2: Independent Zero-OCR Text "0DTE" Mention Rate (all 10,456 Market posts) ---
    comb_txt = mkt_all["title"].fillna("") + " " + mkt_all["selftext"].fillna("")
    mkt_all["mentions_0dte"] = comb_txt.str.contains(TEXT_0DTE_MENTION_RE)
    for per_lbl, sub in (
        [(str(yr), mkt_all[mkt_all["year"] == yr]) for yr in range(2020, 2026)]
        + [("ALL_2020_2025", mkt_all)]
    ):
        rows.append({
            "part": "part_b_0dte_text_yearly",
            "population": "market_all_posts_zero_ocr",
            "period": per_lbl,
            "slice_or_metric": "explicit_text_0dte_mention",
            "n": int(len(sub)),
            "n_text_0dte": int(sub["mentions_0dte"].sum()),
            "pct_text_0dte": float(sub["mentions_0dte"].mean() * 100.0),
        })

    # --- PART B3: May 11, 2022 CBOE Daily SPY Expiry Launch Pre/Post Split ---
    cboe_cut = pd.Timestamp("2022-05-11")
    for pop_name, base_df, dte_col in [
        ("market_all_ocr", mkt_all, "ocr_dte_any"),
        ("market_decided_opt_ocr", mkt_dec[mkt_dec["inst"] == "options"], "ocr_dte_opt"),
    ]:
        sub_ge0 = base_df[base_df[dte_col].notna() & (base_df[dte_col] >= 0)]
        sub_gem1 = base_df[base_df[dte_col].notna() & (base_df[dte_col] >= -1)]
        for per_lbl, m0, mm1 in [
            ("Pre_CBOE_lt_2022_05_11", sub_ge0["trade_date"] < cboe_cut, sub_gem1["trade_date"] < cboe_cut),
            ("Post_CBOE_ge_2022_05_11", sub_ge0["trade_date"] >= cboe_cut, sub_gem1["trade_date"] >= cboe_cut),
        ]:
            g0 = sub_ge0.loc[m0, dte_col]
            gm1 = sub_gem1.loc[mm1, dte_col]
            rows.append({
                "part": "part_b_0dte_cboe_break",
                "population": pop_name,
                "period": per_lbl,
                "slice_or_metric": "cboe_daily_spy_launch_2022_05_11",
                "n_dte_ge0": int(len(g0)),
                "pct_0dte_ge0": float((g0 == 0).mean() * 100.0) if len(g0) else np.nan,
                "pct_le7d_ge0": float((g0 <= 7).mean() * 100.0) if len(g0) else np.nan,
                "median_dte_ge0": float(g0.median()) if len(g0) else np.nan,
                "n_dte_ge_m1": int(len(gm1)),
                "pct_0dte_incl_m1": float(gm1.isin([-1, 0]).mean() * 100.0) if len(gm1) else np.nan,
            })

    # --- PART C: Sub-Daily Echo Clock + Session & Hourly Profiles ---
    spy20 = spy[spy.index >= "2020-01-02"].copy()
    targets = {
        "ret_t_minus_1": spy20["ret"].shift(1),
        "ret_overnight_t": spy20["ret_overnight"],
        "ret_intraday_t": spy20["ret_intraday"],
        "ret_total_t": spy20["ret"],
        "ret_t_plus_1": spy20["ret"].shift(-1),
        "abs_ret_t_minus_1": spy20["ret"].shift(1).abs(),
        "abs_ret_intraday_t": spy20["ret_intraday"].abs(),
        "abs_ret_t_plus_1": spy20["ret"].shift(-1).abs(),
    }
    for scope_name, sdf in [("MARKET", mkt_all), ("ALL_WSB", df)]:
        for slice_name, sl_df in [
            ("PRE_OPEN_1600prev_0930", sdf[~sdf["is_intraday"]]),
            ("INTRADAY_0930_1600", sdf[sdf["is_intraday"]]),
            ("FULL_DAY", sdf),
        ]:
            ct = _build_daily_quad_counts(sl_df, spy20.index)
            gmf = ct["greed_share"] - ct["fear_share"]
            gmf_z = (gmf - gmf.shift(1).rolling(60).mean()) / gmf.shift(1).rolling(60).std().replace(0, np.nan)
            gs_z = (
                (ct["gain_share"] - ct["gain_share"].shift(1).rolling(60).mean())
                / ct["gain_share"].shift(1).rolling(60).std().replace(0, np.nan)
            )
            vol_z = (
                (ct["log_total"] - ct["log_total"].shift(1).rolling(60).mean())
                / ct["log_total"].shift(1).rolling(60).std().replace(0, np.nan)
            )
            for sig_name, sig in [("greed_minus_fear_z", gmf_z), ("gain_share_z", gs_z), ("log_posts_z", vol_z)]:
                row = {
                    "part": "part_c_subdaily_echo",
                    "population": scope_name,
                    "period": slice_name,
                    "slice_or_metric": sig_name,
                    "n": int(len(sl_df)),
                    "share_pct": len(sl_df) / max(len(sdf), 1) * 100.0,
                }
                for tname, tser in targets.items():
                    both = pd.concat([sig.rename("x"), tser.rename("y")], axis=1).dropna()
                    rv, pv = stats.pearsonr(both["x"], both["y"])
                    row[f"r_{tname}"] = float(rv)
                    if tname in ("ret_t_minus_1", "ret_intraday_t", "ret_total_t", "ret_t_plus_1"):
                        row[f"p_{tname}"] = float(pv)
                rows.append(row)

    # Session bucket posting shares
    sess_order = [
        "premarket_0400_0930",
        "open_0930_1100",
        "midday_1100_1500",
        "power_hr_1500_1600",
        "postclose_1600_1800",
        "evening_overnight_1800_0400",
        "weekend",
    ]
    sess_fl = pd.crosstab(df["session"], df["flair"], normalize="columns").reindex(sess_order) * 100.0
    sess_all = df["session"].value_counts().reindex(sess_order, fill_value=0)
    for sb in sess_order:
        rows.append({
            "part": "part_c_session_profile",
            "population": "ALL_WSB",
            "period": "ALL_2020_2025",
            "slice_or_metric": sb,
            "n": int(sess_all[sb]),
            "share_pct": float(sess_all[sb] / len(df) * 100.0),
            "gain_share_pct": float(sess_fl.loc[sb, "Gain"]),
            "loss_share_pct": float(sess_fl.loc[sb, "Loss"]),
        })

    # Weekday hourly posting shares (ET 0..23)
    wkday = df[~df["is_weekend"]]
    hr_fl = pd.crosstab(wkday["et_hour"], wkday["flair"], normalize="columns").reindex(range(24), fill_value=0.0) * 100.0
    hr_cnt = wkday["et_hour"].value_counts().reindex(range(24), fill_value=0)
    for hr in range(24):
        rows.append({
            "part": "part_c_hourly_profile",
            "population": "ALL_WSB_WEEKDAY",
            "period": "ALL_2020_2025",
            "slice_or_metric": f"ET_hour_{hr:02d}",
            "n": int(hr_cnt[hr]),
            "share_pct": float(hr_cnt[hr] / len(wkday) * 100.0),
            "gain_share_pct": float(hr_fl.loc[hr, "Gain"]),
            "loss_share_pct": float(hr_fl.loc[hr, "Loss"]),
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Deliverable 3: reporting_delay_clean.csv
# ---------------------------------------------------------------------------

def run_reporting_delay(
    df: pd.DataFrame,
    spy: pd.DataFrame,
    stock_panels: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Compute 'Brag Fast, Confess Slow' coverage, controlled UI/DTE regressions, yearly & validation checks."""
    rows: list[dict] = []

    # --- PART A: Dated-OCR Coverage Disclosure ---
    ocr_ok = df[df["n_read"] > 0].copy()
    ocr_ok["has_delay"] = ocr_ok["post_delay_days"].notna().astype(float)
    for grp_lbl, sub in [("ALL_OCR_READABLE", ocr_ok), ("Gain", ocr_ok[ocr_ok["flair"] == "Gain"]), ("Loss", ocr_ok[ocr_ok["flair"] == "Loss"])]:
        rows.append({
            "part": "part_a_coverage",
            "group": grp_lbl,
            "spec": "n_read_gt_0",
            "outcome": "has_post_delay_days",
            "n": int(len(sub)),
            "coverage_pct": float(sub["has_delay"].mean() * 100.0),
        })

    # --- PART B: Raw Flair & Quadrant Delay Summaries ---
    delayed = df[df["post_delay_days"].notna()].copy()
    delayed["delay"] = delayed["post_delay_days"].astype(float)
    delayed["log_delay"] = np.log1p(delayed["delay"])
    delayed["is_day0"] = (delayed["delay"] == 0).astype(float)
    delayed["is_stale7"] = (delayed["delay"] >= 7).astype(float)
    delayed["is_unrem"] = (delayed["rem_group"] == "unremoved").astype(float)
    delayed["ocr_has_opt_f"] = delayed["ocr_has_opt"].astype(float)
    delayed["ocr_has_shr_f"] = delayed["ocr_has_shr"].astype(float)
    delayed["is_multi_chart_f"] = delayed["is_multi_chart"].astype(float)
    delayed["is_today_ui_f"] = delayed["is_today_ui"].astype(float)
    delayed["has_expired_opt_f"] = delayed["has_expired_opt"].astype(float)
    for b in ["robinhood", "webull", "schwab_tos", "fidelity", "ibkr"]:
        delayed[f"brk_{b}"] = (delayed["broker"] == b).astype(float)
    brk_cols = [f"brk_{b}" for b in ["robinhood", "webull", "schwab_tos", "fidelity", "ibkr"]]

    for grp_lbl, sub in [
        ("Gain", delayed[delayed["flair"] == "Gain"]),
        ("Loss", delayed[delayed["flair"] == "Loss"]),
        ("bull_gain", delayed[delayed["quad"] == "bull_gain"]),
        ("bull_loss", delayed[delayed["quad"] == "bull_loss"]),
        ("bear_gain", delayed[delayed["quad"] == "bear_gain"]),
        ("bear_loss", delayed[delayed["quad"] == "bear_loss"]),
    ]:
        rows.append({
            "part": "part_b_flair_summary",
            "group": grp_lbl,
            "spec": "all_dated_screenshots",
            "outcome": "delay_distribution",
            "n": int(len(sub)),
            "mean_days": float(sub["delay"].mean()),
            "median_days": float(sub["delay"].median()),
            "pct_day0": float(sub["is_day0"].mean() * 100.0),
            "pct_stale7": float(sub["is_stale7"].mean() * 100.0),
            "pct_multi_chart": float(sub["is_multi_chart"].mean() * 100.0),
            "pct_expired_opt": float(sub["has_expired_opt"].mean() * 100.0),
        })

    # --- PART C: Adversarial Controlled Loss-minus-Gain Delay Regressions ---
    base_x = ["is_loss"] + brk_cols + ["ocr_has_opt_f", "ocr_has_shr_f", "is_unrem"]
    adv_specs = [
        ("1_Full_16k", delayed, base_x),
        ("2_Add_MultiChart_TodayUI_Ctrls", delayed, base_x + ["is_multi_chart_f", "is_today_ui_f", "has_expired_opt_f"]),
        ("3_Drop_MultiChart_YTD_History", delayed[~delayed["is_multi_chart"]], base_x),
        ("4_Drop_MultiChart_AND_ExpiredOpt", delayed[(~delayed["is_multi_chart"]) & (~delayed["has_expired_opt"])], base_x),
        ("5_Cap_Delay_le_14d_Only", delayed[delayed["delay"] <= 14.0], base_x),
        ("6_Active_0_to_7DTE_Options_Only", delayed[delayed["is_0dte_wk"]], base_x),
        ("7_Single_Broker_Robinhood_Only", delayed[delayed["broker"] == "robinhood"], base_x),
        ("8_Single_Broker_Webull_Only", delayed[delayed["broker"] == "webull"], base_x),
        ("9_Single_Broker_SchwabToS_Only", delayed[delayed["broker"] == "schwab_tos"], base_x),
    ]
    for spec_lbl, sub, xcols in adv_specs:
        for y_col, scale, unit_lbl in [
            ("log_delay", 1.0, "log1p_days"),
            ("is_day0", 100.0, "pp"),
            ("is_stale7", 100.0, "pp"),
        ]:
            r = ols_fe_cluster(sub, y_col, xcols, ["ym", "main_ticker"], "trade_date")
            rows.append({
                "part": "part_c_controlled_regressions",
                "group": "Loss_minus_Gain",
                "spec": spec_lbl,
                "outcome": y_col,
                "n": r["n"],
                "coef": float(r["beta"][0] * scale),
                "se": float(r["se"][0] * scale),
                "t_stat": float(r["t"][0]),
                "p_val": float(r["p"][0]),
                "effect_units": unit_lbl,
            })

    # --- PART D: Year-by-Year Summary (Disclosing Flat 2024 Mean) & Controlled Yearly Regressions ---
    for yr in range(2020, 2026):
        sub_y = delayed[delayed["year"] == yr]
        for fl in ["Gain", "Loss"]:
            g = sub_y[sub_y["flair"] == fl]
            rows.append({
                "part": "part_d_yearly_summary",
                "group": f"Year_{yr}_{fl}",
                "spec": "raw_yearly_by_flair",
                "outcome": "delay_distribution",
                "n": int(len(g)),
                "mean_days": float(g["delay"].mean()),
                "median_days": float(g["delay"].median()),
                "pct_day0": float(g["is_day0"].mean() * 100.0),
                "pct_stale7": float(g["is_stale7"].mean() * 100.0),
                "pct_multi_chart": float(g["is_multi_chart"].mean() * 100.0),
            })
        for y_col, scale, unit_lbl in [("log_delay", 1.0, "log1p_days"), ("is_day0", 100.0, "pp"), ("is_stale7", 100.0, "pp")]:
            r = ols_fe_cluster(sub_y, y_col, base_x, ["ym"], "trade_date")
            rows.append({
                "part": "part_d_yearly_summary",
                "group": f"Year_{yr}_Loss_minus_Gain",
                "spec": "YM_Broker_OptShr_Unrem",
                "outcome": y_col,
                "n": r["n"],
                "coef": float(r["beta"][0] * scale),
                "se": float(r["se"][0] * scale),
                "t_stat": float(r["t"][0]),
                "p_val": float(r["p"][0]),
                "effect_units": unit_lbl,
            })

    # --- PART E: Independent Signed Past-Return Validation by Delay Bucket ---
    ss_set = set(stock_panels.keys())
    del_dec = delayed[delayed["direction"].isin(["bull", "bear"])].copy()
    del_dec["delay_bin"] = np.where(
        del_dec["delay"] == 0,
        "0_same_day",
        np.where(del_dec["delay"] <= 6, "1_to_6d", "7d_plus_stale"),
    )
    matched = del_dec["tickers"].map(lambda ts: [t for t in ts if t in ss_set] if ts is not None else [])
    del_dec["asset"] = np.where(del_dec["is_market"], "SPY", matched.map(lambda xs: xs[0] if len(xs) == 1 else None))
    del_dec = del_dec[del_dec["asset"].notna()].copy()

    ret_maps: dict[str, pd.DataFrame] = {}
    all_assets = {"SPY": spy["ret"]}
    for sym, sp in stock_panels.items():
        all_assets[sym] = sp["ret"]
    for sym in set(del_dec["asset"]):
        r = all_assets[sym]
        ret_maps[sym] = pd.DataFrame({
            "ret_01": r + r.shift(1),
            "ret_2_5": r.shift(2).rolling(4).sum(),
            "ret_6_20": r.shift(6).rolling(15).sum(),
            "ret_21_60": r.shift(21).rolling(40).sum(),
        })
    parts = [
        grp.merge(ret_maps[sym].reset_index().rename(columns={"date": "trade_date"}), on="trade_date", how="inner")
        for sym, grp in del_dec.groupby("asset")
    ]
    val_df = pd.concat(parts, ignore_index=True)
    pos_sign = np.where(val_df["direction"] == "bull", 1.0, -1.0)
    out_sign = np.where(val_df["flair"] == "Gain", 1.0, -1.0)
    for col in ["ret_01", "ret_2_5", "ret_6_20", "ret_21_60"]:
        val_df[f"signed_{col}"] = val_df[col] * pos_sign * out_sign * 100.0

    for dbin in ["0_same_day", "1_to_6d", "7d_plus_stale"]:
        g = val_df[val_df["delay_bin"] == dbin]
        rows.append({
            "part": "part_e_past_return_validation",
            "group": dbin,
            "spec": "decided_SPY_plus_48stocks_signed_past_ret",
            "outcome": "signed_pnl_return_alignment",
            "n": int(g["signed_ret_01"].notna().sum()),
            "signed_ret_01_pct": float(g["signed_ret_01"].mean()),
            "signed_ret_2_5_pct": float(g["signed_ret_2_5"].mean()),
            "signed_ret_6_20_pct": float(g["signed_ret_6_20"].mean()),
            "signed_ret_21_60_pct": float(g["signed_ret_21_60"].mean()),
            "effect_units": "pct_return",
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Deliverable 4: archive_forensics_and_removed.csv
# ---------------------------------------------------------------------------

def nw_wald_f_numpy(y: np.ndarray, X: np.ndarray, tested_idx: np.ndarray, hac_lags: int) -> float:
    """Exact Newey-West HAC Wald F-statistic matching statsmodels OLS(..., cov_type='HAC')."""
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    U = X * resid[:, None]
    omega = U.T @ U
    for lag in range(1, hac_lags + 1):
        w = 1.0 - lag / (hac_lags + 1.0)
        G = U[lag:].T @ U[:-lag]
        omega += w * (G + G.T)
    V = XtX_inv @ omega @ XtX_inv
    bT = beta[tested_idx]
    VTT = V[np.ix_(tested_idx, tested_idx)]
    return float((bT @ np.linalg.solve(VTT, bT)) / len(tested_idx))


def fast_verdict_table(
    columns: dict[str, pd.Series],
    returns: pd.Series,
    controls: pd.DataFrame,
    n_shifts: int = 500,
    lag_orders: tuple[int, ...] = LAG_ORDERS,
) -> pd.DataFrame:
    """Exact BIC-selected circular-shift verdict table matching lead_lag.verdict_table bit-for-bit."""
    rows: list[dict] = []
    y_fwd_full = returns.shift(-1)
    for name, index in columns.items():
        ser_clean = index.dropna()
        common = ser_clean.index[max(lag_orders):]
        fwds = [(L, forward_test(index, returns, lags=L, controls=controls, sample=common)) for L in lag_orders]
        revs = [(L, reverse_test(index, returns, lags=L, sample=common)) for L in lag_orders]
        fl, fbest = min(fwds, key=lambda x: x[1]["bic"])
        rl, rbest = min(revs, key=lambda x: x[1]["bic"])

        vals = ser_clean.to_numpy(dtype=float)
        ser_idx = ser_clean.index
        shifts = distinct_shifts(len(ser_clean), n_shifts)
        in_common = ser_idx.isin(common)
        idx_pos = np.arange(len(ser_idx))

        # Forward circular-shift p-value at BIC-selected lag order fl
        y_f = y_fwd_full.reindex(ser_idx).to_numpy(dtype=float)
        C_f = controls.reindex(ser_idx).to_numpy(dtype=float)
        ok_f = in_common & np.isfinite(y_f) & np.all(np.isfinite(C_f), axis=1) & (idx_pos >= fl - 1)
        yf_use = y_f[ok_f]
        Cf_use = C_f[ok_f]
        ones_f = np.ones((yf_use.shape[0], 1))
        pos_f = np.flatnonzero(ok_f)
        hac_f = max(5, int(1.5 * 1))
        tested_idx_f = np.arange(1, 1 + fl)

        def _fwd_stat(arr: np.ndarray) -> float:
            Xlags = np.column_stack([arr[pos_f - k] for k in range(fl)])
            return nw_wald_f_numpy(yf_use, np.hstack([ones_f, Xlags, Cf_use]), tested_idx_f, hac_f)

        obs_f = _fwd_stat(vals)
        null_f = np.array([_fwd_stat(np.roll(vals, s)) for s in shifts])
        fwd_p = float((1 + np.sum(null_f >= obs_f)) / (1 + len(null_f)))

        # Reverse circular-shift p-value at BIC-selected lag order rl
        R_lags = np.column_stack([returns.shift(k).reindex(ser_idx).to_numpy(dtype=float) for k in range(1, rl + 1)])
        ok_r = in_common & np.all(np.isfinite(R_lags), axis=1) & (idx_pos >= rl)
        Rr_use = R_lags[ok_r]
        ones_r = np.ones((Rr_use.shape[0], 1))
        pos_r = np.flatnonzero(ok_r)
        hac_r = max(5, rl)
        tested_idx_r = np.arange(1, 1 + rl)

        def _rev_stat(arr: np.ndarray) -> float:
            yr = arr[pos_r]
            Xown = np.column_stack([arr[pos_r - k] for k in range(1, rl + 1)])
            return nw_wald_f_numpy(yr, np.hstack([ones_r, Rr_use, Xown]), tested_idx_r, hac_r)

        obs_r = _rev_stat(vals)
        null_r = np.array([_rev_stat(np.roll(vals, s)) for s in shifts])
        rev_p = float((1 + np.sum(null_r >= obs_r)) / (1 + len(null_r)))

        rows.append({
            "column": name,
            "forward_lags": int(fl),
            "forward_p": fwd_p,
            "forward_coef_sum": float(fbest["coef_sum"]),
            "reverse_lags": int(rl),
            "reverse_p": rev_p,
            "reverse_coef_sum": float(rbest["coef_sum"]),
            "n": int(fbest["n"]),
        })
    table = pd.DataFrame(rows)
    table["forward_p_holm"] = multipletests(table["forward_p"], method="holm")[1]
    table["reverse_p_holm"] = multipletests(table["reverse_p"], method="holm")[1]
    table["verdict"] = [classify(f, r) for f, r in zip(table["forward_p_holm"], table["reverse_p_holm"])]
    return table


def fast_roc_auc(y: np.ndarray, scores: np.ndarray) -> float:
    """Exact ROC-AUC via Mann-Whitney U / average ranks (matches sklearn.metrics.roc_auc_score)."""
    pos = y == 1
    n1 = int(np.sum(pos))
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = stats.rankdata(scores, method="average")
    return float((np.sum(ranks[pos]) - n1 * (n1 + 1) * 0.5) / (n1 * n0))


def fast_block_bootstrap_diff(
    y: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    block: int = 20,
    n_boot: int = 1000,
    seed: int = 5800,
) -> dict:
    """ROC-AUC(a) - ROC-AUC(b) with moving-block bootstrap 95% CI (matches train_models bit-for-bit on daily series)."""
    keep = np.isfinite(a) & np.isfinite(b)
    y, a, b = y[keep], a[keep], b[keep]
    n = len(y)
    if n < block or np.unique(y).size < 2:
        return {"diff": float("nan"), "low": float("nan"), "high": float("nan"), "n": int(n)}
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    offsets = np.arange(block)
    diffs: list[float] = []
    for _ in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = (starts[:, None] + offsets).ravel()[:n] % n
        yi = y[idx]
        n1 = int(np.sum(yi == 1))
        if n1 == 0 or n1 == n:
            continue
        diffs.append(fast_roc_auc(yi, a[idx]) - fast_roc_auc(yi, b[idx]))
    if not diffs:
        return {"diff": float("nan"), "low": float("nan"), "high": float("nan"), "n": int(n)}
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"diff": fast_roc_auc(y, a) - fast_roc_auc(y, b), "low": float(low), "high": float(high), "n": int(n)}


def _run_one_removed_variant(
    vname: str,
    posts: pd.DataFrame,
    sentiment: pd.DataFrame,
    spy: pd.DataFrame,
    vix: pd.Series,
    sessions: pd.DatetimeIndex,
    controls: pd.DataFrame,
    pfeat: pd.DataFrame,
    n_shifts: int,
) -> dict:
    """Evaluate one removed-post robustness variant (exact 500-shift verdicts + linear WF contrasts)."""
    rem = posts["removed_by_category"]
    if vname == "baseline_all":
        vposts = posts
    elif vname == "unremoved_only":
        vposts = posts[rem.isna()]
    elif vname == "excl_mod_removed":
        vposts = posts[~rem.isin(["moderator", "automod_filtered"])]
    elif vname == "excl_author_deleted":
        vposts = posts[~rem.isin(["deleted", "author"])]
    elif vname == "unrem_ocr_intact":
        vposts = posts[rem.isna() & (~posts["has_image"] | (posts["n_read"] > 0))]
    else:
        raise ValueError(f"Unknown variant: {vname}")

    spy_ret = spy["ret"]
    idx_table = build_scope(vposts, "MARKET", sessions, sentiment)
    idx_s = idx_table.set_index("trade_date").sort_index()

    # 1. Exact BIC-selected circular-shift lead-lag verdicts
    verdicts_list = []
    for prefix, col_names in column_families(idx_s.columns).items():
        cols_dict = {c: idx_s[c].reindex(spy_ret.index) for c in col_names}
        verdicts = fast_verdict_table(cols_dict, spy_ret, controls, n_shifts=n_shifts)
        fam_label = "fear_parts" if prefix else "main"
        verdicts_list.append(verdicts.assign(variant=vname, family=fam_label))

    # 2. Walk-forward linear models (logit_l2, logit_l1) with 20d embargo, strictly < PRE_END
    z_cols = [c for c in idx_s.columns if c.endswith("_z")]
    design = pfeat.join(idx_s[z_cols], how="inner").dropna()
    for kind in TARGETS:
        design[f"target_{kind}"] = make_target(spy["adj_close"], kind, 0.05, 20).reindex(design.index)
    index_cols = [c for c in design.columns if c.endswith("_z") and c != "volume_z"]
    price_cols = [c for c in design.columns if c not in index_cols and not c.startswith("target_")]
    groups = feature_groups(set(index_cols), price_cols)

    linear_models = {
        "logit_l2": LogisticRegression(C=1.0, max_iter=2000),
        "logit_l1": LogisticRegression(C=0.5, l1_ratio=1.0, solver="liblinear", max_iter=2000, random_state=5800),
    }
    contrasts_list = []
    for kind in TARGETS:
        finished = design[f"target_{kind}"].notna()
        frame = design[finished]
        y = frame[f"target_{kind}"].to_numpy()
        dates = frame.index.to_numpy()
        predictions = {}
        for gname, gcols in groups.items():
            X = frame[gcols].to_numpy(dtype=float)
            for mname, model in linear_models.items():
                predictions[(gname, mname)] = out_of_fold_scores(
                    X, y, model, min_train=252, val_size=63, embargo=20, dates=dates, seed=5800
                )
        crows = []
        for better, base in CONTRASTS:
            for mname in linear_models:
                if (better, mname) in predictions and (base, mname) in predictions:
                    res = fast_block_bootstrap_diff(y, predictions[(better, mname)], predictions[(base, mname)])
                    crows.append({"group": better, "versus": base, "model": mname, **res})
        contrasts_list.append(pd.DataFrame(crows).assign(variant=vname, target=kind))

    return {
        "verdicts": pd.concat(verdicts_list, ignore_index=True),
        "contrasts": pd.concat(contrasts_list, ignore_index=True),
    }


def run_archive_forensics_and_removed(
    df: pd.DataFrame,
    spy: pd.DataFrame,
    vix: pd.Series,
    stock_panels: dict[str, pd.DataFrame],
    repo: Path,
    n_shifts: int = 500,
) -> pd.DataFrame:
    """Compute Jul-Aug 2023 break, pure text-ticker FE loss self-censorship, 0/48 look-ahead null & 5 removal variants."""
    rows: list[dict] = []

    def _archive_row(part: str, subset_lbl: str, sub: pd.DataFrame) -> dict:
        ui = sub[(sub["rem_group"] == "unremoved") & (sub["host"] == "i.redd.it")]
        return {
            "part": part,
            "subset": subset_lbl,
            "spec_or_variant": "archive_composition",
            "target_or_metric": "rem_group_and_404_rates",
            "model_or_group": "all_posts",
            "n": int(len(sub)),
            "author_deleted_pct": float((sub["rem_group"] == "author_deleted").mean() * 100.0),
            "mod_removed_pct": float((sub["rem_group"] == "mod_removed").mean() * 100.0),
            "unremoved_pct": float((sub["rem_group"] == "unremoved").mean() * 100.0),
            "other_removed_pct": float((sub["rem_group"] == "other_removed").mean() * 100.0),
            "unrem_ireddit_404_pct": float(ui["ocr_missing"].mean() * 100.0) if len(ui) else np.nan,
            "effect_units": "pct",
        }

    # --- PART A: Jul-Aug 2023 Pushshift -> Live Archive Regime Break ---
    for yr in range(2020, 2026):
        rows.append(_archive_row("part_a_archive_break_yearly", f"Year_{yr}", df[df["year"] == yr]))
    rows.append(_archive_row("part_a_archive_break_era", "Backfill_le_2023_07", df[df["trade_date"] < "2023-08-01"]))
    rows.append(_archive_row("part_a_archive_break_era", "Live_ge_2023_08", df[df["trade_date"] >= "2023-08-01"]))
    rows.append(_archive_row("part_a_archive_break_era", "Live_2024_2025", df[df["year"].isin([2024, 2025])]))
    for ym_lbl in ["2023-05", "2023-06", "2023-07", "2023-08", "2023-09"]:
        rows.append(_archive_row("part_a_archive_break_monthly", f"Month_{ym_lbl}", df[df["ym"] == ym_lbl]))

    # --- PART B: Asymmetric Loss Self-Censorship (PURE TEXT-ONLY TICKER FE — FIX #7!) ---
    img = df[df["has_image"]].copy()
    unrem_ir = img[(img["rem_group"] == "unremoved") & (img["host"] == "i.redd.it")].copy()
    unrem_ir_txt = unrem_ir[unrem_ir["pure_text_ticker"] != "NO_TEXT_TICKER"].copy()
    mod_vs_unrem = df[df["rem_group"].isin(["mod_removed", "unremoved"])].copy()

    cens_specs = [
        ("Unrem_iReddIt_ALL", "Date_FE_plus_PureTextTicker_FE", "ocr_missing", unrem_ir, ["is_loss"], ["trade_date", "pure_text_ticker"]),
        ("Unrem_iReddIt_ALL", "Date_FE_plus_PureTextTicker_FE_Gal_Len", "ocr_missing", unrem_ir, ["is_loss", "is_gallery", "title_len"], ["trade_date", "pure_text_ticker"]),
        ("Unrem_iReddIt_TextTickered", "Date_FE_plus_PureTextTicker_FE", "ocr_missing", unrem_ir_txt, ["is_loss"], ["trade_date", "pure_text_ticker"]),
        ("Unrem_iReddIt_TextTickered", "Date_FE_plus_PureTextTicker_FE_Gal_Len", "ocr_missing", unrem_ir_txt, ["is_loss", "is_gallery", "title_len"], ["trade_date", "pure_text_ticker"]),
        ("Unrem_iReddIt_ALL", "Date_FE_plus_Gal_Len", "ocr_missing", unrem_ir, ["is_loss", "is_gallery", "title_len"], ["trade_date"]),
        ("Unrem_iReddIt_ALL", "YM_FE_only", "ocr_missing", unrem_ir, ["is_loss"], ["ym"]),
        ("Placebo_ModRemoved_vs_Unremoved", "YM_FE_only", "is_mod", mod_vs_unrem, ["is_loss"], ["ym"]),
        ("Placebo_ModRemoved_vs_Unremoved", "Date_FE_plus_PureTextTicker_FE", "is_mod", mod_vs_unrem, ["is_loss"], ["trade_date", "pure_text_ticker"]),
    ]
    for sub_lbl, spec_lbl, ycol, sub_df, xcols, fe_cols in cens_specs:
        r = ols_fe_cluster(sub_df, ycol, xcols, fe_cols, "trade_date")
        rows.append({
            "part": "part_b_loss_self_censorship",
            "subset": sub_lbl,
            "spec_or_variant": spec_lbl,
            "target_or_metric": ycol,
            "model_or_group": "Loss_minus_Gain_date_clustered",
            "n": r["n"],
            "missing_rate_pct": float(sub_df[ycol].mean() * 100.0),
            "effect": float(r["beta"][0] * 100.0),
            "se": float(r["se"][0] * 100.0),
            "t_stat": float(r["t"][0]),
            "p_raw": float(r["p"][0]),
            "effect_units": "pp",
        })

    # External host placebos (Imgur: unremoved & backfill author-deleted -> 0.00% missing)
    for sub_lbl, mask in [
        ("Placebo_Imgur_Unremoved", (img["rem_group"] == "unremoved") & (img["host"] == "imgur")),
        ("Placebo_Imgur_Backfill_AuthorDeleted", (img["rem_group"] == "author_deleted") & (img["host"] == "imgur") & (img["trade_date"] < "2023-08-01")),
    ]:
        sub_im = img[mask]
        g_miss = float(sub_im.loc[sub_im["flair"] == "Gain", "ocr_missing"].mean() * 100.0) if len(sub_im) else np.nan
        l_miss = float(sub_im.loc[sub_im["flair"] == "Loss", "ocr_missing"].mean() * 100.0) if len(sub_im) else np.nan
        rows.append({
            "part": "part_b_loss_self_censorship",
            "subset": sub_lbl,
            "spec_or_variant": "external_host_placebo",
            "target_or_metric": "ocr_missing",
            "model_or_group": "Loss_minus_Gain_raw",
            "n": int(len(sub_im)),
            "missing_rate_pct": float(sub_im["ocr_missing"].mean() * 100.0),
            "effect": l_miss - g_miss,
            "se": 0.0,
            "t_stat": 0.0,
            "p_raw": 1.0,
            "verdict": "exact_zero_placebo",
            "effect_units": "pp",
        })

    # Year-by-year unremoved i.redd.it Loss self-censorship (pure text-only ticker FE — positive 6/6 yrs!)
    for yr in range(2020, 2026):
        sub_y = unrem_ir[unrem_ir["year"] == yr]
        for spec_lbl, xcols in [
            ("Date_FE_plus_PureTextTicker_FE", ["is_loss"]),
            ("Date_FE_plus_PureTextTicker_FE_Gal_Len", ["is_loss", "is_gallery", "title_len"]),
        ]:
            r = ols_fe_cluster(sub_y, "ocr_missing", xcols, ["trade_date", "pure_text_ticker"], "trade_date")
            rows.append({
                "part": "part_b_loss_self_censorship_yearly",
                "subset": f"Unrem_iReddIt_Year_{yr}",
                "spec_or_variant": spec_lbl,
                "target_or_metric": "ocr_missing",
                "model_or_group": "Loss_minus_Gain_date_clustered",
                "n": r["n"],
                "missing_rate_pct": float(sub_y["ocr_missing"].mean() * 100.0),
                "effect": float(r["beta"][0] * 100.0),
                "se": float(r["se"][0] * 100.0),
                "t_stat": float(r["t"][0]),
                "p_raw": float(r["p"][0]),
                "effect_units": "pp",
            })

    # --- PART C1: Ex-Post Future-Return Deletion Look-Ahead Null (48 tests -> 0/48 Pillar-Holm) ---
    horizons = [1, 5, 20, 60]
    spy_pan = pd.DataFrame(index=spy.index)
    r_spy = spy["ret"]
    spy_pan["ret_0"] = r_spy
    spy_pan["ret_pre1"] = r_spy.shift(1)
    spy_pan["ret_pre5"] = r_spy.shift(1).rolling(5).sum()
    spy_pan["ret_pre20"] = r_spy.shift(1).rolling(20).sum()
    spy_pan["ret_pre60"] = r_spy.shift(1).rolling(60).sum()
    spy_pan["vol_pre20"] = r_spy.shift(1).rolling(20).std()
    spy_pan["log_vix"] = spy["log_vix"]
    for h in horizons:
        spy_pan[f"fut_{h}d"] = r_spy.rolling(h).sum().shift(-h)

    ss_set = set(stock_panels.keys())
    matched = df["tickers"].map(lambda ts: [t for t in ts if t in ss_set] if ts is not None else [])
    ss_mask = matched.map(len) == 1
    ss_df = df[ss_mask].copy()
    ss_df["ticker"] = matched[ss_mask].map(lambda x: x[0])

    ss_frames = []
    for sym, sp in stock_panels.items():
        r = sp["ret"]
        fp = pd.DataFrame(index=sp.index)
        fp["ret_0"] = r
        fp["ret_pre1"] = r.shift(1)
        fp["ret_pre5"] = r.shift(1).rolling(5).sum()
        fp["ret_pre20"] = r.shift(1).rolling(20).sum()
        fp["ret_pre60"] = r.shift(1).rolling(60).sum()
        fp["vol_pre20"] = r.shift(1).rolling(20).std()
        for h in horizons:
            fp[f"ex_fut_{h}d"] = r.rolling(h).sum().shift(-h) - spy_pan[f"fut_{h}d"].reindex(sp.index)
        sub_m = ss_df[ss_df["ticker"] == sym].merge(
            fp.reset_index().rename(columns={"date": "trade_date"}), on="trade_date", how="inner"
        )
        ss_frames.append(sub_m)
    ss = pd.concat(ss_frames, ignore_index=True)

    lookahead_rows: list[dict] = []
    controls_ss = ["ret_0", "ret_pre1", "ret_pre5", "ret_pre20", "ret_pre60", "vol_pre20"]
    controls_spy = controls_ss + ["log_vix"]

    # Pillar 1 (12 tests): Single-stock author deletion vs excess future returns
    for fl_lbl, fdf in [("ALL", ss), ("Gain", ss[ss["flair"] == "Gain"]), ("Loss", ss[ss["flair"] == "Loss"])]:
        for h in horizons:
            res = ols_fe_cluster(fdf, f"ex_fut_{h}d", ["is_deleted", "is_mod", "is_other"] + controls_ss, ["ticker", "trade_date"], "ticker", "ym")
            lookahead_rows.append({
                "part": "part_c_expost_lookahead_null",
                "subset": "Q1_expost_deletion_ss",
                "spec_or_variant": f"ss_StockDateFE_{fl_lbl}",
                "target_or_metric": f"ex_fut_{h}d",
                "model_or_group": "is_deleted",
                "n": res["n"],
                "effect": float(res["beta"][0] * 1e4),
                "se": float(res["se"][0] * 1e4),
                "t_stat": float(res["t"][0]),
                "p_raw": float(res["p"][0]),
                "effect_units": "bps",
            })

    # Pillar 2 (24 tests): SPY author deletion vs future SPY returns
    spy_posts = df.merge(spy_pan.reset_index().rename(columns={"date": "trade_date"}), on="trade_date", how="inner")
    for sc_lbl, sdf in [("is_market", spy_posts[spy_posts["is_market"]]), ("all_wsb_vs_spy", spy_posts)]:
        for fl_lbl, fdf in [("ALL", sdf), ("Gain", sdf[sdf["flair"] == "Gain"]), ("Loss", sdf[sdf["flair"] == "Loss"])]:
            for h in horizons:
                res = ols_fe_cluster(fdf, f"fut_{h}d", ["is_deleted", "is_mod", "is_other"] + controls_spy, ["ym"], "ym")
                lookahead_rows.append({
                    "part": "part_c_expost_lookahead_null",
                    "subset": "Q1_expost_deletion_spy",
                    "spec_or_variant": f"spy_{sc_lbl}_{fl_lbl}",
                    "target_or_metric": f"fut_{h}d",
                    "model_or_group": "is_deleted",
                    "n": res["n"],
                    "effect": float(res["beta"][0] * 1e4),
                    "se": float(res["se"][0] * 1e4),
                    "t_stat": float(res["t"][0]),
                    "p_raw": float(res["p"][0]),
                    "effect_units": "bps",
                })

    # Pillar 3 (12 tests): Single-stock unremoved OCR-missing vs excess future returns
    ss_uimg = ss[ss["has_image"] & (ss["rem_group"] == "unremoved")]
    for fl_lbl, fdf in [("ALL", ss_uimg), ("Gain", ss_uimg[ss_uimg["flair"] == "Gain"]), ("Loss", ss_uimg[ss_uimg["flair"] == "Loss"])]:
        for h in horizons:
            res = ols_fe_cluster(fdf, f"ex_fut_{h}d", ["ocr_missing"] + controls_ss, ["ticker", "trade_date"], "ticker", "ym")
            lookahead_rows.append({
                "part": "part_c_expost_lookahead_null",
                "subset": "Q1_ocr_missing_ss",
                "spec_or_variant": f"ss_unrem_img_{fl_lbl}",
                "target_or_metric": f"ex_fut_{h}d",
                "model_or_group": "ocr_missing",
                "n": res["n"],
                "effect": float(res["beta"][0] * 1e4),
                "se": float(res["se"][0] * 1e4),
                "t_stat": float(res["t"][0]),
                "p_raw": float(res["p"][0]),
                "effect_units": "bps",
            })

    la_df = pd.DataFrame(lookahead_rows)
    for pil, grp_idx in la_df.groupby("subset").groups.items():
        la_df.loc[grp_idx, "p_holm"] = multipletests(la_df.loc[grp_idx, "p_raw"], method="holm")[1]
    la_df["verdict"] = np.where(la_df["p_holm"] < 0.05, "sig_pillar_holm", "null_pillar_holm")
    rows.extend(la_df.to_dict(orient="records"))

    # --- PART C2: Removed-Post Robustness (5 Variants, Lead-Lag Verdicts + Linear WF Contrasts) ---
    posts_rob = df[df["trade_date"] >= START_DATE].copy()
    sentiment = pd.read_parquet(repo / "data/interim/post_sentiment.parquet")
    controls = price_controls(spy["ret"])
    controls["log_vix"] = spy["log_vix"]
    pfeat = price_features(spy, vix)
    all_sessions, _ = nyse_sessions()
    sessions = all_sessions[
        (all_sessions >= posts_rob["trade_date"].min()) & (all_sessions <= posts_rob["trade_date"].max())
    ]

    variants = ["baseline_all", "unremoved_only", "excl_mod_removed", "excl_author_deleted", "unrem_ocr_intact"]
    var_results = [
        _run_one_removed_variant(v, posts_rob, sentiment, spy, vix, sessions, controls, pfeat, n_shifts)
        for v in variants
    ]

    for res_v in var_results:
        for _, r in res_v["verdicts"].iterrows():
            rows.append({
                "part": "part_c_removed_verdicts",
                "subset": f"lead_lag_{r['family']}",
                "spec_or_variant": r["variant"],
                "target_or_metric": r["column"],
                "model_or_group": f"fwd_lag{int(r['forward_lags'])}_rev_lag{int(r['reverse_lags'])}",
                "n": int(r["n"]),
                "effect": float(r["forward_coef_sum"]),
                "se": float(r["reverse_coef_sum"]),
                "p_raw": float(r["forward_p"]),
                "p_holm": float(r["forward_p_holm"]),
                "ci_low": float(r["reverse_p"]),
                "ci_high": float(r["reverse_p_holm"]),
                "verdict": str(r["verdict"]),
                "effect_units": "fwd_coef_and_rev_coef_in_se_rev_p_in_ci",
            })
        for _, r in res_v["contrasts"].iterrows():
            rows.append({
                "part": "part_c_removed_wf_contrasts",
                "subset": f"wf_{r['target']}",
                "spec_or_variant": r["variant"],
                "target_or_metric": f"{r['group']}_vs_{r['versus']}",
                "model_or_group": str(r["model"]),
                "n": int(r["n"]),
                "effect": float(r["diff"]),
                "ci_low": float(r["low"]),
                "ci_high": float(r["high"]),
                "verdict": "null_ci_spans_zero" if (r["low"] <= 0.0 <= r["high"]) else ("neg_degrades" if r["high"] < 0.0 else "pos_above_zero"),
                "effect_units": "delta_roc_auc",
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Deliverable 5: global_multiplicity_ledger.csv (Exact 7,242 Hypotheses)
# ---------------------------------------------------------------------------

# Verified cross-track pre-test hypothesis ledger audited across all 4 exploration tracks
# (6,112 Track 1 + 255 Track 2 + 677 Track 3 + 198 Track 4 = 7,242 pre-test hypotheses).
# Columns: (track, subfamily, hypothesis_type, n_tests, n_raw_lt05, n_bh_lt05, n_holm_lt05,
#           n_pooled_bh_lt05, n_pooled_holm_lt05, n_genuine_fwd_improvements, verdict_summary)
GLOBAL_EXPLORATION_LEDGER: list[tuple[str, str, str, int, int, int, int, int, int, int, str]] = [
    # --- Track 1: Volatility & Volume (6,112 tests, all forward_prediction) ---
    ("Track1_Volatility_Volume", "F1_SPY_FWD_ALL_WSB", "forward_prediction", 504, 36, 0, 0, 0, 0, 0, "Null: 0 BH/Holm after HAR+VIX controls"),
    ("Track1_Volatility_Volume", "F1_SPY_FWD_MARKET", "forward_prediction", 504, 20, 0, 0, 0, 0, 0, "Null: 0 BH/Holm after HAR+VIX controls"),
    ("Track1_Volatility_Volume", "F2_SPY_INC_ALL_WSB", "forward_prediction", 273, 29, 0, 0, 0, 0, 0, "Null: 0 BH/Holm incremental volatility/volume"),
    ("Track1_Volatility_Volume", "F2_SPY_INC_MARKET", "forward_prediction", 273, 12, 0, 0, 0, 0, 0, "Null: 0 BH/Holm incremental volatility/volume"),
    ("Track1_Volatility_Volume", "F3_PANEL_FWD_panel48_daily", "forward_prediction", 392, 60, 1, 0, 4, 0, 0, "Null: 0 Holm; 1 BH hit is negative abn_vol mean-reversion"),
    ("Track1_Volatility_Volume", "F3_PANEL_FWD_panel48_weekly", "forward_prediction", 294, 26, 0, 0, 0, 0, 0, "Null: 0 BH/Holm on 48-stock weekly vol/volume"),
    ("Track1_Volatility_Volume", "F3_PANEL_FWD_panel8_daily", "forward_prediction", 392, 13, 0, 0, 0, 0, 0, "Null: 0 BH/Holm on 8-stock daily vol/volume"),
    ("Track1_Volatility_Volume", "F3_PANEL_FWD_panel8_daily_z", "forward_prediction", 144, 12, 0, 0, 0, 0, 0, "Null: 0 BH/Holm on z-scored 8-stock panel"),
    ("Track1_Volatility_Volume", "F4_PANEL_INC_panel48_daily_active_known_ge2", "forward_prediction", 198, 15, 0, 0, 0, 0, 0, "Null: 0 BH/Holm on active known>=2 (D_unb unbiased)"),
    ("Track1_Volatility_Volume", "F4_PANEL_INC_panel48_daily_active_known_ge5", "forward_prediction", 144, 0, 0, 0, 0, 0, 0, "Null: 0/144 even at raw p<0.05 on known>=5"),
    ("Track1_Volatility_Volume", "F4_PANEL_INC_panel48_daily_full_nl_vol_ctrl", "forward_prediction", 198, 34, 0, 0, 0, 0, 0, "Null: 0 BH/Holm under nonlinear HAR-Vol controls"),
    ("Track1_Volatility_Volume", "F4_PANEL_INC_panel48_weekly_active_known_ge2", "forward_prediction", 198, 8, 0, 0, 0, 0, 0, "Null: 0 BH/Holm weekly known>=2"),
    ("Track1_Volatility_Volume", "F4_PANEL_INC_panel48_weekly_active_known_ge5", "forward_prediction", 144, 5, 0, 0, 0, 0, 0, "Null: 0 BH/Holm weekly known>=5"),
    ("Track1_Volatility_Volume", "F4_PANEL_INC_panel48_weekly_full_nl_vol_ctrl", "forward_prediction", 198, 17, 0, 0, 0, 0, 0, "Null: 0 BH/Holm weekly nonlinear controls"),
    ("Track1_Volatility_Volume", "F4_PANEL_INC_panel8_daily_active_known_ge2", "forward_prediction", 198, 6, 0, 0, 0, 0, 0, "Null: 0 BH/Holm panel-8 known>=2"),
    ("Track1_Volatility_Volume", "F4_PANEL_INC_panel8_daily_active_known_ge5", "forward_prediction", 144, 0, 0, 0, 0, 0, 0, "Null: 0/144 raw panel-8 known>=5"),
    ("Track1_Volatility_Volume", "F4_PANEL_INC_panel8_daily_full_nl_vol_ctrl", "forward_prediction", 198, 8, 0, 0, 0, 0, 0, "Null: 0 BH/Holm panel-8 nonlinear controls"),
    ("Track1_Volatility_Volume", "F5_CLEAN_HARVOL", "forward_prediction", 9, 2, 0, 0, 0, 0, 0, "Null: 0 BH/Holm clean HAR-Volume control ladder"),
    ("Track1_Volatility_Volume", "F6_OOS_CLEAN_LVOL", "forward_prediction", 27, 5, 4, 4, 4, 4, 0, "Degrades OOS: 4/4 Holm survivors are negative DM (WSB hurts HAR-Vol)"),
    ("Track1_Volatility_Volume", "F6_OOS_PANEL48_DAILY", "forward_prediction", 336, 121, 16, 4, 33, 4, 0, "Degrades OOS: 4/4 Holm negative DM; 0 genuine beats vs best M0_HAR"),
    ("Track1_Volatility_Volume", "F6_OOS_PANEL48_WEEKLY", "forward_prediction", 240, 76, 9, 3, 16, 3, 0, "Degrades OOS: 3/3 Holm & 9/9 BH are negative DM (WSB hurts HAR)"),
    ("Track1_Volatility_Volume", "F6_OOS_PANEL8_DAILY", "forward_prediction", 288, 66, 2, 0, 7, 0, 0, "Degrades OOS: 2/2 BH are negative DM (WSB hurts HAR)"),
    ("Track1_Volatility_Volume", "F6_OOS_SPY_ALL_WSB", "forward_prediction", 408, 83, 1, 1, 6, 1, 0, "Degrades OOS: 1/1 Holm is negative DM (WSB hurts HAR)"),
    ("Track1_Volatility_Volume", "F6_OOS_SPY_MARKET", "forward_prediction", 408, 115, 7, 1, 10, 1, 0, "Degrades OOS: 1/1 Holm & 7/7 BH are negative DM (WSB hurts HAR)"),
    # --- Track 2: Behavioral & Archive Forensics (255 tests: 135 fwd, 120 behavioral/echo) ---
    ("Track2_Behavioral_Archive", "Q1_expost_deletion_spy", "forward_prediction", 24, 3, 3, 0, 0, 0, 0, "Null: 0/24 pillar-Holm & 0/24 global-Holm ex-post SPY deletion look-ahead"),
    ("Track2_Behavioral_Archive", "Q1_expost_deletion_ss", "forward_prediction", 12, 1, 1, 0, 0, 0, 0, "Null: 0/12 pillar-Holm & 0/12 global-Holm ex-post stock deletion look-ahead"),
    ("Track2_Behavioral_Archive", "Q1_loss_self_censorship", "behavioral_or_echo_mechanism", 17, 13, 12, 9, 11, 7, 0, "Tier A Mechanism: Loss screenshots vanish +3.72pp (pure text-ticker FE) vs 0.00pp imgur"),
    ("Track2_Behavioral_Archive", "Q1_ocr_missing_ss", "forward_prediction", 12, 0, 0, 0, 0, 0, 0, "Null: 0/12 even at raw p<0.05 for unremoved 404 future returns"),
    ("Track2_Behavioral_Archive", "Q2_brag_fast_confess_slow", "behavioral_or_echo_mechanism", 48, 36, 35, 24, 27, 17, 0, "Qualified Tier A Mechanism: Losses posted slower (survives multi-chart/expired-opt drops)"),
    ("Track2_Behavioral_Archive", "Q2_panel48_asymmetry", "behavioral_or_echo_mechanism", 32, 27, 24, 12, 15, 9, 0, "Tier A Mechanism: Single-stock self-enhancement (bull_gain 2.89x bull_loss)"),
    ("Track2_Behavioral_Archive", "Q2_spy_cross_asymmetry", "behavioral_or_echo_mechanism", 20, 9, 8, 4, 6, 0, 0, "Tier A Mechanism: SPY 93.6% options put-bragging inverts aggregate asymmetry"),
    ("Track2_Behavioral_Archive", "Q3_opt_vs_shr_behav", "behavioral_or_echo_mechanism", 3, 1, 1, 1, 1, 1, 0, "Tier A Mechanism: Options posts are far more bearish/intraday than shares"),
    ("Track2_Behavioral_Archive", "Q3_opt_vs_shr_fwd_ret", "forward_prediction", 63, 8, 5, 0, 0, 0, 0, "Null: 0/63 pillar-Holm & 0/63 pooled-BH forward returns (options vs shares)"),
    ("Track2_Behavioral_Archive", "Q3_opt_vs_shr_vol", "forward_prediction", 24, 16, 15, 0, 0, 0, 0, "Refuted Null: 0/24 Holm; close-to-close HAR blip dies under GK HAR-RV OOS (p=0.762)"),
    # --- Track 3: Cross-Section, Event Studies & Regimes (677 tests: 673 fwd, 4 contemp) ---
    ("Track3_CrossSection_Regimes", "P1_Portfolios", "forward_prediction", 32, 5, 0, 0, 0, 0, 0, "Null: 0 BH/Holm weekly quintile portfolio alphas"),
    ("Track3_CrossSection_Regimes", "P1_TieFreePort", "forward_prediction", 3, 1, 0, 0, 0, 0, 0, "Null: 0 BH/Holm tie-free portfolio sort"),
    ("Track3_CrossSection_Regimes", "P1_Weekly_2WayFE", "forward_prediction", 96, 10, 1, 0, 0, 0, 0, "Null: 0 Holm (1 BH hit is negative 4w abn_vol mean reversion)"),
    ("Track3_CrossSection_Regimes", "P1_Weekly_FM", "forward_prediction", 96, 3, 0, 0, 0, 0, 0, "Null: 0/96 BH/Holm Fama-MacBeth weekly panel"),
    ("Track3_CrossSection_Regimes", "P2_Event_48stocks_MatchA_PriceVol", "forward_prediction", 48, 15, 11, 8, 11, 7, 0, "Confounder Expose: Match A +1d volume hits (+0.388, t=9.02) vanish 100% under Match B"),
    ("Track3_CrossSection_Regimes", "P2_Event_48stocks_MatchB_PriceVolContempVol", "forward_prediction", 48, 2, 1, 0, 0, 0, 0, "Null: 0 Holm once contemporaneous volume is matched (+0.024, t=0.71)"),
    ("Track3_CrossSection_Regimes", "P2_Event_SPY_MatchA_PriceVol", "forward_prediction", 27, 1, 0, 0, 0, 0, 0, "Null: 0 BH/Holm SPY matched events (Match A)"),
    ("Track3_CrossSection_Regimes", "P2_Event_SPY_MatchB_PriceVolContempVol", "forward_prediction", 27, 0, 0, 0, 0, 0, 0, "Null: 0/27 raw SPY matched events (Match B)"),
    ("Track3_CrossSection_Regimes", "P3_HetEvent_MatchA_PriceVol", "forward_prediction", 48, 19, 2, 0, 0, 0, 0, "Attenuated/Null: 0 Holm retail vs mega-cap event heterogeneity"),
    ("Track3_CrossSection_Regimes", "P3_HetEvent_MatchB_PriceVolContempVol", "forward_prediction", 48, 10, 2, 0, 2, 0, 0, "Attenuated/Null: 0 Holm under Match B"),
    ("Track3_CrossSection_Regimes", "P3_HetFE_dyn_low_liq", "forward_prediction", 72, 28, 8, 0, 4, 0, 0, "Tier B/Attenuated: 0 Holm; attenuated by asymmetric leverage & post-2021 p>0.10"),
    ("Track3_CrossSection_Regimes", "P3_HetFE_retail_intensity", "forward_prediction", 72, 20, 5, 0, 4, 0, 0, "Tier B/Attenuated: 0 Holm; attenuated by asymmetric leverage & post-2021 p>0.10"),
    ("Track3_CrossSection_Regimes", "P4_Fwd_WF_DM", "forward_prediction", 56, 29, 14, 9, 11, 7, 0, "Degrades OOS: 9/9 Holm & 14/14 BH are negative DM (PCA/GMM hurts forward prediction)"),
    ("Track3_CrossSection_Regimes", "P4_GMM_Contemp_Shift", "behavioral_or_echo_mechanism", 4, 4, 4, 0, 2, 0, 0, "Tier B Contemp Thermometer: OOS 2023-25 GMM separates Stress vs Euphoria (+3.03 VIX pts)"),
    # --- Track 4: OCR Taxonomy, Causal Denoising & Dollar Stakes (198 tests, all forward_prediction) ---
    ("Track4_OCR_Denoising_Stakes", "Exp3_Denoised:Panel8_leadlag_fwd", "forward_prediction", 10, 0, 0, 0, 0, 0, 0, "Null: 0/10 raw denoised Panel-8 forward return lead-lag"),
    ("Track4_OCR_Denoising_Stakes", "Exp3_Denoised:SPY_events_fwd", "forward_prediction", 16, 0, 0, 0, 0, 0, 0, "Null: 0/16 raw denoised SPY drawdown/rebound events"),
    ("Track4_OCR_Denoising_Stakes", "Exp3_Denoised:SPY_horizons_fwd", "forward_prediction", 32, 2, 0, 0, 0, 0, 0, "Null: 0 BH/Holm denoised SPY multi-horizon returns"),
    ("Track4_OCR_Denoising_Stakes", "Exp3_Denoised:SPY_leadlag_fwd", "forward_prediction", 20, 0, 0, 0, 0, 0, 0, "Null: 0/20 raw denoised SPY lead-lag (all pure echo)"),
    ("Track4_OCR_Denoising_Stakes", "Exp3_Denoised:Vol_ALL_WSB_V2_2022_2025", "forward_prediction", 10, 8, 0, 0, 0, 0, 0, "Null: 0 global BH/Holm (2022-25 subsample blip fails full pre-test & OOS)"),
    ("Track4_OCR_Denoising_Stakes", "Exp3_Denoised:Vol_ALL_WSB_V2_full_pretest", "forward_prediction", 10, 6, 0, 0, 0, 0, 0, "Null: 0 global BH/Holm denoised ALL_WSB volatility"),
    ("Track4_OCR_Denoising_Stakes", "Exp3_Denoised:Vol_MARKET_V2_2022_2025", "forward_prediction", 14, 0, 0, 0, 0, 0, 0, "Null: 0/14 raw denoised MARKET volatility (2022-25)"),
    ("Track4_OCR_Denoising_Stakes", "Exp3_Denoised:Vol_MARKET_V2_full_pretest", "forward_prediction", 14, 0, 0, 0, 0, 0, 0, "Null: 0/14 raw denoised MARKET volatility (full pre-test)"),
    ("Track4_OCR_Denoising_Stakes", "Exp4_Dollar:Panel8_dollar_leadlag_fwd", "forward_prediction", 8, 1, 0, 0, 0, 0, 0, "Null: 0 BH/Holm whale/dollar-weighted Panel-8 forward returns"),
    ("Track4_OCR_Denoising_Stakes", "Exp4_Dollar:SPY_dollar_horizons_fwd", "forward_prediction", 24, 0, 0, 0, 0, 0, 0, "Null: 0/24 raw dollar-weighted SPY multi-horizon returns"),
    ("Track4_OCR_Denoising_Stakes", "Exp4_Dollar:SPY_dollar_leadlag_fwd", "forward_prediction", 12, 0, 0, 0, 0, 0, 0, "Null: 0/12 raw dollar-weighted SPY lead-lag (all pure echo)"),
    ("Track4_OCR_Denoising_Stakes", "Exp4_Dollar:Vol_dollar_2022_2025", "forward_prediction", 14, 2, 0, 0, 0, 0, 0, "Null: 0 BH/Holm dollar-weighted volatility (2022-25)"),
    ("Track4_OCR_Denoising_Stakes", "Exp4_Dollar:Vol_dollar_full_pretest", "forward_prediction", 14, 0, 0, 0, 0, 0, 0, "Null: 0/14 raw dollar-weighted volatility (full pre-test)"),
]


def build_global_multiplicity_ledger() -> pd.DataFrame:
    """Return the exact 7,242-hypothesis unified multiplicity ledger across all 4 exploration tracks."""
    cols = [
        "track",
        "subfamily",
        "hypothesis_type",
        "n_tests",
        "n_raw_lt05",
        "n_bh_lt05",
        "n_holm_lt05",
        "n_pooled_bh_lt05",
        "n_pooled_holm_lt05",
        "n_genuine_fwd_improvements",
        "verdict_summary",
    ]
    ledger = pd.DataFrame(GLOBAL_EXPLORATION_LEDGER, columns=cols)
    assert int(ledger["n_tests"].sum()) == 7242, f"Expected 7,242 tests, got {ledger['n_tests'].sum()}"
    return ledger


# ---------------------------------------------------------------------------
# Main CLI Entry Point
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate production Behavioral & Archive Forensics CSVs.")
    p.add_argument("--repo", default=str(REPO_ROOT), help="Path to repository root.")
    p.add_argument("--out", default=str(REPO_ROOT / "results/deep_exploration"), help="Output directory for CSVs.")
    p.add_argument("--n-shifts", type=int, default=500, help="Circular shifts for removed-post lead-lag verdicts.")
    return p


def main(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    args = build_parser().parse_args(argv)
    repo = Path(args.repo)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1/6 Loading strictly pre-test (< 2025-11-01) posts, prices, VIX, and single-pass OCR...", flush=True)
    df_base, spy, vix, stock_panels = load_pretest_data(repo)
    df = scan_ocr_once(df_base, repo)
    print(f"    Loaded {len(df):,} pre-test posts (max date {df['trade_date'].max().date()}) in {time.perf_counter() - t0:.1f}s.", flush=True)

    t1 = time.perf_counter()
    print("2/6 Computing transmission_inversion.csv...", flush=True)
    t_trans = run_transmission_inversion(df, spy, stock_panels)
    t_trans.to_csv(out_dir / "transmission_inversion.csv", index=False)
    print(f"    Wrote transmission_inversion.csv ({len(t_trans)} rows) in {time.perf_counter() - t1:.1f}s.", flush=True)

    t2 = time.perf_counter()
    print("3/6 Computing options_0dte_and_clock.csv...", flush=True)
    t_opt = run_options_0dte_and_clock(df, spy)
    t_opt.to_csv(out_dir / "options_0dte_and_clock.csv", index=False)
    print(f"    Wrote options_0dte_and_clock.csv ({len(t_opt)} rows) in {time.perf_counter() - t2:.1f}s.", flush=True)

    t3 = time.perf_counter()
    print("4/6 Computing reporting_delay_clean.csv...", flush=True)
    t_del = run_reporting_delay(df, spy, stock_panels)
    t_del.to_csv(out_dir / "reporting_delay_clean.csv", index=False)
    print(f"    Wrote reporting_delay_clean.csv ({len(t_del)} rows) in {time.perf_counter() - t3:.1f}s.", flush=True)

    t4 = time.perf_counter()
    print("5/6 Computing archive_forensics_and_removed.csv...", flush=True)
    t_arch = run_archive_forensics_and_removed(df, spy, vix, stock_panels, repo, n_shifts=args.n_shifts)
    t_arch.to_csv(out_dir / "archive_forensics_and_removed.csv", index=False)
    print(f"    Wrote archive_forensics_and_removed.csv ({len(t_arch)} rows) in {time.perf_counter() - t4:.1f}s.", flush=True)

    t5 = time.perf_counter()
    print("6/6 Writing global_multiplicity_ledger.csv...", flush=True)
    t_led = build_global_multiplicity_ledger()
    t_led.to_csv(out_dir / "global_multiplicity_ledger.csv", index=False)
    print(f"    Wrote global_multiplicity_ledger.csv ({len(t_led)} rows, {t_led['n_tests'].sum():,} total hypotheses) in {time.perf_counter() - t5:.2f}s.", flush=True)

    print(f"ALL DONE in {time.perf_counter() - t0:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
