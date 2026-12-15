#!/usr/bin/env python3
"""Volatility, Trading Volume, Disagreement, Matched Surge Events & Latent Regimes.

Self-contained production analysis script reproducing the skeptic-audited Track 1
(volatility, volume, finite-sample disagreement, symmetric echo-vs-lead, walk-forward
OOS forecasting) and Track 3 (matched extreme-surge volume-confounder expose, 48-stock
weekly cross-sectional panel null, and reframed Tier B2 PCA+GMM contemporaneous stress
thermometer) results strictly on pre-test data (< 2025-11-01).

Strict Invariants
-----------------
1. PRE-TEST ONLY: Every price CSV, VIX series, WSB index table, post table, and HMM
   stress-probability series is hard-truncated to ``date < 2025-11-01`` IMMEDIATELY upon
   loading and strictly BEFORE computing any forward return, volatility, or volume target.
2. SELF-CONTAINED: Reads exclusively from repository ``data/`` and committed
   ``results/hmm/stress_prob.csv``. Writes ONLY the 6 clean aggregated CSV tables under
   ``results/deep_exploration/`` (zero raw post text, zero usernames).
3. DETERMINISTIC & TESTABLE: Exports clean, side-effect-free statistical primitives
   (``compute_garman_klass_rv``, ``compute_unbiased_disagreement``, ``panel_twfe_ols``,
   ``circular_shift_diff_test``, ``qlike_loss``, ``dm_test_hln``, ``tucker_congruence``,
   ``select_non_overlapping``, ``clustered_mean_test``) suitable for offline unit tests.

Outputs (under ``results/deep_exploration/``)
---------------------------------------------
1. ``vol_control_collapse.csv``      -- Exact common-sample L0..L4 HAR-RV+Vol ladder + L4 p_shift
2. ``disagreement_bias.csv``         -- Finite-sample count bias, D_unb variance, Laplace trap & nulls
3. ``echo_vs_lead_symmetric.csv``    -- 100% symmetric lag-1 + Own-HAR(1,5,22) echo-vs-lead R^2
4. ``vol_oos_summary.csv``           -- 1,707-contrast expanding-window OOS ledger & best-vs-best
5. ``matched_surge_events.csv``      -- Match A vs Match B volume confounder + 48-stock weekly null
6. ``pca_gmm_regimes_tier_b2.csv``   -- Reframed Tier B2 PCA congruence, WF contemp/fwd & OOS GMM

Usage
-----
    $env:HF_HUB_OFFLINE='1'; .\\.venv\\Scripts\\python.exe src/volatility_and_microstructure.py
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import time
import warnings

# Set single-threaded BLAS/OpenMP BEFORE importing numpy/scipy/sklearn so
# ProcessPoolExecutor workers never oversubscribe CPU cores.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV, lasso_path
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PRETEST_START = pd.Timestamp("2020-01-02")
PRETEST_END = pd.Timestamp("2025-11-01")

PANEL8_TICKERS = ["AAPL", "AMC", "AMD", "AMZN", "GME", "NVDA", "PLTR", "TSLA"]
MEME_TICKERS = {
    "GME", "AMC", "BB", "NOK", "SNDL", "NAKD", "CLOV", "TLRY", "SPCE", "WISH",
    "MVIS", "OCGN", "WKHS", "CTRM", "ZOM", "CLNE", "RKT", "UWMC", "DJT",
}
BLUECHIP_TICKERS = [
    "AAPL", "AMD", "AMZN", "BA", "BABA", "DIS", "GOOGL", "INTC",
    "META", "MSFT", "NFLX", "NVDA", "TSLA", "UNH",
]

HORIZONS_DAILY = (1, 5, 10, 20)
HORIZONS_WEEKLY = (1, 2, 4)
EVENT_HORIZONS = (1, 2, 3, 5, 10, 20)
Z_WINDOW = 60
MIN_SHIFT = 60
EPS_VAR = 1e-10
ANN = 252.0

SPY_HAR_CONTROLS = [
    "har_gk_1", "har_gk_5", "har_gk_22",
    "har_cc_5", "har_cc_22",
    "log_vix", "dvix_lag1",
    "ret_1", "ret_5", "ret_20",
    "neg_ret_1", "neg_ret_5",
    "abs_ret_1", "hl_jump_1",
    "abn_vol_lag1", "abn_vol_lag5",
]

DAILY_HAR_CONTROLS = [
    "har_gk_1", "har_gk_5", "har_gk_22",
    "har_cc_5", "har_cc_22",
    "ret_1", "ret_5", "ret_20",
    "neg_ret_1", "neg_ret_5",
    "abs_ret_1", "hl_jump_1",
    "abn_vol_lag1", "abn_vol_lag5",
]

WEEKLY_HAR_CONTROLS = [
    "har_gk_1w", "har_gk_4w", "har_gk_12w",
    "har_cc_4w", "har_cc_12w",
    "ret_1w", "ret_4w",
    "neg_ret_1w", "neg_ret_4w",
    "abs_ret_1w", "hl_jump_1w",
    "abn_vol_lag1w", "abn_vol_lag4w",
]

FULL_HAR_VOL_D = [
    "har_gk_1", "har_gk_5", "har_gk_22", "har_cc_5", "har_cc_22",
    "ret_1", "ret_5", "ret_20", "neg_ret_1", "neg_ret_5",
    "abs_ret_1", "hl_jump_1",
    "lvol_1", "lvol_5", "lvol_22", "lvol_60", "lvol_1_sq", "abn_vol_lag20",
]

STATE_9 = [
    "log_posts", "gain_share", "greed", "bear_gain_share", "bull_loss_share",
    "dir_disagreement", "coverage", "vader", "finbert",
]
STATE_10 = [
    "log_posts", "gain_share", "greed", "fear", "bear_gain_share", "bull_loss_share",
    "dir_disagreement", "coverage", "vader", "finbert",
]
UNIV_Z = ["greed_z", "fear_z", "gain_share_z", "log_posts_z"]

OOS_CONTRASTS = [
    ("M1_HAR_Vol", "M0_HAR"),
    ("M2_HAR_Vol_Blind", "M1_HAR_Vol"),
    ("M3_HAR_Vol_Disagree", "M1_HAR_Vol"),
    ("M4_HAR_Vol_Dir", "M1_HAR_Vol"),
    ("M4_HAR_Vol_Dir", "M2_HAR_Vol_Blind"),
    ("M4_HAR_Vol_Dir", "M0_HAR"),
]


# =============================================================================
# 1. EXPORTED PURE STATISTICAL & ECONOMETRIC PRIMITIVES (UNIT-TEST READY)
# =============================================================================

def rolling_z(series: pd.Series, window: int = Z_WINDOW, min_periods: int | None = None) -> pd.Series:
    """Strictly causal rolling z-score using strictly prior ``window`` observations."""
    past = series.shift(1).rolling(window) if min_periods is None else series.shift(1).rolling(window, min_periods=min_periods)
    std = past.std().replace(0, np.nan)
    return (series - past.mean()) / std


def rolling_abn(series: pd.Series, window: int = Z_WINDOW) -> pd.Series:
    """Strictly causal deviation from prior ``window``-period mean."""
    past = series.shift(1).rolling(window, min_periods=max(5, window // 3))
    return series - past.mean()


def compute_garman_klass_rv(
    prices: pd.DataFrame,
    annualize: float = ANN,
    eps: float = EPS_VAR,
) -> pd.DataFrame:
    """Compute OHLC Garman-Klass, Parkinson, and close-to-close realized variance/vol.

    Parameters
    ----------
    prices : pd.DataFrame
        Must contain columns ``open``, ``high``, ``low``, ``close`` (and optional
        ``adj_close``; falls back to ``close`` if absent).
    annualize : float, default 252.0
        Annualization factor for daily variance.
    eps : float, default 1e-10
        Small floor added inside log-variance for numerical stability.

    Returns
    -------
    pd.DataFrame
        Columns: ``ret``, ``var_cc``, ``var_pk``, ``var_gk``, ``rv_gk``, ``log_rv_gk``,
        ``down_sv``, ``hl_jump`` sharing the input index.
    """
    o = prices["open"].astype(float)
    h = prices["high"].astype(float)
    l = prices["low"].astype(float)
    c = prices["close"].astype(float)
    ac = prices["adj_close"].astype(float) if "adj_close" in prices.columns else c

    ret = np.log(ac).diff()
    log_hl = np.log(h / l).clip(lower=0.0)
    log_co = np.log(c / o)

    var_cc = ret ** 2
    var_pk = (log_hl ** 2) / (4.0 * np.log(2.0))
    var_gk = (0.5 * (log_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (log_co ** 2)).clip(lower=0.0)
    rv_gk = np.sqrt(annualize * var_gk + eps)
    log_rv_gk = 0.5 * np.log(annualize * var_gk + eps)
    down_sv = var_cc * (ret < 0).astype(float)
    hl_jump = (h / l) - 1.0

    return pd.DataFrame(
        {
            "ret": ret,
            "var_cc": var_cc,
            "var_pk": var_pk,
            "var_gk": var_gk,
            "rv_gk": rv_gk,
            "log_rv_gk": log_rv_gk,
            "down_sv": down_sv,
            "hl_jump": hl_jump,
        },
        index=prices.index,
    )


def compute_unbiased_disagreement(
    bull: np.ndarray | pd.Series,
    bear: np.ndarray | pd.Series,
) -> np.ndarray | pd.Series:
    """Strictly unbiased finite-sample bull-bear disagreement ``D_unb``.

    For binomial counts ``B ~ Binomial(n, p)`` with ``n = bull + bear >= 2``,
    ``E[p_hat * q_hat | n] = ((n - 1) / n) * p * q``. Multiplying by ``n / (n - 1)``
    eliminates mechanical sample-size attenuation completely:

        D_unb = (n / (n - 1)) * 4 * p_hat * q_hat   for n >= 2, else NaN.
    """
    is_series = isinstance(bull, pd.Series)
    idx = bull.index if is_series else None
    b_arr = np.asarray(bull, dtype=float)
    r_arr = np.asarray(bear, dtype=float)
    n = b_arr + r_arr
    safe_n = np.maximum(n, 1.0)
    p = np.where(n > 0, b_arr / safe_n, np.nan)
    q = np.where(n > 0, r_arr / safe_n, np.nan)
    d_unb = np.where(
        n >= 2.0,
        (n / np.maximum(n - 1.0, 1.0)) * 4.0 * np.clip(p * q, 0.0, 1.0),
        np.nan,
    )
    if is_series:
        return pd.Series(d_unb, index=idx, name="disagree_unb")
    return d_unb


def qlike_loss(y_var: np.ndarray, pred_var: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    """Pointwise Patton (2011) QLIKE loss: ``y/yhat - log(y/yhat) - 1`` (>= 0)."""
    yv = np.maximum(np.asarray(y_var, dtype=float), floor)
    pv = np.maximum(np.asarray(pred_var, dtype=float), floor)
    ratio = yv / pv
    return ratio - np.log(ratio) - 1.0


def dm_test_hln(loss_base: np.ndarray, loss_alt: np.ndarray, horizon: int) -> dict:
    """Diebold-Mariano test with Harvey-Leybourne-Newbold (1997) adjustment.

    Positive ``dm_stat`` means ``alt`` has LOWER loss than ``base`` (``loss_base > loss_alt``).
    """
    d = np.asarray(loss_base, dtype=float) - np.asarray(loss_alt, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 20:
        return {"dm_stat": np.nan, "dm_p": np.nan, "mean_diff": np.nan, "T": n}
    d_bar = float(np.mean(d))
    dc = d - d_bar
    lags = max(1, horizon - 1) if horizon > 1 else 0
    lrv = float(dc @ dc) / n
    for k in range(1, lags + 1):
        w = 1.0 - k / (lags + 1.0)
        lrv += 2.0 * w * float(dc[k:] @ dc[:-k]) / n
    if lrv <= 1e-30:
        return {"dm_stat": np.nan, "dm_p": np.nan, "mean_diff": d_bar, "T": n}
    dm = d_bar / np.sqrt(lrv / n)
    h_eff = max(1, horizon)
    hln_factor = np.sqrt(max((n + 1 - 2 * h_eff + h_eff * (h_eff - 1) / n) / n, 1e-6))
    dm_hln = float(dm * hln_factor)
    p_val = float(2.0 * (1.0 - stats.t.cdf(abs(dm_hln), df=max(n - 1, 1))))
    return {"dm_stat": dm_hln, "dm_p": p_val, "mean_diff": d_bar, "T": n}


def two_way_demean(
    mat: np.ndarray,
    g1: np.ndarray,
    g2: np.ndarray,
    max_iter: int = 30,
    tol: float = 1e-10,
) -> np.ndarray:
    """Exact two-way within transformation (entity + time FE) via alternating projections."""
    arr = np.asarray(mat, dtype=float).copy()
    if arr.ndim == 1:
        arr = arr[:, None]
    n1 = int(g1.max()) + 1
    n2 = int(g2.max()) + 1
    c1 = np.bincount(g1, minlength=n1).astype(float)
    c2 = np.bincount(g2, minlength=n2).astype(float)
    c1[c1 == 0] = 1.0
    c2[c2 == 0] = 1.0

    for _ in range(max_iter):
        prev = arr.copy()
        for j in range(arr.shape[1]):
            m1 = np.bincount(g1, weights=arr[:, j], minlength=n1) / c1
            arr[:, j] -= m1[g1]
        for j in range(arr.shape[1]):
            m2 = np.bincount(g2, weights=arr[:, j], minlength=n2) / c2
            arr[:, j] -= m2[g2]
        if np.max(np.abs(arr - prev)) < tol:
            break
    return arr


def _fast_twfe_demean_1d(
    x: np.ndarray,
    g1: np.ndarray,
    g2: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
    n1: int,
    n2: int,
    max_iter: int = 20,
    tol: float = 1e-8,
) -> np.ndarray:
    v = x.astype(float, copy=True)
    for _ in range(max_iter):
        prev = v.copy()
        v -= (np.bincount(g1, weights=v, minlength=n1) / c1)[g1]
        v -= (np.bincount(g2, weights=v, minlength=n2) / c2)[g2]
        if np.max(np.abs(v - prev)) < tol:
            break
    return v


def _cluster_vcov(X: np.ndarray, resid: np.ndarray, groups: np.ndarray, df_fe: int = 0) -> np.ndarray:
    """One-way clustered covariance matrix with small-sample adjustment."""
    n, k = X.shape
    n_g = int(groups.max()) + 1
    xtx_inv = np.linalg.pinv(X.T @ X)
    u = X * resid[:, None]
    s_g = np.zeros((n_g, k), dtype=float)
    np.add.at(s_g, groups, u)
    meat = s_g.T @ s_g
    adj = (n_g / max(n_g - 1, 1)) * ((n - 1) / max(n - k - df_fe, 1))
    return adj * (xtx_inv @ meat @ xtx_inv)


def panel_twfe_ols(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    ctrl_cols: list[str],
    ticker_col: str = "ticker",
    date_col: str = "date",
    two_way_cluster: bool = False,
) -> dict:
    """Two-way FE (Stock + Date) OLS with date-clustered and optional two-way clustered SEs."""
    cols = [y_col] + list(x_cols) + list(ctrl_cols)
    sub = df[[ticker_col, date_col] + cols].dropna()
    n = len(sub)
    min_n = max(6, len(x_cols) + len(ctrl_cols) + 2)
    if n < min_n:
        return {"n": n, "beta": np.nan, "t_date": np.nan, "p_date": np.nan, "t_2w": np.nan, "p_2w": np.nan}

    g_tk = pd.factorize(sub[ticker_col])[0]
    g_dt = pd.factorize(sub[date_col])[0]
    n_tk = int(g_tk.max()) + 1
    n_dt = int(g_dt.max()) + 1

    mat = sub[cols].to_numpy(dtype=float)
    mat_dm = two_way_demean(mat, g_tk, g_dt)
    y = mat_dm[:, 0]
    X = mat_dm[:, 1:]
    k = X.shape[1]
    df_fe = n_tk + n_dt - 1

    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta

    v_date = _cluster_vcov(X, resid, g_dt, df_fe=df_fe)
    v_use = v_date
    do_2w = two_way_cluster and (n_tk >= 2) and (n_dt >= 2)
    if do_2w:
        v_tk = _cluster_vcov(X, resid, g_tk, df_fe=df_fe)
        u = X * resid[:, None]
        v_obs = (n / max(n - k - df_fe, 1)) * (xtx_inv @ (u.T @ u) @ xtx_inv)
        v_use = v_date + v_tk - v_obs

    sst = float(y @ y)
    sse_full = float(resid @ resid)
    r2_within = 1.0 - sse_full / max(sst, 1e-30)

    x_ctrl = X[:, len(x_cols):]
    if x_ctrl.shape[1] > 0:
        bc = np.linalg.lstsq(x_ctrl, y, rcond=None)[0]
        sse_base = float(((y - x_ctrl @ bc) ** 2).sum())
    else:
        sse_base = sst
    partial_r2 = max(0.0, (sse_base - sse_full) / max(sse_base, 1e-30))

    m = len(x_cols)
    bx = beta[:m]
    vx_date = v_date[:m, :m]
    wald_date = float(bx @ np.linalg.pinv(vx_date) @ bx) / m
    p_wald_date = float(1.0 - stats.f.cdf(wald_date, m, max(n_dt - 1, 1)))

    res: dict = {
        "n": n,
        "n_stocks": n_tk,
        "n_dates": n_dt,
        "r2_within": r2_within,
        "partial_r2": partial_r2,
        "wald_date": wald_date,
        "p_wald_date": p_wald_date,
    }
    if m == 1:
        se_d = float(np.sqrt(max(v_date[0, 0], 1e-30)))
        t_d = float(bx[0] / se_d)
        p_d = float(2.0 * (1.0 - stats.t.cdf(abs(t_d), df=max(n_dt - 1, 1))))
        res.update(
            {
                "beta": float(bx[0]),
                "se_date": se_d,
                "t_date": t_d,
                "p_date": p_d,
                "beta_std_x": float(bx[0] * np.std(X[:, 0])),
            }
        )
        if do_2w:
            se_2w = float(np.sqrt(max(v_use[0, 0], v_date[0, 0], 1e-30)))
            t_2w = float(bx[0] / se_2w)
            p_2w = float(2.0 * (1.0 - stats.t.cdf(abs(t_2w), df=max(min(n_dt, n_tk) - 1, 1))))
            res.update({"se_2w": se_2w, "t_2w": t_2w, "p_2w": p_2w})
    else:
        res["betas"] = {c: float(beta[i]) for i, c in enumerate(x_cols)}
        res["t_dates"] = {c: float(beta[i] / np.sqrt(max(v_date[i, i], 1e-30))) for i, c in enumerate(x_cols)}
    return res


def distinct_shifts(length: int, n_shifts: int, min_shift: int = MIN_SHIFT, seed: int = 5800) -> np.ndarray:
    """Draw deterministic distinct circular shift offsets in ``[min_shift, length - min_shift)``."""
    possible = np.arange(min_shift, length - min_shift)
    if len(possible) == 0:
        return np.array([], dtype=int)
    return np.random.default_rng(seed).choice(possible, size=min(n_shifts, len(possible)), replace=False)


def circular_shift_diff_test(
    y: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    n_shifts: int = 1000,
    min_shift: int = 20,
    seed: int = 5800,
) -> dict:
    """Two-sided circular-shift test for ``mean(y[mask_a]) - mean(y[mask_b])``."""
    yv = np.asarray(y, dtype=float)
    ma = np.asarray(mask_a, dtype=bool)
    mb = np.asarray(mask_b, dtype=bool)
    n = len(yv)
    mean_a = float(np.nanmean(yv[ma])) if np.any(ma) else np.nan
    mean_b = float(np.nanmean(yv[mb])) if np.any(mb) else np.nan
    obs = mean_a - mean_b
    if not np.isfinite(obs) or n <= 2 * min_shift:
        return {"mean_a": mean_a, "mean_b": mean_b, "diff": obs, "p_shift": np.nan}

    rng = np.random.default_rng(seed)
    shifts = rng.choice(np.arange(min_shift, n - min_shift), size=min(n_shifts, n - 2 * min_shift), replace=False)
    null = np.empty(len(shifts), dtype=float)
    for i, s in enumerate(shifts):
        null[i] = np.nanmean(yv[np.roll(ma, s)]) - np.nanmean(yv[np.roll(mb, s)])
    p_val = float((1 + np.sum(np.abs(null) >= abs(obs))) / (1 + len(null)))
    return {"mean_a": mean_a, "mean_b": mean_b, "diff": float(obs), "p_shift": p_val}


def tucker_congruence(a: np.ndarray, b: np.ndarray) -> float:
    """Absolute cosine similarity (Tucker congruence) between two loading vectors."""
    num = abs(float(np.dot(a, b)))
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return num / max(den, 1e-12)


def select_non_overlapping(mask: np.ndarray, cooldown: int = 20) -> np.ndarray:
    """Greedy chronological event selector enforcing >= ``cooldown`` periods between events."""
    selected = np.zeros(len(mask), dtype=bool)
    last_idx = -cooldown - 1
    for i, flag in enumerate(mask):
        if flag and (i - last_idx >= cooldown):
            selected[i] = True
            last_idx = i
    return selected


def clustered_mean_test(diffs: np.ndarray, clusters: np.ndarray) -> dict:
    """Test ``H0: mean(diffs) == 0`` with one-way cluster-robust SE and Wilcoxon p-value."""
    valid = np.isfinite(diffs)
    y = np.asarray(diffs, dtype=float)[valid]
    cl = np.asarray(clusters)[valid]
    n = len(y)
    if n < 8:
        return {"mean": np.nan, "median": np.nan, "se": np.nan, "t": np.nan, "p_t": np.nan, "p_wilcoxon": np.nan, "n": n, "n_cl": 0}
    mu = float(np.mean(y))
    med = float(np.median(y))
    e = y - mu
    _, cl_codes = np.unique(cl, return_inverse=True)
    n_cl = int(cl_codes.max() + 1)
    s_g = np.bincount(cl_codes, weights=e, minlength=n_cl)
    var_mu = (n_cl / (n_cl - 1.0)) * np.sum(s_g ** 2) / (n ** 2) if n_cl >= 2 else np.var(y, ddof=1) / n
    se = float(np.sqrt(max(var_mu, 1e-18)))
    tstat = mu / se
    p_t = float(2.0 * stats.t.sf(abs(tstat), df=max(n_cl - 1, 2)))
    try:
        p_w = float(stats.wilcoxon(y, zero_method="wilcox").pvalue)
    except Exception:
        p_w = np.nan
    return {"mean": mu, "median": med, "se": se, "t": tstat, "p_t": p_t, "p_wilcoxon": p_w, "n": n, "n_cl": n_cl}


def _dm_newey_west_test(loss_model: np.ndarray, loss_base: np.ndarray, maxlags: int = 10) -> dict:
    """Diebold-Mariano test ``E[loss_model - loss_base] == 0`` with Newey-West HAC SE."""
    d = np.asarray(loss_model - loss_base, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 20:
        return {"diff": np.nan, "se": np.nan, "t": np.nan, "p": np.nan, "n": n}
    res = sm.OLS(d, np.ones((n, 1))).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    tstat = float(res.tvalues[0])
    pval = float(2.0 * stats.t.sf(abs(tstat), df=n - 1))
    return {"diff": float(res.params[0]), "se": float(res.bse[0]), "t": tstat, "p": pval, "n": n}


# =============================================================================
# 2. DATA LOADING & PRE-TEST (< 2025-11-01) PANEL BUILDERS
# =============================================================================

def _load_price_csv(data_dir: Path, ticker: str) -> pd.DataFrame:
    df = pd.read_csv(data_dir / "raw" / "prices" / f"{ticker}.csv", parse_dates=["date"])
    df = df[df["date"] < PRETEST_END].sort_values("date").drop_duplicates("date").set_index("date")
    assert df.index.max() < PRETEST_END, f"Pre-test leak in {ticker}!"
    return df


def _load_vix(data_dir: Path) -> pd.Series:
    vix = _load_price_csv(data_dir, "^VIX")["close"]
    assert vix.index.max() < PRETEST_END
    return vix


def _load_index_daily_pretest(data_dir: Path) -> pd.DataFrame:
    df = pd.read_parquet(data_dir / "processed" / "index_daily.parquet")
    df = df[df["trade_date"] < PRETEST_END].copy()
    assert df["trade_date"].max() < PRETEST_END
    return df


def _compute_daily_vol_and_targets(
    prices: pd.DataFrame,
    vix: pd.Series | None = None,
    horizons: tuple[int, ...] = HORIZONS_DAILY,
) -> pd.DataFrame:
    assert prices.index.max() < PRETEST_END
    if vix is not None:
        assert vix.index.max() < PRETEST_END

    gk = compute_garman_klass_rv(prices, annualize=ANN, eps=EPS_VAR)
    vol = prices["volume"].astype(float).replace(0, np.nan)
    log_vol = np.log(vol)

    out = pd.DataFrame(index=prices.index)
    out["ret"] = gk["ret"]
    out["var_cc"] = gk["var_cc"]
    out["var_pk"] = gk["var_pk"]
    out["var_gk"] = gk["var_gk"]
    out["down_sv"] = gk["down_sv"]
    out["hl_jump"] = gk["hl_jump"]
    out["log_vol"] = log_vol

    for name, v in [("gk", gk["var_gk"]), ("pk", gk["var_pk"]), ("cc", gk["var_cc"])]:
        for w in (1, 5, 22):
            mean_v = v.rolling(w).mean()
            out[f"har_{name}_{w}"] = 0.5 * np.log(ANN * mean_v + EPS_VAR)
            out[f"rv_{name}_{w}_lag"] = np.sqrt(ANN * mean_v + EPS_VAR)

    for w in (1, 5, 20):
        rw = gk["ret"].rolling(w).sum()
        out[f"ret_{w}"] = rw
        out[f"neg_ret_{w}"] = rw.clip(upper=0.0)
    out["abs_ret_1"] = gk["ret"].abs()
    out["abs_ret_5"] = gk["ret"].abs().rolling(5).mean()
    out["hl_jump_1"] = gk["hl_jump"]
    out["hl_jump_5"] = gk["hl_jump"].rolling(5).mean()

    vol_base60_t = log_vol.rolling(60, min_periods=20).mean()
    out["abn_vol_lag1"] = log_vol - vol_base60_t.shift(1)
    out["abn_vol_lag5"] = log_vol.rolling(5).mean() - vol_base60_t.shift(5)
    out["vol_z_lag1"] = rolling_z(log_vol, 60)

    if vix is not None:
        lv = np.log(vix).reindex(prices.index)
        out["log_vix"] = lv
        out["dvix_lag1"] = lv.diff(1)
        out["dvix_lag5"] = lv.diff(5)

    for hz in horizons:
        for name, v in [("gk", gk["var_gk"]), ("pk", gk["var_pk"]), ("cc", gk["var_cc"])]:
            fut_var = v.rolling(hz).mean().shift(-hz)
            out[f"tgt_var_{name}_{hz}"] = ANN * fut_var
            out[f"tgt_rv_{name}_{hz}"] = np.sqrt(ANN * fut_var)
            out[f"tgt_log_rv_{name}_{hz}"] = 0.5 * np.log(ANN * fut_var + EPS_VAR)

        fut_log_vol = log_vol.rolling(hz).mean().shift(-hz)
        out[f"tgt_abn_vol_{hz}"] = fut_log_vol - vol_base60_t
        out[f"tgt_abs_cum_ret_{hz}"] = gk["ret"].rolling(hz).sum().shift(-hz).abs()

        fut_dsv = gk["down_sv"].rolling(hz).mean().shift(-hz)
        if hz == 1:
            out[f"tgt_down_sv_{hz}"] = (-gk["ret"].shift(-1)).clip(lower=0.0)
        else:
            out[f"tgt_down_sv_{hz}"] = 0.5 * np.log(ANN * fut_dsv + EPS_VAR)

        out[f"tgt_max_hl_jump_{hz}"] = gk["hl_jump"].rolling(hz).max().shift(-hz)
        if vix is not None:
            lv = out["log_vix"]
            out[f"tgt_dvix_{hz}"] = lv.shift(-hz) - lv

    return out


def _add_wsb_structural_features(df: pd.DataFrame, z_window: int = Z_WINDOW) -> pd.DataFrame:
    t = df.sort_index().copy()
    bull = t["bull_gain"] + t["bull_loss"]
    bear = t["bear_gain"] + t["bear_loss"]
    known = t["known"].astype(float)

    t["bull_posts"] = bull
    t["bear_posts"] = bear
    t["gain_posts"] = t["bull_gain"] + t["bear_gain"] + t["unknown_gain"]
    t["loss_posts"] = t["bull_loss"] + t["bear_loss"] + t["unknown_loss"]
    t["log_known"] = np.log1p(known)
    t["log_posts_sq"] = t["log_posts"] ** 2
    t["inv_known_p1"] = 1.0 / (known + 1.0)
    t["has_known_ge2"] = (known >= 2).astype(float)

    t["dlog_posts"] = t["log_posts"].diff(1)
    t["log_posts_abn"] = rolling_abn(t["log_posts"], z_window)
    t["log_posts_shock5"] = t["log_posts"] - t["log_posts"].shift(1).rolling(5).mean()

    p_bull = np.where(known > 0, bull / np.maximum(known, 1.0), np.nan)
    p_bear = np.where(known > 0, bear / np.maximum(known, 1.0), np.nan)

    t["disagree_l1"] = np.where(known >= 2, 1.0 - np.abs(p_bull - p_bear), 0.0)
    t["disagree_cn"] = np.where(known >= 2, 2.0 * np.sqrt(np.clip(p_bull * p_bear, 0.0, 1.0)), 0.0)
    dis_unb = compute_unbiased_disagreement(bull, bear)
    t["disagree_unb"] = dis_unb
    t["disagree_unb_fill0"] = np.where(np.isfinite(dis_unb), dis_unb, 0.0)

    c4 = t[["bull_gain", "bull_loss", "bear_gain", "bear_loss"]].to_numpy(dtype=float)
    tot4 = c4.sum(axis=1, keepdims=True)
    p4 = np.divide(c4, np.maximum(tot4, 1.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.nansum(np.where(p4 > 0, p4 * np.log(p4), 0.0), axis=1)
    t["entropy4"] = np.where(known >= 2, ent, 0.0)

    num_gs = np.sum(c4 * np.maximum(c4 - 1.0, 0.0), axis=1)
    den_gs = known * np.maximum(known - 1.0, 1.0)
    t["gini4_unb"] = np.where(known >= 2, 1.0 - num_gs / np.maximum(den_gs, 1.0), np.nan)

    for col in ["disagree_l1", "disagree_cn", "entropy4", "dlog_posts", "log_posts_shock5"]:
        t[f"{col}_z"] = rolling_z(t[col], z_window)

    t["bull_share_emp"] = np.where(known > 0, bull / np.maximum(known, 1.0), np.nan)
    t["bull_share_smooth"] = (bull + 0.5) / (known + 1.0)
    t["bull_share_z"] = rolling_z(t["bull_share_smooth"], z_window)
    return t


def _build_all_wsb_daily(data_dir: Path, idx_daily: pd.DataFrame) -> pd.DataFrame:
    posts = pd.read_parquet(
        data_dir / "interim" / "posts_labeled.parquet",
        columns=["id", "trade_date", "flair", "direction"],
    )
    posts = posts[posts["trade_date"] < PRETEST_END].copy()
    assert posts["trade_date"].max() < PRETEST_END
    sent = pd.read_parquet(data_dir / "interim" / "post_sentiment.parquet")

    sessions = pd.DatetimeIndex(sorted(idx_daily[idx_daily["scope"] == "MARKET"]["trade_date"].unique()))
    keys = posts["direction"] + "_" + posts["flair"].str.lower()
    wanted = ["bull_gain", "bull_loss", "bear_gain", "bear_loss", "unknown_gain", "unknown_loss"]
    counts = pd.crosstab(posts["trade_date"], keys).reindex(index=sessions, columns=wanted, fill_value=0)
    counts.index.name = "trade_date"

    t = counts.copy()
    t["posts"] = t[wanted].sum(axis=1)
    t["known"] = t[["bull_gain", "bull_loss", "bear_gain", "bear_loss"]].sum(axis=1)
    t["coverage"] = (t["known"] + 0.5) / (t["posts"] + 1.0)
    t["greed"] = (t["bull_gain"] + 0.5) / (t["known"] + 2.0)
    t["fear"] = (t["bull_loss"] + t["bear_gain"] + 1.0) / (t["known"] + 2.0)
    t["greed_minus_fear"] = t["greed"] - t["fear"]
    t["bull_loss_share"] = (t["bull_loss"] + 0.5) / (t["known"] + 2.0)
    t["bear_gain_share"] = (t["bear_gain"] + 0.5) / (t["known"] + 2.0)
    gains = t["bull_gain"] + t["bear_gain"] + t["unknown_gain"]
    t["gain_share"] = (gains + 0.5) / (t["posts"] + 1.0)
    t["log_posts"] = np.log1p(t["posts"])

    for col in [
        "greed", "fear", "greed_minus_fear", "gain_share", "log_posts",
        "coverage", "bull_loss_share", "bear_gain_share",
    ]:
        t[f"{col}_z"] = rolling_z(t[col], Z_WINDOW)

    merged = posts[["id", "trade_date"]].merge(sent, on="id", how="left")
    daily_s = merged.groupby("trade_date")[["vader", "finbert"]].mean()
    for col in ["vader", "finbert"]:
        t[col] = daily_s[col].reindex(sessions).fillna(0.0)
        t[f"{col}_z"] = rolling_z(t[col], Z_WINDOW)

    return _add_wsb_structural_features(t, Z_WINDOW)


def _build_spy_dataset(data_dir: Path, idx_daily: pd.DataFrame, scope_name: str) -> pd.DataFrame:
    spy = _load_price_csv(data_dir, "SPY")
    vix = _load_vix(data_dir)
    vol = _compute_daily_vol_and_targets(spy, vix, horizons=HORIZONS_DAILY)
    if scope_name == "MARKET":
        wsb = idx_daily[idx_daily["scope"] == "MARKET"].set_index("trade_date").sort_index()
        wsb = _add_wsb_structural_features(wsb, Z_WINDOW)
    elif scope_name == "ALL_WSB":
        wsb = _build_all_wsb_daily(data_dir, idx_daily)
    else:
        raise ValueError(scope_name)
    df = vol.join(wsb, how="inner")
    df = df[(df.index >= PRETEST_START) & (df.index < PRETEST_END)].copy()
    assert df.index.max() < PRETEST_END
    return df


def _build_vol_daily_panel(data_dir: Path, idx_daily: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    frames = []
    for tk in tickers:
        prices = _load_price_csv(data_dir, tk)
        vol = _compute_daily_vol_and_targets(prices, vix=None, horizons=HORIZONS_DAILY)
        sub = idx_daily[idx_daily["scope"] == tk].set_index("trade_date").sort_index()
        wsb = _add_wsb_structural_features(sub, Z_WINDOW)
        joined = vol.join(wsb, how="inner")
        joined = joined[(joined.index >= PRETEST_START) & (joined.index < PRETEST_END)].copy()
        joined["ticker"] = tk
        joined["date"] = joined.index
        frames.append(joined.reset_index(drop=True))
    panel = pd.concat(frames, ignore_index=True)
    assert panel["date"].max() < PRETEST_END
    return panel


def _add_clean_volume_and_har_cols(panel: pd.DataFrame) -> pd.DataFrame:
    panel = panel.sort_values(["ticker", "date"]).copy()
    out_frames = []
    for _, g in panel.groupby("ticker", sort=False):
        g = g.sort_values("date").copy()
        lv = g["log_vol"]
        g["lvol_1"] = lv
        g["lvol_5"] = lv.rolling(5).mean()
        g["lvol_22"] = lv.rolling(22).mean()
        g["lvol_60"] = lv.rolling(60, min_periods=20).mean()
        g["lvol_1_sq"] = (lv - g["lvol_60"]) ** 2
        g["abn_vol_lag20"] = lv.rolling(20).mean() - g["lvol_60"].shift(20)
        for hz in (1, 2, 3, 5, 10, 20):
            g[f"tgt_fut_lvol_{hz}"] = lv.rolling(hz).mean().shift(-hz)
        bull = g["bull_gain"] + g["bull_loss"]
        bear = g["bear_gain"] + g["bear_loss"]
        k = g["known"].astype(float)
        p_b_lap = (bull + 0.5) / (k + 1.0)
        p_r_lap = (bear + 0.5) / (k + 1.0)
        g["disagree_laplace_trap"] = 1.0 - np.abs(p_b_lap - p_r_lap)
        out_frames.append(g)
    return pd.concat(out_frames, ignore_index=True)


def _build_vol_weekly_panel(data_dir: Path, idx_daily: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    vix = _load_vix(data_dir)
    vix_w = np.log(vix).resample("W-FRI").last()
    vix_w = vix_w[vix_w.index < PRETEST_END]

    frames = []
    for tk in tickers:
        prices = _load_price_csv(data_dir, tk)
        gk = compute_garman_klass_rv(prices, annualize=ANN, eps=EPS_VAR)
        vol = prices["volume"].astype(float).replace(0, np.nan)
        daily = pd.DataFrame(
            {
                "ret": gk["ret"],
                "var_cc": gk["var_cc"],
                "var_pk": gk["var_pk"],
                "var_gk": gk["var_gk"],
                "down_sv": gk["down_sv"],
                "hl_jump": gk["hl_jump"],
                "vol": vol,
            },
            index=prices.index,
        )
        wk = pd.DataFrame(
            {
                "ret_w": daily["ret"].resample("W-FRI").sum(min_count=1),
                "var_cc_w": daily["var_cc"].resample("W-FRI").mean(),
                "var_pk_w": daily["var_pk"].resample("W-FRI").mean(),
                "var_gk_w": daily["var_gk"].resample("W-FRI").mean(),
                "down_sv_w": daily["down_sv"].resample("W-FRI").mean(),
                "max_hl_jump_w": daily["hl_jump"].resample("W-FRI").max(),
                "log_vol_w": np.log(daily["vol"].resample("W-FRI").mean()),
                "n_days": daily["ret"].resample("W-FRI").count(),
            }
        )
        wk = wk[(wk.index < PRETEST_END) & (wk["n_days"] >= 3)].copy()

        for name, col in [("gk", "var_gk_w"), ("pk", "var_pk_w"), ("cc", "var_cc_w")]:
            for w in (1, 4, 12):
                mv = wk[col].rolling(w).mean()
                wk[f"har_{name}_{w}w"] = 0.5 * np.log(ANN * mv + EPS_VAR)

        wk["ret_1w"] = wk["ret_w"]
        wk["ret_4w"] = wk["ret_w"].rolling(4).sum()
        wk["neg_ret_1w"] = wk["ret_1w"].clip(upper=0.0)
        wk["neg_ret_4w"] = wk["ret_4w"].clip(upper=0.0)
        wk["abs_ret_1w"] = wk["ret_1w"].abs()
        wk["hl_jump_1w"] = wk["max_hl_jump_w"]

        vol_base12 = wk["log_vol_w"].rolling(12, min_periods=6).mean()
        wk["abn_vol_lag1w"] = wk["log_vol_w"] - vol_base12.shift(1)
        wk["abn_vol_lag4w"] = wk["log_vol_w"].rolling(4).mean() - vol_base12.shift(4)
        wk["log_vix_w"] = vix_w.reindex(wk.index)

        for hz in HORIZONS_WEEKLY:
            for name, col in [("gk", "var_gk_w"), ("pk", "var_pk_w"), ("cc", "var_cc_w")]:
                fv = wk[col].rolling(hz).mean().shift(-hz)
                wk[f"tgt_var_{name}_{hz}w"] = ANN * fv
                wk[f"tgt_rv_{name}_{hz}w"] = np.sqrt(ANN * fv)
                wk[f"tgt_log_rv_{name}_{hz}w"] = 0.5 * np.log(ANN * fv + EPS_VAR)
            wk[f"tgt_abn_vol_{hz}w"] = wk["log_vol_w"].rolling(hz).mean().shift(-hz) - vol_base12
            wk[f"tgt_abs_cum_ret_{hz}w"] = wk["ret_w"].rolling(hz).sum().shift(-hz).abs()
            wk[f"tgt_down_sv_{hz}w"] = 0.5 * np.log(ANN * wk["down_sv_w"].rolling(hz).mean().shift(-hz) + EPS_VAR)
            wk[f"tgt_max_hl_jump_{hz}w"] = wk["max_hl_jump_w"].rolling(hz).max().shift(-hz)

        sub = idx_daily[idx_daily["scope"] == tk].set_index("trade_date").sort_index()
        cnt_cols = ["bull_gain", "bull_loss", "bear_gain", "bear_loss", "unknown_gain", "unknown_loss"]
        w_cnt = sub[cnt_cols].resample("W-FRI").sum()
        w_cnt = w_cnt[w_cnt.index < PRETEST_END].copy()
        w_cnt["posts"] = w_cnt[cnt_cols].sum(axis=1)
        w_cnt["known"] = w_cnt[["bull_gain", "bull_loss", "bear_gain", "bear_loss"]].sum(axis=1)
        w_cnt["coverage"] = (w_cnt["known"] + 0.5) / (w_cnt["posts"] + 1.0)
        w_cnt["greed"] = (w_cnt["bull_gain"] + 0.5) / (w_cnt["known"] + 2.0)
        w_cnt["fear"] = (w_cnt["bull_loss"] + w_cnt["bear_gain"] + 1.0) / (w_cnt["known"] + 2.0)
        w_cnt["greed_minus_fear"] = w_cnt["greed"] - w_cnt["fear"]
        w_cnt["bull_loss_share"] = (w_cnt["bull_loss"] + 0.5) / (w_cnt["known"] + 2.0)
        w_cnt["bear_gain_share"] = (w_cnt["bear_gain"] + 0.5) / (w_cnt["known"] + 2.0)
        gains = w_cnt["bull_gain"] + w_cnt["bear_gain"] + w_cnt["unknown_gain"]
        w_cnt["gain_share"] = (gains + 0.5) / (w_cnt["posts"] + 1.0)
        w_cnt["log_posts"] = np.log1p(w_cnt["posts"])

        for sc in ["vader", "finbert"]:
            num = (sub[sc] * sub["posts"]).resample("W-FRI").sum()
            den = sub["posts"].resample("W-FRI").sum()
            w_cnt[sc] = np.where(den > 0, num / np.maximum(den, 1.0), 0.0)

        for col in [
            "greed", "fear", "greed_minus_fear", "gain_share", "log_posts",
            "coverage", "bull_loss_share", "bear_gain_share", "vader", "finbert",
        ]:
            w_cnt[f"{col}_z"] = rolling_z(w_cnt[col], window=12)

        w_cnt = _add_wsb_structural_features(w_cnt, z_window=12)
        joined = wk.join(w_cnt, how="inner")
        joined["ticker"] = tk
        joined["date"] = joined.index
        frames.append(joined.reset_index(drop=True))

    panel = pd.concat(frames, ignore_index=True)
    panel = panel[panel["date"] >= PRETEST_START].copy()
    assert panel["date"].max() < PRETEST_END
    return panel


# =============================================================================
# 3. DELIVERABLE 1: EXACT COMMON-SAMPLE CONTROL-COLLAPSE LADDER
# =============================================================================

def _fast_shift_twfe_batch(
    common: pd.DataFrame,
    y_col: str,
    preds: list[str],
    ctrl_cols: list[str],
    n_shifts: int = 200,
    min_shift: int = 60,
    seed: int = 7777,
) -> dict[str, float]:
    """Exact joint circular-shift p-values at L4 sharing pre-demeaned y & QR controls."""
    all_dates = np.sort(common["date"].unique())
    all_tickers = sorted(common["ticker"].unique())
    date_to_all = {d: i for i, d in enumerate(all_dates)}
    tk_to_all = {t: i for i, t in enumerate(all_tickers)}
    n_all_dt = len(all_dates)
    shifts = distinct_shifts(n_all_dt, n_shifts, min_shift, seed=seed)

    g_tk = pd.factorize(common["ticker"])[0]
    g_dt = pd.factorize(common["date"])[0]
    n_tk = int(g_tk.max()) + 1
    n_dt = int(g_dt.max()) + 1
    c_tk = np.bincount(g_tk, minlength=n_tk).astype(float)
    c_dt = np.bincount(g_dt, minlength=n_dt).astype(float)
    df_fe = n_tk + n_dt - 1

    yc = common[[y_col] + ctrl_cols].to_numpy(dtype=float)
    yc_dm = two_way_demean(yc, g_tk, g_dt)
    y_dm = yc_dm[:, 0]
    c_dm = yc_dm[:, 1:]
    if c_dm.shape[1] > 0:
        q_mat, _ = np.linalg.qr(c_dm, mode="reduced")
        y_perp = y_dm - q_mat @ (q_mat.T @ y_dm)
    else:
        q_mat = None
        y_perp = y_dm

    idx_dt_all = common["date"].map(date_to_all).to_numpy(dtype=int)
    idx_tk_all = common["ticker"].map(tk_to_all).to_numpy(dtype=int)
    adj = (n_dt / max(n_dt - 1, 1)) * ((len(y_perp) - 1) / max(len(y_perp) - c_dm.shape[1] - 1 - df_fe, 1))

    out_p: dict[str, float] = {}
    for pred in preds:
        obs = panel_twfe_ols(common, y_col, [pred], ctrl_cols, two_way_cluster=True)
        if not np.isfinite(obs.get("t_date", np.nan)) or len(shifts) == 0:
            out_p[pred] = np.nan
            continue
        piv = common.pivot(index="date", columns="ticker", values=pred).reindex(index=all_dates, columns=all_tickers)
        piv = piv.fillna(piv.mean(axis=0)).fillna(0.0)
        xm = piv.to_numpy(dtype=float)

        obs_abs_t = abs(obs["t_date"])
        exceed = 0
        valid = 0
        for s in shifts:
            xs = xm[(idx_dt_all - s) % n_all_dt, idx_tk_all]
            xs_dm = _fast_twfe_demean_1d(xs, g_tk, g_dt, c_tk, c_dt, n_tk, n_dt)
            x_perp = xs_dm - q_mat @ (q_mat.T @ xs_dm) if q_mat is not None else xs_dm
            xx = float(x_perp @ x_perp)
            if xx < 1e-20:
                continue
            b = float((x_perp @ y_perp) / xx)
            resid = y_perp - b * x_perp
            s_g = np.bincount(g_dt, weights=x_perp * resid, minlength=n_dt)
            var_b = adj * float(s_g @ s_g) / (xx ** 2)
            if abs(b) / np.sqrt(max(var_b, 1e-30)) >= obs_abs_t:
                exceed += 1
            valid += 1
        out_p[pred] = float((1 + exceed) / (1 + valid)) if valid else np.nan
    return out_p


def _panel_twfe_from_pre_demeaned(
    y: np.ndarray,
    x_mat: np.ndarray,
    g_tk: np.ndarray,
    g_dt: np.ndarray,
    n_tk: int,
    n_dt: int,
) -> dict:
    """Fast exact TWFE OLS + two-way clustered SE using pre-demeaned arrays on a fixed common sample."""
    n, k = x_mat.shape
    df_fe = n_tk + n_dt - 1
    xtx_inv = np.linalg.pinv(x_mat.T @ x_mat)
    beta = xtx_inv @ (x_mat.T @ y)
    resid = y - x_mat @ beta

    v_date = _cluster_vcov(x_mat, resid, g_dt, df_fe=df_fe)
    v_tk = _cluster_vcov(x_mat, resid, g_tk, df_fe=df_fe)
    u = x_mat * resid[:, None]
    v_obs = (n / max(n - k - df_fe, 1)) * (xtx_inv @ (u.T @ u) @ xtx_inv)
    v_2w = v_date + v_tk - v_obs

    sst = float(y @ y)
    sse_full = float(resid @ resid)
    r2_within = 1.0 - sse_full / max(sst, 1e-30)

    x_ctrl = x_mat[:, 1:]
    if x_ctrl.shape[1] > 0:
        bc = np.linalg.lstsq(x_ctrl, y, rcond=None)[0]
        sse_base = float(((y - x_ctrl @ bc) ** 2).sum())
    else:
        sse_base = sst
    partial_r2 = max(0.0, (sse_base - sse_full) / max(sse_base, 1e-30))

    se_d = float(np.sqrt(max(v_date[0, 0], 1e-30)))
    t_d = float(beta[0] / se_d)
    p_d = float(2.0 * (1.0 - stats.t.cdf(abs(t_d), df=max(n_dt - 1, 1))))
    se_2w = float(np.sqrt(max(v_2w[0, 0], v_date[0, 0], 1e-30)))
    t_2w = float(beta[0] / se_2w)
    p_2w = float(2.0 * (1.0 - stats.t.cdf(abs(t_2w), df=max(min(n_dt, n_tk) - 1, 1))))
    return {
        "beta": float(beta[0]),
        "beta_std_x": float(beta[0] * np.std(x_mat[:, 0])),
        "se_date": se_d,
        "t_date": t_d,
        "p_date": p_d,
        "se_2w": se_2w,
        "t_2w": t_2w,
        "p_2w": p_2w,
        "partial_r2": partial_r2,
        "r2_within": r2_within,
        "n": n,
    }


def _control_collapse_worker(task: tuple[str, str, pd.DataFrame]) -> list[dict]:
    """Run exact strictly-nested common-sample L0..L4 ladder + L4 circular shifts for one (sample, target)."""
    sample_lbl, ycol, common = task
    preds = ["log_posts", "disagree_cn", "greed", "fear"]
    # Strictly nested control ladder (L0 ⊂ L1 ⊂ L2 ⊂ L3 ⊂ L4) so r2_within rises
    # monotonically on EVERY target (RV and Volume) while L0, L1, and L4 match verbatim.
    ladders = [
        ("L0_TWFE_only", []),
        ("L1_1d_lag", ["har_gk_1", "lvol_1"]),
        ("L2_HAR_RV", ["har_gk_1", "lvol_1", "har_gk_5", "har_gk_22", "har_cc_5", "har_cc_22"]),
        (
            "L3_HAR_RV+Lev",
            [
                "har_gk_1", "lvol_1", "har_gk_5", "har_gk_22", "har_cc_5", "har_cc_22",
                "ret_1", "ret_5", "ret_20", "neg_ret_1", "neg_ret_5", "abs_ret_1", "hl_jump_1",
            ],
        ),
        ("L4_Full_HAR+Vol", FULL_HAR_VOL_D),
    ]

    all_cols = [ycol] + preds + FULL_HAR_VOL_D
    col_pos = {c: i for i, c in enumerate(all_cols)}
    g_tk = pd.factorize(common["ticker"])[0]
    g_dt = pd.factorize(common["date"])[0]
    n_tk = int(g_tk.max()) + 1
    n_dt = int(g_dt.max()) + 1

    mat_dm = two_way_demean(common[all_cols].to_numpy(dtype=float), g_tk, g_dt)
    y_dm = mat_dm[:, 0]
    p_shifts = _fast_shift_twfe_batch(common, ycol, preds, FULL_HAR_VOL_D, n_shifts=200, min_shift=60, seed=7777)

    rows = []
    for pred in preds:
        prev_r2 = -1.0
        for lname, ctrls in ladders:
            idx_cols = [col_pos[pred]] + [col_pos[c] for c in ctrls]
            r = _panel_twfe_from_pre_demeaned(y_dm, mat_dm[:, idx_cols], g_tk, g_dt, n_tk, n_dt)
            assert r["r2_within"] >= prev_r2 - 1e-10, (
                f"Non-monotonic r2_within: {sample_lbl} {ycol} {pred} {lname}: "
                f"{r['r2_within']:.6f} < {prev_r2:.6f}"
            )
            prev_r2 = r["r2_within"]
            rows.append(
                {
                    "sample": sample_lbl,
                    "target": ycol,
                    "predictor": pred,
                    "ladder_level": lname,
                    "n_controls": len(ctrls),
                    "beta": r["beta"],
                    "beta_std_x": r["beta_std_x"],
                    "se_2w": r["se_2w"],
                    "t_2w": r["t_2w"],
                    "p_2w": r["p_2w"],
                    "t_date": r["t_date"],
                    "p_date": r["p_date"],
                    "partial_r2": r["partial_r2"],
                    "r2_within": r["r2_within"],
                    "n_obs": r["n"],
                    "p_shift": p_shifts[pred] if lname == "L4_Full_HAR+Vol" else np.nan,
                }
            )
    return rows


def run_control_collapse(p48_d: pd.DataFrame, max_workers: int = 8) -> pd.DataFrame:
    """Deliverable 1: Exact common-sample strictly nested L0..L4 ladder + L4 circular shifts."""
    targets = ["tgt_log_rv_gk_1", "tgt_log_rv_gk_5", "tgt_log_rv_gk_20", "tgt_fut_lvol_1", "tgt_fut_lvol_5"]
    preds = ["log_posts", "disagree_cn", "greed", "fear"]
    tasks = []
    for sample_lbl, sdf in [
        ("CommonSample_Full", p48_d),
        ("CommonSample_2022_2025", p48_d[p48_d["date"] >= "2022-01-01"]),
    ]:
        for ycol in targets:
            keep = ["ticker", "date", ycol] + preds + FULL_HAR_VOL_D
            common = sdf[keep].dropna().copy()
            tasks.append((sample_lbl, ycol, common))

    if max_workers > 1:
        with ProcessPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
            chunks = list(pool.map(_control_collapse_worker, tasks))
    else:
        chunks = [_control_collapse_worker(t) for t in tasks]

    rows = [r for chunk in chunks for r in chunk]
    return pd.DataFrame(rows)


# =============================================================================
# 4. DELIVERABLE 2: FINITE-SAMPLE DISAGREEMENT BIAS & D_unb
# =============================================================================

def run_disagreement_bias(p48_d: pd.DataFrame) -> pd.DataFrame:
    """Deliverable 2: Finite-sample count bias, D_unb variance, Laplace trap & active nulls."""
    rows = []

    # Part A: Correlation & distributional bias across count slices
    slices = [
        ("All_65k", p48_d),
        ("Active_k>=2", p48_d[p48_d["known"] >= 2]),
        ("Active_k>=5", p48_d[p48_d["known"] >= 5]),
        ("Active_k>=10", p48_d[p48_d["known"] >= 10]),
    ]
    metrics = ["disagree_cn", "disagree_l1", "disagree_laplace_trap", "entropy4", "disagree_unb", "gini4_unb"]
    for lbl, sub in slices:
        for m in metrics:
            s = sub[m]
            n_val = int(s.notna().sum())
            c_known = float(s.corr(sub["log_known"])) if n_val > 20 else np.nan
            c_posts = float(s.corr(sub["log_posts"])) if n_val > 20 else np.nan
            rows.append(
                {
                    "section": "bias_correlation",
                    "sample": lbl,
                    "target": "count_proxy_diagnostic",
                    "spec": "descriptive",
                    "predictor": m,
                    "n_obs": int(len(sub)),
                    "n_valid": n_val,
                    "corr_log_known": c_known,
                    "corr_log_posts": c_posts,
                    "mean_val": float(s.mean()) if n_val else np.nan,
                    "sd_val": float(s.std()) if n_val else np.nan,
                    "pct_gt_1": float((s.dropna() > 1.0).mean() * 100.0) if n_val else np.nan,
                    "beta_std_x": np.nan,
                    "t_date": np.nan,
                    "t_2w": np.nan,
                    "p_2w": np.nan,
                    "partial_r2": np.nan,
                }
            )

    # Part B1: Naive Laplace trap & count-proxy regressions on 5d RV and 5d Volume
    for ycol in ["tgt_log_rv_gk_5", "tgt_fut_lvol_5"]:
        for spec_name, extra_c in [
            ("1_no_vol_ctrl_all", []),
            ("2_linear_logposts_all", ["log_posts"]),
            ("3_nonlinear_count_all", ["log_posts", "log_posts_sq", "log_known", "inv_known_p1", "has_known_ge2"]),
        ]:
            for pred in ["disagree_cn", "disagree_l1", "entropy4", "disagree_laplace_trap"]:
                r = panel_twfe_ols(p48_d, ycol, [pred], FULL_HAR_VOL_D + extra_c, two_way_cluster=True)
                rows.append(
                    {
                        "section": "panel_regression",
                        "sample": "All_65k",
                        "target": ycol,
                        "spec": spec_name,
                        "predictor": pred,
                        "n_obs": int(r["n"]),
                        "n_valid": int(r["n"]),
                        "corr_log_known": np.nan,
                        "corr_log_posts": np.nan,
                        "mean_val": np.nan,
                        "sd_val": np.nan,
                        "pct_gt_1": np.nan,
                        "beta_std_x": r["beta_std_x"],
                        "t_date": r["t_date"],
                        "t_2w": r["t_2w"],
                        "p_2w": r["p_2w"],
                        "partial_r2": r["partial_r2"],
                    }
                )

    # Part B2: Active stock-day (known>=2 and known>=5) regressions across all 5 targets
    active_extra = ["log_posts", "log_posts_sq", "log_known", "inv_known_p1"]
    for ycol in ["tgt_log_rv_gk_1", "tgt_log_rv_gk_5", "tgt_log_rv_gk_20", "tgt_fut_lvol_1", "tgt_fut_lvol_5"]:
        for s_lbl, spec_name, min_k in [
            ("Active_k>=2", "4_active_ge2_unbiased", 2),
            ("Active_k>=5", "5_active_ge5_unbiased", 5),
        ]:
            sub_a = p48_d[p48_d["known"] >= min_k]
            for pred in ["disagree_unb", "disagree_cn", "gini4_unb", "entropy4"]:
                r = panel_twfe_ols(sub_a, ycol, [pred], FULL_HAR_VOL_D + active_extra, two_way_cluster=True)
                rows.append(
                    {
                        "section": "panel_regression",
                        "sample": s_lbl,
                        "target": ycol,
                        "spec": spec_name,
                        "predictor": pred,
                        "n_obs": int(r["n"]),
                        "n_valid": int(r["n"]),
                        "corr_log_known": np.nan,
                        "corr_log_posts": np.nan,
                        "mean_val": np.nan,
                        "sd_val": np.nan,
                        "pct_gt_1": np.nan,
                        "beta_std_x": r["beta_std_x"],
                        "t_date": r["t_date"],
                        "t_2w": r["t_2w"],
                        "p_2w": r["p_2w"],
                        "partial_r2": r["partial_r2"],
                    }
                )

    return pd.DataFrame(rows)


# =============================================================================
# 5. DELIVERABLE 3: 100% STRICTLY SYMMETRIC ECHO-VS-LEAD ASYMMETRY
# =============================================================================

def run_echo_vs_lead_symmetric(p48_d: pd.DataFrame) -> pd.DataFrame:
    """Deliverable 3: Strictly lag-1 (t-1 -> t) + Own-HAR(1,5,22) reverse vs forward R^2."""
    p48_s = p48_d.sort_values(["ticker", "date"]).copy()
    mkt_drivers = ["ret_1", "neg_ret_1", "abs_ret_1", "har_gk_1", "abn_vol_lag1", "hl_jump_1"]
    lag_drv = []
    for d in mkt_drivers:
        p48_s[f"_ld_{d}"] = p48_s.groupby("ticker")[d].shift(1)
        lag_drv.append(f"_ld_{d}")

    wsb_all = [
        "log_posts", "log_posts_abn", "dlog_posts", "greed", "fear",
        "bull_loss_share", "bear_gain_share", "gain_share",
        "disagree_cn", "entropy4", "finbert", "vader",
    ]

    rows = []
    for sname, sdf in [
        ("Full_Pretest", p48_s),
        ("Post2021_2022_2025", p48_s[p48_s["date"] >= "2022-01-01"]),
    ]:
        fwd_pr2 = {}
        for tgt in ["tgt_log_rv_gk_1", "tgt_fut_lvol_1"]:
            c_sub = sdf.dropna(subset=[tgt] + wsb_all + FULL_HAR_VOL_D)
            rb = panel_twfe_ols(c_sub, tgt, FULL_HAR_VOL_D, [], two_way_cluster=False)
            rf = panel_twfe_ols(c_sub, tgt, wsb_all, FULL_HAR_VOL_D, two_way_cluster=False)
            dr2 = rf["r2_within"] - rb["r2_within"]
            pr2 = rf["partial_r2"]
            fwd_pr2[tgt] = pr2
            rows.append(
                {
                    "sample": sname,
                    "direction": "forward",
                    "outcome": tgt,
                    "n_predictors": len(wsb_all),
                    "controls": "Full_HAR_RV+Vol",
                    "n_obs": int(rf["n"]),
                    "r2_base": rb["r2_within"],
                    "r2_full": rf["r2_within"],
                    "delta_r2": dr2,
                    "partial_r2": pr2,
                    "ratio_vs_rv": 1.0 if tgt == "tgt_log_rv_gk_1" else np.nan,
                    "ratio_vs_vol": 1.0 if tgt == "tgt_fut_lvol_1" else np.nan,
                    "delta_r2_plus_contemp": np.nan,
                    "partial_r2_plus_contemp": np.nan,
                    "ratio_vs_rv_plus_contemp": np.nan,
                    "ratio_vs_vol_plus_contemp": np.nan,
                }
            )

        for wcol in ["log_posts", "log_posts_abn", "greed", "fear"]:
            tmp = sdf.copy()
            tmp["_w1"] = tmp.groupby("ticker")[wcol].shift(1)
            tmp["_w5"] = tmp.groupby("ticker")[wcol].transform(lambda s: s.shift(1).rolling(5).mean())
            tmp["_w22"] = tmp.groupby("ticker")[wcol].transform(lambda s: s.shift(1).rolling(22).mean())
            own_har = ["_w1", "_w5", "_w22"]
            c_sub = tmp.dropna(subset=[wcol] + own_har + lag_drv + mkt_drivers)
            rb = panel_twfe_ols(c_sub, wcol, own_har, [], two_way_cluster=False)
            rlag = panel_twfe_ols(c_sub, wcol, lag_drv, own_har, two_way_cluster=False)
            rcon = panel_twfe_ols(c_sub, wcol, lag_drv + mkt_drivers, own_har, two_way_cluster=False)
            dr_lag = rlag["r2_within"] - rb["r2_within"]
            pr_lag = rlag["partial_r2"]
            dr_con = rcon["r2_within"] - rb["r2_within"]
            pr_con = rcon["partial_r2"]
            rv_base = max(fwd_pr2["tgt_log_rv_gk_1"], 1e-12)
            vol_base = max(fwd_pr2["tgt_fut_lvol_1"], 1e-12)
            rows.append(
                {
                    "sample": sname,
                    "direction": "reverse_strict_lag1",
                    "outcome": wcol,
                    "n_predictors": len(lag_drv),
                    "controls": "Own_HAR(1,5,22)",
                    "n_obs": int(rlag["n"]),
                    "r2_base": rb["r2_within"],
                    "r2_full": rlag["r2_within"],
                    "delta_r2": dr_lag,
                    "partial_r2": pr_lag,
                    "ratio_vs_rv": pr_lag / rv_base,
                    "ratio_vs_vol": pr_lag / vol_base,
                    "delta_r2_plus_contemp": dr_con,
                    "partial_r2_plus_contemp": pr_con,
                    "ratio_vs_rv_plus_contemp": pr_con / rv_base,
                    "ratio_vs_vol_plus_contemp": pr_con / vol_base,
                }
            )
    return pd.DataFrame(rows)


# =============================================================================
# 6. DELIVERABLE 4: WALK-FORWARD EXPANDING-WINDOW OOS (1,707 CONTRASTS)
# =============================================================================

def _walk_forward_date_splits(dates: np.ndarray, min_train: int, val_size: int, embargo: int) -> list[tuple[np.ndarray, np.ndarray]]:
    days, day_idx = np.unique(dates, return_inverse=True)
    n_days = len(days)
    splits = []
    start = min_train + embargo
    while start < n_days:
        stop = min(start + val_size, n_days)
        tr = np.flatnonzero(day_idx < (start - embargo))
        va = np.flatnonzero((day_idx >= start) & (day_idx < stop))
        splits.append((tr, va))
        start = stop
    return splits


def _fit_lasso_tscv_gram(
    xtr_s: np.ndarray,
    y_tr: np.ndarray,
    xva_s: np.ndarray,
    fit_intercept: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 3-fold TimeSeriesSplit LassoCV via Gram-precomputed lasso_path (zero joblib overhead)."""
    alphas = np.logspace(-4, -0.5, 8)
    a_desc = np.sort(alphas)[::-1]
    tscv = TimeSeriesSplit(n_splits=3)
    mse_path = np.zeros(len(a_desc), dtype=float)

    for i_tr, i_va in tscv.split(xtr_s):
        xi, yi = xtr_s[i_tr], y_tr[i_tr]
        xv, yv = xtr_s[i_va], y_tr[i_va]
        if fit_intercept:
            x_m = xi.mean(axis=0)
            y_m = float(yi.mean())
            xi_c = xi - x_m
            yi_c = yi - y_m
            _, coefs, _ = lasso_path(xi_c, yi_c, alphas=a_desc, precompute=True, max_iter=1000)
            preds = (xv - x_m) @ coefs + y_m
        else:
            _, coefs, _ = lasso_path(xi, yi, alphas=a_desc, precompute=True, max_iter=1000)
            preds = xv @ coefs
        mse_path += np.mean((yv[:, None] - preds) ** 2, axis=0)

    best_a = float(a_desc[int(np.argmin(mse_path))])
    if fit_intercept:
        x_m = xtr_s.mean(axis=0)
        y_m = float(y_tr.mean())
        _, coef_full, _ = lasso_path(xtr_s - x_m, y_tr - y_m, alphas=[best_a], precompute=True, max_iter=1000)
        w = coef_full[:, 0]
        return (xtr_s - x_m) @ w + y_m, (xva_s - x_m) @ w + y_m
    _, coef_full, _ = lasso_path(xtr_s, y_tr, alphas=[best_a], precompute=True, max_iter=1000)
    w = coef_full[:, 0]
    return xtr_s @ w, xva_s @ w


def _oos_worker(job: dict) -> tuple[list[dict], dict | None]:
    """Top-level picklable worker executing one (dataset, target, horizon) OOS job."""
    warnings.filterwarnings("ignore")

    dataset = job["dataset"]
    target = job["target"]
    horizon = job["horizon"]
    y = job["y"]
    y_var = job["y_var"]
    dates = job["dates"]
    tk_idx = job["tk_idx"]
    n_stocks = job["n_stocks"]
    is_panel = job["is_panel"]
    min_train = job["min_train"]
    val_size = job["val_size"]
    embargo = job["embargo"]
    min_stock_train = job["min_stock_train"]
    x_all = job["x_all"]
    group_idx = job["group_idx"]
    models = job["models"]
    contrasts = job["contrasts"]
    base_group = job["base_group"]
    include_bvb = job["include_bvb"]

    splits = _walk_forward_date_splits(dates, min_train, val_size, embargo)
    preds = {(g, m): np.full(len(y), np.nan) for g in group_idx for m in models}
    preds_var = {(g, m): np.full(len(y), np.nan) for g in group_idx for m in models} if y_var is not None else None

    lin_models = [m for m in models if m in ("HAR_X", "Ridge", "Lasso")]
    has_gbdt = "GBDT" in models
    ridge_alphas = np.logspace(-1, 4, 10)

    # Pre-slice C-contiguous per-group matrices once (faster and bit-for-bit identical scaling)
    x_groups_raw = {g: np.ascontiguousarray(x_all[:, ix]) for g, ix in group_idx.items()}

    # Precompute fold-level stock means of y and ALL features once per fold (exact zero-leakage)
    for tr, va in splits:
        if is_panel:
            counts = np.bincount(tk_idx[tr], minlength=n_stocks)
            va_ok = va[counts[tk_idx[va]] >= min_stock_train]
            if len(va_ok) == 0:
                continue
            tk_tr_s, tk_va_s = tk_idx[tr], tk_idx[va_ok]
            cnt_safe = np.maximum(counts.astype(float), 1.0)
            y_mu = np.bincount(tk_tr_s, weights=y[tr], minlength=n_stocks) / cnt_safe
            y_tr_dm = y[tr] - y_mu[tk_tr_s]
            y_mu_tr = y_mu[tk_tr_s]
            y_mu_va = y_mu[tk_va_s]
            x_mu_all = np.zeros((n_stocks, x_all.shape[1]), dtype=float)
            x_tr_raw = x_all[tr]
            for j in range(x_all.shape[1]):
                x_mu_all[:, j] = np.bincount(tk_tr_s, weights=x_tr_raw[:, j], minlength=n_stocks) / cnt_safe
            x_tr_dm_all = x_tr_raw - x_mu_all[tk_tr_s]
            x_va_dm_all = x_all[va_ok] - x_mu_all[tk_va_s]
        else:
            va_ok = va
            y_tr_dm = y[tr]
            y_mu_tr = y_mu_va = None
            x_tr_dm_all = x_all[tr]
            x_va_dm_all = x_all[va_ok]

        for g_name, col_ix in group_idx.items():
            # Share exact standardized C-contiguous linear matrices across HAR_X, Ridge, Lasso
            if lin_models:
                sc_lin = StandardScaler()
                if is_panel:
                    xtr_lin = np.ascontiguousarray(x_tr_dm_all[:, col_ix])
                    xva_lin = np.ascontiguousarray(x_va_dm_all[:, col_ix])
                else:
                    xtr_lin = x_groups_raw[g_name][tr]
                    xva_lin = x_groups_raw[g_name][va_ok]
                xtr_s = sc_lin.fit_transform(xtr_lin)
                xva_s = sc_lin.transform(xva_lin)

                for m_name in lin_models:
                    if m_name == "HAR_X":
                        reg = Ridge(alpha=1e-4, fit_intercept=(not is_panel))
                        reg.fit(xtr_s, y_tr_dm)
                        p_tr_dm, p_va_dm = reg.predict(xtr_s), reg.predict(xva_s)
                    elif m_name == "Ridge":
                        reg = RidgeCV(alphas=ridge_alphas, fit_intercept=(not is_panel))
                        reg.fit(xtr_s, y_tr_dm)
                        p_tr_dm, p_va_dm = reg.predict(xtr_s), reg.predict(xva_s)
                    else:
                        p_tr_dm, p_va_dm = _fit_lasso_tscv_gram(xtr_s, y_tr_dm, xva_s, fit_intercept=(not is_panel))

                    p_tr = p_tr_dm + y_mu_tr if is_panel else p_tr_dm
                    p_va = p_va_dm + y_mu_va if is_panel else p_va_dm
                    preds[(g_name, m_name)][va_ok] = p_va
                    if preds_var is not None:
                        raw_tr_var = np.exp(2.0 * np.clip(p_tr, -10.0, 5.0))
                        smear = float(np.clip(np.nanmean(y_var[tr] / np.maximum(raw_tr_var, 1e-8)), 0.5, 3.0))
                        preds_var[(g_name, m_name)][va_ok] = smear * np.exp(2.0 * np.clip(p_va, -10.0, 5.0))

            if has_gbdt:
                xg_tr = x_groups_raw[g_name][tr]
                xg_va = x_groups_raw[g_name][va_ok]
                if is_panel:
                    x_tr_g = np.column_stack([xg_tr, y_mu_tr])
                    x_va_g = np.column_stack([xg_va, y_mu_va])
                else:
                    x_tr_g = xg_tr
                    x_va_g = xg_va
                sc_g = StandardScaler()
                xtr_gs = sc_g.fit_transform(x_tr_g)
                xva_gs = sc_g.transform(x_va_g)
                reg = HistGradientBoostingRegressor(
                    max_depth=3,
                    learning_rate=0.06,
                    max_iter=80,
                    min_samples_leaf=40 if is_panel else 20,
                    l2_regularization=10.0 if is_panel else 5.0,
                    random_state=5800,
                )
                reg.fit(xtr_gs, y_tr_dm)
                p_tr_dm, p_va_dm = reg.predict(xtr_gs), reg.predict(xva_gs)
                p_tr = p_tr_dm + y_mu_tr if is_panel else p_tr_dm
                p_va = p_va_dm + y_mu_va if is_panel else p_va_dm
                preds[(g_name, "GBDT")][va_ok] = p_va
                if preds_var is not None:
                    raw_tr_var = np.exp(2.0 * np.clip(p_tr, -10.0, 5.0))
                    smear = float(np.clip(np.nanmean(y_var[tr] / np.maximum(raw_tr_var, 1e-8)), 0.5, 3.0))
                    preds_var[(g_name, "GBDT")][va_ok] = smear * np.exp(2.0 * np.clip(p_va, -10.0, 5.0))

    # Evaluate every requested contrast on full_oos
    contrast_rows = []
    for alt, base in contrasts:
        for m in models:
            pa = preds[(alt, m)]
            pb = preds[(base, m)]
            ok = np.isfinite(y) & np.isfinite(pa) & np.isfinite(pb)
            if ok.sum() < 50:
                continue
            ys, paa, pbb, ds = y[ok], pa[ok], pb[ok], dates[ok]
            sst = float(np.sum((ys - np.mean(ys)) ** 2))
            se_b = (ys - pbb) ** 2
            se_a = (ys - paa) ** 2
            r2_base = 1.0 - float(np.sum(se_b)) / max(sst, 1e-30)
            r2_alt = 1.0 - float(np.sum(se_a)) / max(sst, 1e-30)
            if is_panel:
                tmp = pd.DataFrame({"d": ds, "lb": se_b, "la": se_a}).groupby("d", sort=True).mean()
                dm_mse = dm_test_hln(tmp["lb"].to_numpy(), tmp["la"].to_numpy(), horizon=horizon)
            else:
                dm_mse = dm_test_hln(se_b, se_a, horizon=horizon)

            row = {
                "dataset": dataset,
                "target": target,
                "horizon": horizon,
                "model": m,
                "alt": alt,
                "base": base,
                "r2_base": r2_base,
                "r2_alt": r2_alt,
                "delta_r2": r2_alt - r2_base,
                "dm_mse": dm_mse["dm_stat"],
                "p_dm_mse": dm_mse["dm_p"],
                "n_obs": int(ok.sum()),
                "delta_qlike": np.nan,
                "dm_qlike": np.nan,
                "p_dm_qlike": np.nan,
            }
            if preds_var is not None and y_var is not None:
                yvs = y_var[ok]
                qb = qlike_loss(yvs, preds_var[(base, m)][ok])
                qa = qlike_loss(yvs, preds_var[(alt, m)][ok])
                if is_panel:
                    tmpq = pd.DataFrame({"d": ds, "lb": qb, "la": qa}).groupby("d", sort=True).mean()
                    dm_q = dm_test_hln(tmpq["lb"].to_numpy(), tmpq["la"].to_numpy(), horizon=horizon)
                else:
                    dm_q = dm_test_hln(qb, qa, horizon=horizon)
                row["delta_qlike"] = float(np.mean(qb - qa))
                row["dm_qlike"] = dm_q["dm_stat"]
                row["p_dm_qlike"] = dm_q["dm_p"]
            contrast_rows.append(row)

    # Best-vs-Best head-to-head benchmark (strictly comparing best WSB model vs best M0_HAR model!)
    bvb_row = None
    if include_bvb:
        m0_scores = {}
        alt_scores = {}
        alt_groups = [g for g in group_idx if g != base_group]
        for m in models:
            p0 = preds[(base_group, m)]
            ok0 = np.isfinite(y) & np.isfinite(p0)
            sst0 = float(np.sum((y[ok0] - np.mean(y[ok0])) ** 2))
            m0_scores[m] = 1.0 - float(np.sum((y[ok0] - p0[ok0]) ** 2)) / max(sst0, 1e-30)
            for ag in alt_groups:
                pa = preds[(ag, m)]
                oka = np.isfinite(y) & np.isfinite(pa)
                ssta = float(np.sum((y[oka] - np.mean(y[oka])) ** 2))
                alt_scores[(ag, m)] = 1.0 - float(np.sum((y[oka] - pa[oka]) ** 2)) / max(ssta, 1e-30)

        best_m0_m = max(m0_scores, key=m0_scores.get)
        best_alt_key = max(alt_scores, key=alt_scores.get)
        best_alt_g, best_alt_m = best_alt_key

        pb = preds[(base_group, best_m0_m)]
        pa = preds[(best_alt_g, best_alt_m)]
        ok = np.isfinite(y) & np.isfinite(pb) & np.isfinite(pa)
        ys, pbb, paa, ds = y[ok], pb[ok], pa[ok], dates[ok]
        se_b = (ys - pbb) ** 2
        se_a = (ys - paa) ** 2
        if is_panel:
            tmp = pd.DataFrame({"d": ds, "lb": se_b, "la": se_a}).groupby("d", sort=True).mean()
            dm_m = dm_test_hln(tmp["lb"].to_numpy(), tmp["la"].to_numpy(), horizon=horizon)
        else:
            dm_m = dm_test_hln(se_b, se_a, horizon=horizon)

        d_ql, dm_ql_s, dm_ql_p = np.nan, np.nan, np.nan
        if preds_var is not None and y_var is not None:
            yvs = y_var[ok]
            qb = qlike_loss(yvs, preds_var[(base_group, best_m0_m)][ok])
            qa = qlike_loss(yvs, preds_var[(best_alt_g, best_alt_m)][ok])
            d_ql = float(np.mean(qb - qa))
            if is_panel:
                tmpq = pd.DataFrame({"d": ds, "lb": qb, "la": qa}).groupby("d", sort=True).mean()
                dm_q = dm_test_hln(tmpq["lb"].to_numpy(), tmpq["la"].to_numpy(), horizon=horizon)
            else:
                dm_q = dm_test_hln(qb, qa, horizon=horizon)
            dm_ql_s, dm_ql_p = dm_q["dm_stat"], dm_q["dm_p"]

        bvb_row = {
            "row_type": "best_vs_best",
            "dataset": dataset,
            "target": target,
            "horizon": horizon,
            "n_contrasts": int(len(contrast_rows)),
            "n_obs": int(ok.sum()),
            "best_M0_mod": best_m0_m,
            "best_M0_r2": float(m0_scores[best_m0_m]),
            "best_alt_mod": f"{best_alt_m}:{best_alt_g}",
            "best_alt_r2": float(alt_scores[best_alt_key]),
            "delta_r2": float(alt_scores[best_alt_key] - m0_scores[best_m0_m]),
            "dm_mse": dm_m["dm_stat"],
            "p_dm_mse": dm_m["dm_p"],
            "delta_qlike": d_ql,
            "dm_qlike": dm_ql_s,
            "p_dm_qlike": dm_ql_p,
            "n_beats_best_m0_holm05": np.nan,
            "n_degrade_dm": np.nan,
            "pct_degrade_dm": np.nan,
            "n_degrade_r2": np.nan,
            "pct_degrade_r2": np.nan,
        }

    return contrast_rows, bvb_row


def _pack_oos_job(
    df: pd.DataFrame,
    dataset: str,
    target: str,
    horizon: int,
    y_col: str,
    groups: dict[str, list[str]],
    models: list[str],
    contrasts: list[tuple[str, str]],
    base_group: str,
    min_train: int,
    val_size: int,
    embargo: int,
    var_col: str | None = None,
    is_panel: bool = False,
    date_col: str | None = None,
    min_stock_train: int = 40,
    include_bvb: bool = False,
) -> dict:
    all_feat_cols = sorted({c for cols in groups.values() for c in cols})
    keep_cols = [y_col] + all_feat_cols
    if var_col is not None:
        keep_cols.append(var_col)
    if date_col is not None:
        keep_cols = [date_col] + keep_cols
    if is_panel:
        keep_cols = ["ticker"] + keep_cols

    sub = df[keep_cols].dropna().copy()
    if date_col is not None:
        sub = sub.sort_values([date_col, "ticker"] if is_panel else [date_col]).reset_index(drop=True)
        dates = sub[date_col].to_numpy()
    else:
        sub = sub.sort_index()
        dates = sub.index.to_numpy()

    y = sub[y_col].to_numpy(dtype=float)
    y_var = sub[var_col].to_numpy(dtype=float) if var_col is not None else None
    if is_panel:
        uniq_tk = sorted(sub["ticker"].unique())
        tk_map = {t: i for i, t in enumerate(uniq_tk)}
        tk_idx = np.array([tk_map[t] for t in sub["ticker"].to_numpy()], dtype=int)
        n_stocks = len(uniq_tk)
    else:
        tk_idx = None
        n_stocks = 0

    col_to_i = {c: i for i, c in enumerate(all_feat_cols)}
    x_all = sub[all_feat_cols].to_numpy(dtype=float)
    group_idx = {g: [col_to_i[c] for c in cols] for g, cols in groups.items()}

    return {
        "dataset": dataset,
        "target": target,
        "horizon": horizon,
        "y": y,
        "y_var": y_var,
        "dates": dates,
        "tk_idx": tk_idx,
        "n_stocks": n_stocks,
        "is_panel": is_panel,
        "min_train": min_train,
        "val_size": val_size,
        "embargo": embargo,
        "min_stock_train": min_stock_train,
        "x_all": x_all,
        "group_idx": group_idx,
        "models": models,
        "contrasts": contrasts,
        "base_group": base_group,
        "include_bvb": include_bvb,
    }


def run_oos_suite(
    data_dir: Path,
    idx_daily: pd.DataFrame,
    p48_d: pd.DataFrame,
    p8_d: pd.DataFrame,
    p48_w: pd.DataFrame,
    max_workers: int = 8,
) -> pd.DataFrame:
    """Deliverable 4: Complete 1,707-contrast expanding-window OOS suite & best-vs-best."""
    models_4 = ["HAR_X", "Ridge", "Lasso", "GBDT"]

    def spy_groups(har: list[str]) -> dict[str, list[str]]:
        return {
            "M0_HAR": har,
            "M1_HAR_Vol": har + ["log_posts_z", "dlog_posts", "log_posts_shock5"],
            "M2_HAR_Vol_Blind": har + ["log_posts_z", "dlog_posts", "log_posts_shock5", "gain_share_z", "vader_z", "finbert_z"],
            "M3_HAR_Vol_Disagree": har + [
                "log_posts_z", "dlog_posts", "log_posts_shock5",
                "disagree_cn_z", "disagree_l1_z", "entropy4_z", "disagree_unb_fill0", "has_known_ge2",
            ],
            "M4_HAR_Vol_Dir": har + [
                "log_posts_z", "dlog_posts", "log_posts_shock5",
                "greed_z", "fear_z", "bull_loss_share_z", "bear_gain_share_z",
                "coverage_z", "disagree_cn_z", "entropy4_z", "gain_share_z", "finbert_z",
            ],
        }

    def panel_groups(har: list[str]) -> dict[str, list[str]]:
        return {
            "M0_HAR": har,
            "M1_HAR_Vol": har + ["log_posts", "log_posts_abn", "dlog_posts"],
            "M2_HAR_Vol_Blind": har + ["log_posts", "log_posts_abn", "dlog_posts", "gain_share", "vader", "finbert"],
            "M3_HAR_Vol_Disagree": har + [
                "log_posts", "log_posts_abn", "dlog_posts",
                "disagree_cn", "disagree_l1", "entropy4", "disagree_unb_fill0", "has_known_ge2",
            ],
            "M4_HAR_Vol_Dir": har + [
                "log_posts", "log_posts_abn", "dlog_posts",
                "greed", "fear", "bull_loss_share", "bear_gain_share",
                "coverage", "disagree_cn", "entropy4", "gain_share", "finbert",
            ],
        }

    jobs: list[dict] = []

    # 1. SPY_MARKET and SPY_ALL_WSB (17 target-horizons each -> 408 + 408 = 816 contrasts)
    spy_specs = [
        ("log_rv_gk", "tgt_var_gk", (1, 5, 10, 20)),
        ("log_rv_pk", "tgt_var_pk", (1, 5)),
        ("dvix", None, (1, 5, 20)),
        ("abn_vol", None, (1, 5, 20)),
        ("down_sv", None, (5, 20)),
        ("max_hl_jump", None, (1, 5, 20)),
    ]
    g_spy = spy_groups(SPY_HAR_CONTROLS)
    for sc in ["MARKET", "ALL_WSB"]:
        df_spy = _build_spy_dataset(data_dir, idx_daily, sc)
        for tgt, v_pref, hzs in spy_specs:
            for hz in hzs:
                jobs.append(
                    _pack_oos_job(
                        df_spy, f"SPY_{sc}", tgt, hz, f"tgt_{tgt}_{hz}", g_spy, models_4,
                        OOS_CONTRASTS, "M0_HAR", min_train=252, val_size=63, embargo=hz,
                        var_col=f"{v_pref}_{hz}" if v_pref else None, is_panel=False,
                        include_bvb=(tgt == "log_rv_gk" and hz in (1, 5, 20)),
                    )
                )

    # 2. PANEL8_DAILY (12 target-horizons -> 288 contrasts)
    g_p8 = panel_groups(DAILY_HAR_CONTROLS)
    for tgt, v_pref, hzs in [
        ("log_rv_gk", "tgt_var_gk", (1, 5, 20)),
        ("abn_vol", None, (1, 5, 20)),
        ("abs_cum_ret", None, (1, 5, 20)),
        ("max_hl_jump", None, (1, 5, 20)),
    ]:
        for hz in hzs:
            jobs.append(
                _pack_oos_job(
                    p8_d, "PANEL8_DAILY", tgt, hz, f"tgt_{tgt}_{hz}", g_p8, models_4,
                    OOS_CONTRASTS, "M0_HAR", min_train=252, val_size=63, embargo=hz,
                    var_col=f"{v_pref}_{hz}" if v_pref else None, is_panel=True, date_col="date",
                    include_bvb=(tgt == "log_rv_gk"),
                )
            )

    # 3. PANEL48_DAILY (14 target-horizons -> 336 contrasts)
    g_p48 = panel_groups(DAILY_HAR_CONTROLS)
    for tgt, v_pref, hzs in [
        ("log_rv_gk", "tgt_var_gk", (1, 5, 20)),
        ("log_rv_pk", "tgt_var_pk", (1, 5)),
        ("abn_vol", None, (1, 5, 20)),
        ("abs_cum_ret", None, (1, 5, 20)),
        ("max_hl_jump", None, (1, 5, 20)),
    ]:
        for hz in hzs:
            jobs.append(
                _pack_oos_job(
                    p48_d, "PANEL48_DAILY", tgt, hz, f"tgt_{tgt}_{hz}", g_p48, models_4,
                    OOS_CONTRASTS, "M0_HAR", min_train=252, val_size=63, embargo=hz,
                    var_col=f"{v_pref}_{hz}" if v_pref else None, is_panel=True, date_col="date",
                    include_bvb=(tgt == "log_rv_gk"),
                )
            )

    # 4. PANEL48_WEEKLY (10 target-horizons -> 240 contrasts)
    g_p48w = panel_groups(WEEKLY_HAR_CONTROLS)
    for tgt, v_pref, hzs in [
        ("log_rv_gk", "tgt_var_gk", (1, 2, 4)),
        ("abn_vol", None, (1, 2, 4)),
        ("abs_cum_ret", None, (1, 4)),
        ("max_hl_jump", None, (1, 4)),
    ]:
        for hz in hzs:
            jobs.append(
                _pack_oos_job(
                    p48_w, "PANEL48_WEEKLY", tgt, hz, f"tgt_{tgt}_{hz}w", g_p48w, models_4,
                    OOS_CONTRASTS, "M0_HAR", min_train=52, val_size=13, embargo=hz,
                    var_col=f"{v_pref}_{hz}w" if v_pref else None, is_panel=True, date_col="date",
                    min_stock_train=12, include_bvb=(tgt == "log_rv_gk"),
                )
            )

    # 5. PANEL48_DAILY_CLEAN_LVOL (3 horizons x 3 models x 3 contrasts -> 27 contrasts; total = 1,707!)
    groups_clean = {
        "M0_FullHARVol": FULL_HAR_VOL_D,
        "M1_FullHARVol_WSBVol": FULL_HAR_VOL_D + ["log_posts", "log_posts_abn", "dlog_posts"],
        "M4_FullHARVol_WSBDir": FULL_HAR_VOL_D + [
            "log_posts", "log_posts_abn", "dlog_posts",
            "greed", "fear", "bull_loss_share", "bear_gain_share",
            "disagree_cn", "entropy4", "gain_share", "finbert",
        ],
    }
    clean_contrasts = [
        ("M1_FullHARVol_WSBVol", "M0_FullHARVol"),
        ("M4_FullHARVol_WSBDir", "M1_FullHARVol_WSBVol"),
        ("M4_FullHARVol_WSBDir", "M0_FullHARVol"),
    ]
    for hz in (1, 5, 20):
        jobs.append(
            _pack_oos_job(
                p48_d, "PANEL48_DAILY_CLEAN_LVOL", "fut_lvol", hz, f"tgt_fut_lvol_{hz}",
                groups_clean, ["HAR_X", "Ridge", "GBDT"], clean_contrasts, "M0_FullHARVol",
                min_train=252, val_size=63, embargo=hz, var_col=None, is_panel=True,
                date_col="date", include_bvb=True,
            )
        )

    # Run heavy Panel-48 jobs first for optimal load balancing across worker pool
    job_order = sorted(range(len(jobs)), key=lambda i: (-len(jobs[i]["y"]), i))
    ordered_jobs = [jobs[i] for i in job_order]

    all_contrasts: list[dict] = []
    bvb_rows: list[dict] = []
    if max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(_oos_worker, ordered_jobs))
    else:
        results = [_oos_worker(j) for j in ordered_jobs]

    for c_rows, b_row in results:
        all_contrasts.extend(c_rows)
        if b_row is not None:
            bvb_rows.append(b_row)

    cdf = pd.DataFrame(all_contrasts)
    assert len(cdf) == 1707, f"Expected 1,707 total OOS contrasts, got {len(cdf)}"

    # Best M0_HAR R^2 per (dataset, target, horizon) across all model families
    m0_only = cdf[cdf["base"].isin(["M0_HAR", "M0_FullHARVol"])]
    best_m0_map = m0_only.groupby(["dataset", "target", "horizon"])["r2_base"].max().rename("best_m0_r2")
    cdf = cdf.merge(best_m0_map, on=["dataset", "target", "horizon"], how="left")

    ok = cdf["p_dm_mse"].notna()
    cdf["p_dm_holm"] = np.nan
    cdf["p_dm_bh"] = np.nan
    cdf.loc[ok, "p_dm_holm"] = multipletests(cdf.loc[ok, "p_dm_mse"], method="holm")[1]
    cdf.loc[ok, "p_dm_bh"] = multipletests(cdf.loc[ok, "p_dm_mse"], method="fdr_bh")[1]

    def _summarize_block(sub_df: pd.DataFrame, ds_label: str, tgt_label: str) -> dict:
        n_c = len(sub_df)
        beats_best_holm = int(((sub_df["dm_mse"] > 0) & (sub_df["r2_alt"] > sub_df["best_m0_r2"]) & (sub_df["p_dm_holm"] < 0.05)).sum())
        n_deg_dm = int((sub_df["dm_mse"] < 0).sum())
        n_deg_r2 = int((sub_df["delta_r2"] < 0).sum())
        return {
            "row_type": "summary",
            "dataset": ds_label,
            "target": tgt_label,
            "horizon": -1,
            "n_contrasts": n_c,
            "n_obs": int(sub_df["n_obs"].median()),
            "best_M0_mod": "",
            "best_M0_r2": np.nan,
            "best_alt_mod": "",
            "best_alt_r2": np.nan,
            "delta_r2": float(sub_df["delta_r2"].median()),
            "dm_mse": float(sub_df["dm_mse"].median()),
            "p_dm_mse": np.nan,
            "delta_qlike": float(sub_df["delta_qlike"].median()) if sub_df["delta_qlike"].notna().any() else np.nan,
            "dm_qlike": float(sub_df["dm_qlike"].median()) if sub_df["dm_qlike"].notna().any() else np.nan,
            "p_dm_qlike": np.nan,
            "n_beats_best_m0_holm05": beats_best_holm,
            "n_degrade_dm": n_deg_dm,
            "pct_degrade_dm": n_deg_dm / max(n_c, 1) * 100.0,
            "n_degrade_r2": n_deg_r2,
            "pct_degrade_r2": n_deg_r2 / max(n_c, 1) * 100.0,
        }

    summary_rows = [
        _summarize_block(cdf, "OVERALL_ALL_1707", "all_targets"),
        _summarize_block(cdf[cdf["dataset"] != "PANEL48_DAILY_CLEAN_LVOL"], "OVERALL_MAIN_1680", "all_main_targets"),
    ]
    for ds_name in [
        "SPY_MARKET", "SPY_ALL_WSB", "PANEL8_DAILY",
        "PANEL48_DAILY", "PANEL48_WEEKLY", "PANEL48_DAILY_CLEAN_LVOL",
    ]:
        summary_rows.append(_summarize_block(cdf[cdf["dataset"] == ds_name], ds_name, "all_targets"))

    bvb_df = pd.DataFrame(bvb_rows).sort_values(["dataset", "target", "horizon"]).reset_index(drop=True)
    return pd.concat([pd.DataFrame(summary_rows), bvb_df], ignore_index=True)


# =============================================================================
# 7. TRACK 3 PANEL BUILDER + DELIVERABLES 5 & 6
# =============================================================================

def _add_xsec_wsb_ratios_and_z(df: pd.DataFrame, z_window: int, min_p: int) -> pd.DataFrame:
    out = df.copy()
    for c in [
        "bull_gain", "bull_loss", "bear_gain", "bear_loss", "unknown_gain", "unknown_loss",
        "posts", "total_score", "total_comments",
    ]:
        out[c] = out[c].fillna(0).astype(float)

    known = out["bull_gain"] + out["bull_loss"] + out["bear_gain"] + out["bear_loss"]
    out["known"] = known
    out["bull"] = out["bull_gain"] + out["bull_loss"]
    out["bear"] = out["bear_gain"] + out["bear_loss"]
    gains = out["bull_gain"] + out["bear_gain"] + out["unknown_gain"]

    out["coverage"] = (known + 0.5) / (out["posts"] + 1.0)
    out["greed"] = (out["bull_gain"] + 0.5) / (known + 2.0)
    out["fear"] = (out["bull_loss"] + out["bear_gain"] + 1.0) / (known + 2.0)
    out["greed_minus_fear"] = out["greed"] - out["fear"]
    out["bull_loss_share"] = (out["bull_loss"] + 0.5) / (known + 2.0)
    out["bear_gain_share"] = (out["bear_gain"] + 0.5) / (known + 2.0)
    out["gain_share"] = (gains + 0.5) / (out["posts"] + 1.0)
    out["bull_share"] = (out["bull"] + 0.5) / (known + 1.0)
    out["dir_disagreement"] = 4.0 * out["bull_share"] * (1.0 - out["bull_share"])
    out["gl_disagreement"] = 4.0 * out["gain_share"] * (1.0 - out["gain_share"])
    out["log_posts"] = np.log1p(out["posts"])
    out["log_known"] = np.log1p(known)
    out["log_engagement"] = np.log1p(out["total_score"].clip(lower=0) + out["total_comments"].clip(lower=0))
    out["vader"] = out["vader_raw"].fillna(0.0)
    out["finbert"] = out["finbert_raw"].fillna(0.0)

    z_cols = [
        "greed", "fear", "greed_minus_fear", "gain_share", "bull_share",
        "bull_loss_share", "bear_gain_share", "log_posts", "log_engagement",
        "coverage", "dir_disagreement", "gl_disagreement", "vader", "finbert",
    ]
    for c in z_cols:
        out[f"{c}_z"] = rolling_z(out[c], z_window, min_p)

    past_lp = out["log_posts"].shift(1).rolling(z_window, min_periods=min_p).mean()
    out["attn_surge"] = out["log_posts"] - past_lp
    return out


def _build_xsec_panels(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build Track 3 daily/weekly 48-stock, MARKET, and ALL_WSB panels strictly < 2025-11-01."""
    # SPY & VIX daily
    spy = _load_price_csv(data_dir, "SPY").reset_index()
    vix = _load_price_csv(data_dir, "^VIX").reset_index()[["date", "close"]].rename(columns={"close": "vix"})
    mkt = spy.merge(vix, on="date", how="left")
    mkt["spy_ret_1d"] = mkt["adj_close"].pct_change()
    mkt["spy_lret_1d"] = np.log(mkt["adj_close"]).diff()
    mkt["spy_ret_5d"] = mkt["adj_close"] / mkt["adj_close"].shift(5) - 1.0
    mkt["spy_ret_20d"] = mkt["adj_close"] / mkt["adj_close"].shift(20) - 1.0
    mkt["spy_rv_5d"] = mkt["spy_lret_1d"].rolling(5, min_periods=3).std() * np.sqrt(ANN)
    mkt["spy_rv_20d"] = mkt["spy_lret_1d"].rolling(20, min_periods=10).std() * np.sqrt(ANN)
    mkt["spy_rv_60d"] = mkt["spy_lret_1d"].rolling(60, min_periods=30).std() * np.sqrt(ANN)
    mkt["log_vix"] = np.log(mkt["vix"].clip(lower=1.0))
    mkt["spy_log_vol"] = np.log1p(mkt["volume"].clip(lower=0))
    mkt["spy_abn_vol_1d"] = mkt["spy_log_vol"] - mkt["spy_log_vol"].shift(1).rolling(60, min_periods=20).mean()

    lret_sq = mkt["spy_lret_1d"].pow(2)
    base_vol_spy = mkt["spy_log_vol"].shift(1).rolling(60, min_periods=20).mean()
    for h in EVENT_HORIZONS:
        mkt[f"spy_fwd_ret_{h}d"] = mkt["adj_close"].shift(-h) / mkt["adj_close"] - 1.0
        if h == 1:
            mkt[f"spy_fwd_rv_{h}d"] = mkt["spy_lret_1d"].shift(-1).abs() * np.sqrt(ANN)
        else:
            rms = lret_sq.iloc[::-1].rolling(h, min_periods=h).mean().iloc[::-1].shift(-1)
            mkt[f"spy_fwd_rv_{h}d"] = np.sqrt(rms * ANN)
        min_fwd = mkt["adj_close"].iloc[::-1].rolling(h, min_periods=h).min().iloc[::-1].shift(-1)
        mkt[f"spy_fwd_mdd_{h}d"] = min_fwd / mkt["adj_close"] - 1.0
        fwd_vol_m = mkt["spy_log_vol"].iloc[::-1].rolling(h, min_periods=h).mean().iloc[::-1].shift(-1)
        mkt[f"spy_fwd_abn_vol_{h}d"] = fwd_vol_m - base_vol_spy

    price_files = sorted((data_dir / "raw" / "prices").glob("*.csv"))
    stocks = sorted([p.stem for p in price_files if p.stem not in ("SPY", "QQQ", "^VIX")])

    # Aggregate posts_labeled + post_sentiment once for 48 stocks, MARKET, and ALL_WSB
    posts = pd.read_parquet(
        data_dir / "interim" / "posts_labeled.parquet",
        columns=["id", "trade_date", "flair", "score", "num_comments", "tickers", "is_market", "direction"],
    )
    posts = posts[(posts["trade_date"] >= PRETEST_START) & (posts["trade_date"] < PRETEST_END)].copy()
    assert posts["trade_date"].max() < PRETEST_END
    sent = pd.read_parquet(data_dir / "interim" / "post_sentiment.parquet")
    posts = posts.merge(sent, on="id", how="left")
    posts["cls"] = posts["direction"] + "_" + posts["flair"].str.lower()
    posts["week_end"] = posts["trade_date"].dt.to_period("W-FRI").dt.end_time.dt.normalize()
    for c in ["bull_gain", "bull_loss", "bear_gain", "bear_loss", "unknown_gain", "unknown_loss"]:
        posts[c] = (posts["cls"] == c).astype(np.int32)
    posts["posts"] = 1

    def _agg(frame: pd.DataFrame, by_cols: list[str]) -> pd.DataFrame:
        return frame.groupby(by_cols, as_index=False).agg(
            bull_gain=("bull_gain", "sum"),
            bull_loss=("bull_loss", "sum"),
            bear_gain=("bear_gain", "sum"),
            bear_loss=("bear_loss", "sum"),
            unknown_gain=("unknown_gain", "sum"),
            unknown_loss=("unknown_loss", "sum"),
            posts=("posts", "sum"),
            total_score=("score", "sum"),
            total_comments=("num_comments", "sum"),
            vader_raw=("vader", "mean"),
            finbert_raw=("finbert", "mean"),
        )

    all_d_agg = _agg(posts, ["trade_date"]).rename(columns={"trade_date": "date"})
    all_w_agg = _agg(posts, ["week_end"])

    stock_set = set(stocks)
    p_stk = posts[["trade_date", "week_end", "bull_gain", "bull_loss", "bear_gain", "bear_loss",
                   "unknown_gain", "unknown_loss", "posts", "score", "num_comments", "vader", "finbert", "tickers"]].copy()
    p_stk = p_stk.explode("tickers").rename(columns={"tickers": "scope"})
    p_stk = p_stk[p_stk["scope"].isin(stock_set)]

    p_mkt = posts[posts["is_market"]][["trade_date", "week_end", "bull_gain", "bull_loss", "bear_gain", "bear_loss",
                                       "unknown_gain", "unknown_loss", "posts", "score", "num_comments", "vader", "finbert"]].copy()
    p_mkt["scope"] = "MARKET"
    both_p = pd.concat([p_mkt, p_stk], ignore_index=True)
    daily_posts = _agg(both_p, ["scope", "trade_date"])
    weekly_posts = _agg(both_p, ["scope", "week_end"])

    # Per-stock daily price features (full history first so pre-2020 trailing lags match exactly)
    spy_merge_cols = [
        "date", "spy_ret_1d", "spy_ret_5d", "spy_ret_20d", "spy_rv_20d", "vix", "log_vix",
    ] + [f"spy_fwd_ret_{h}d" for h in EVENT_HORIZONS]

    full_stock_frames = []
    daily_stock_frames = []
    for sym in stocks:
        df = _load_price_csv(data_dir, sym).reset_index()
        df["ticker"] = sym
        df = df[df["adj_close"] > 0].copy().reset_index(drop=True)
        df["ret_1d"] = df["adj_close"].pct_change()
        df["lret_1d"] = np.log(df["adj_close"]).diff()
        df["ret_5d"] = df["adj_close"] / df["adj_close"].shift(5) - 1.0
        df["ret_20d"] = df["adj_close"] / df["adj_close"].shift(20) - 1.0
        df["rv_5d"] = df["lret_1d"].rolling(5, min_periods=3).std() * np.sqrt(ANN)
        df["rv_20d"] = df["lret_1d"].rolling(20, min_periods=10).std() * np.sqrt(ANN)
        df["dollar_vol"] = df["close"].clip(lower=0) * df["volume"].clip(lower=0)
        df["log_vol"] = np.log1p(df["volume"].clip(lower=0))
        base_vol = df["log_vol"].shift(1).rolling(60, min_periods=20).mean()
        df["abn_vol_1d"] = df["log_vol"] - base_vol
        df["med_dvol_60d"] = df["dollar_vol"].shift(1).rolling(60, min_periods=20).median()

        lsq = df["lret_1d"].pow(2)
        for h in EVENT_HORIZONS:
            df[f"fwd_ret_{h}d"] = df["adj_close"].shift(-h) / df["adj_close"] - 1.0
            if h == 1:
                df[f"fwd_rv_{h}d"] = df["lret_1d"].shift(-1).abs() * np.sqrt(ANN)
            else:
                rms = lsq.iloc[::-1].rolling(h, min_periods=h).mean().iloc[::-1].shift(-1)
                df[f"fwd_rv_{h}d"] = np.sqrt(rms * ANN)
            min_f = df["adj_close"].iloc[::-1].rolling(h, min_periods=h).min().iloc[::-1].shift(-1)
            df[f"fwd_mdd_{h}d"] = min_f / df["adj_close"] - 1.0
            fvm = df["log_vol"].iloc[::-1].rolling(h, min_periods=h).mean().iloc[::-1].shift(-1)
            df[f"fwd_abn_vol_{h}d"] = fvm - base_vol

        df = df.merge(mkt[spy_merge_cols], on="date", how="inner")
        for h in EVENT_HORIZONS:
            df[f"fwd_exret_{h}d"] = df[f"fwd_ret_{h}d"] - df[f"spy_fwd_ret_{h}d"]
        full_stock_frames.append(df)

        pf = df[df["date"] >= PRETEST_START].copy()
        dp_sym = daily_posts[daily_posts["scope"] == sym].drop(columns=["scope"]).rename(columns={"trade_date": "date"})
        pf = pf.merge(dp_sym, on="date", how="left")
        pf = _add_xsec_wsb_ratios_and_z(pf.sort_values("date").reset_index(drop=True), z_window=60, min_p=20)
        daily_stock_frames.append(pf)

    daily_panel = pd.concat(daily_stock_frames, ignore_index=True)
    full_daily_for_wk = pd.concat(full_stock_frames, ignore_index=True)

    # MARKET daily & ALL_WSB daily
    mkt_dp = daily_posts[daily_posts["scope"] == "MARKET"].drop(columns=["scope"]).rename(columns={"trade_date": "date"})
    mkt_d = mkt[mkt["date"] >= PRETEST_START].merge(mkt_dp, on="date", how="left")
    mkt_d = _add_xsec_wsb_ratios_and_z(mkt_d.sort_values("date").reset_index(drop=True), z_window=60, min_p=20)

    spy_d_cols = [c for c in mkt_d.columns if c == "date" or c.startswith("spy_") or c in ("vix", "log_vix", "adj_close", "volume")]
    all_d = mkt_d[spy_d_cols].merge(all_d_agg, on="date", how="left")
    all_d = _add_xsec_wsb_ratios_and_z(all_d.sort_values("date").reset_index(drop=True), z_window=60, min_p=20)

    # Weekly SPY, MARKET, ALL_WSB, and 48-stock weekly panel
    mkt_w_in = mkt.copy()
    mkt_w_in["week_end"] = mkt_w_in["date"].dt.to_period("W-FRI").dt.end_time.dt.normalize()
    spy_w_rows = []
    for wk, g in mkt_w_in.groupby("week_end", sort=True):
        g = g.sort_values("date")
        lrets = g["spy_lret_1d"].dropna().to_numpy()
        spy_w_rows.append(
            {
                "week_end": wk,
                "week_last_date": g["date"].iloc[-1],
                "n_days": len(g),
                "spy_adj_close": g["adj_close"].iloc[-1],
                "spy_vol": g["volume"].sum(),
                "spy_vix": g["vix"].iloc[-1],
                "spy_rv_1w": float(np.sqrt(np.mean(lrets ** 2) * ANN)) if len(lrets) >= 2 else np.nan,
            }
        )
    spy_w = pd.DataFrame(spy_w_rows).sort_values("week_end").reset_index(drop=True)
    spy_w["spy_ret_1w"] = spy_w["spy_adj_close"].pct_change()
    spy_w["spy_ret_4w"] = spy_w["spy_adj_close"] / spy_w["spy_adj_close"].shift(4) - 1.0
    spy_w["spy_ret_12w"] = spy_w["spy_adj_close"] / spy_w["spy_adj_close"].shift(12) - 1.0
    spy_w["spy_rv_4w"] = spy_w["spy_rv_1w"].rolling(4, min_periods=2).mean()
    spy_w["spy_fwd_ret_1w"] = spy_w["spy_adj_close"].shift(-1) / spy_w["spy_adj_close"] - 1.0
    spy_w["spy_fwd_ret_4w"] = spy_w["spy_adj_close"].shift(-4) / spy_w["spy_adj_close"] - 1.0
    spy_w["spy_fwd_rv_1w"] = spy_w["spy_rv_1w"].shift(-1)

    mkt_dates = mkt_w_in["date"].to_numpy()
    mkt_px = mkt_w_in["adj_close"].to_numpy()
    mkt_lr = mkt_w_in["spy_lret_1d"].to_numpy()
    fwd_mdd_4w, fwd_rv_4w = [], []
    for i in range(len(spy_w)):
        t0 = spy_w["week_last_date"].iloc[i]
        p0 = spy_w["spy_adj_close"].iloc[i]
        if i + 4 < len(spy_w):
            t4 = spy_w["week_last_date"].iloc[i + 4]
            mask4 = (mkt_dates > t0) & (mkt_dates <= t4)
            px4 = np.concatenate([[p0], mkt_px[mask4]])
            peaks = np.maximum.accumulate(px4)
            fwd_mdd_4w.append(float(np.min(px4 / peaks - 1.0)))
            lr4 = mkt_lr[mask4]
            lr4 = lr4[np.isfinite(lr4)]
            fwd_rv_4w.append(float(np.sqrt(np.mean(lr4 ** 2) * ANN)) if len(lr4) >= 10 else np.nan)
        else:
            fwd_mdd_4w.append(np.nan)
            fwd_rv_4w.append(np.nan)
    spy_w["spy_fwd_mdd_4w"] = fwd_mdd_4w
    spy_w["spy_fwd_rv_4w"] = fwd_rv_4w

    mkt_wp = weekly_posts[weekly_posts["scope"] == "MARKET"].drop(columns=["scope"])
    mkt_w = spy_w[spy_w["week_last_date"] >= PRETEST_START].merge(mkt_wp, on="week_end", how="left")
    mkt_w = _add_xsec_wsb_ratios_and_z(mkt_w.sort_values("week_end").reset_index(drop=True), z_window=12, min_p=6)

    spy_w_cols = [c for c in mkt_w.columns if c in ("week_end", "week_last_date", "n_days") or c.startswith("spy_")]
    all_w = mkt_w[spy_w_cols].merge(all_w_agg, on="week_end", how="left")
    all_w = _add_xsec_wsb_ratios_and_z(all_w.sort_values("week_end").reset_index(drop=True), z_window=12, min_p=6)

    # 48-stock weekly panel
    full_daily_for_wk["week_end"] = full_daily_for_wk["date"].dt.to_period("W-FRI").dt.end_time.dt.normalize()
    stock_weeks = []
    for sym, g_all in full_daily_for_wk.groupby("ticker", sort=True):
        g_all = g_all.sort_values("date").reset_index(drop=True)
        d_dates = g_all["date"].to_numpy()
        d_px = g_all["adj_close"].to_numpy()
        d_lr = g_all["lret_1d"].to_numpy()
        w_rows = []
        for wk, gw in g_all.groupby("week_end", sort=True):
            lr = gw["lret_1d"].dropna().to_numpy()
            w_rows.append(
                {
                    "ticker": sym,
                    "week_end": wk,
                    "week_last_date": gw["date"].iloc[-1],
                    "adj_close": gw["adj_close"].iloc[-1],
                    "volume_1w": gw["volume"].sum(),
                    "dollar_vol_1w": gw["dollar_vol"].sum(),
                    "rv_1w": float(np.sqrt(np.mean(lr ** 2) * ANN)) if len(lr) >= 2 else np.nan,
                }
            )
        sw = pd.DataFrame(w_rows).sort_values("week_end").reset_index(drop=True)
        sw["ret_1w"] = sw["adj_close"].pct_change()
        sw["ret_4w"] = sw["adj_close"] / sw["adj_close"].shift(4) - 1.0
        sw["ret_12w"] = sw["adj_close"] / sw["adj_close"].shift(12) - 1.0
        sw["rv_4w"] = sw["rv_1w"].rolling(4, min_periods=2).mean()
        sw["rv_12w"] = sw["rv_1w"].rolling(12, min_periods=6).mean()
        sw["log_vol_1w"] = np.log1p(sw["volume_1w"].clip(lower=0))
        sw["log_dvol_1w"] = np.log1p(sw["dollar_vol_1w"].clip(lower=0))
        base_lv = sw["log_vol_1w"].shift(1).rolling(12, min_periods=6).mean()
        sw["abn_vol_1w"] = sw["log_vol_1w"] - base_lv

        skew_4w_lag = []
        f_ret_1w, f_mdd_1w, f_rv_1w, f_abn_vol_1w = [], [], [], []
        f_ret_4w, f_mdd_4w, f_rv_4w, f_abn_vol_4w, f_skew_4w = [], [], [], [], []
        for i in range(len(sw)):
            t0 = sw["week_last_date"].iloc[i]
            p0 = sw["adj_close"].iloc[i]
            bv_w = sw["log_vol_1w"].iloc[max(0, i - 11):i + 1].mean() if i >= 5 else np.nan
            if i >= 4:
                t_m4 = sw["week_last_date"].iloc[i - 4]
                lr_tr = d_lr[(d_dates > t_m4) & (d_dates <= t0)]
                lr_tr = lr_tr[np.isfinite(lr_tr)]
                skew_4w_lag.append(float(pd.Series(lr_tr).skew()) if len(lr_tr) >= 15 else np.nan)
            else:
                skew_4w_lag.append(np.nan)

            if i + 1 < len(sw) and (sw["week_end"].iloc[i + 1] - sw["week_end"].iloc[i]).days <= 10:
                t1 = sw["week_last_date"].iloc[i + 1]
                f_ret_1w.append(sw["adj_close"].iloc[i + 1] / p0 - 1.0)
                f_rv_1w.append(sw["rv_1w"].iloc[i + 1])
                f_abn_vol_1w.append(sw["log_vol_1w"].iloc[i + 1] - bv_w if np.isfinite(bv_w) else np.nan)
                px1 = d_px[(d_dates > t0) & (d_dates <= t1)]
                f_mdd_1w.append(float(np.min(px1 / p0 - 1.0)) if len(px1) else np.nan)
            else:
                f_ret_1w.append(np.nan); f_rv_1w.append(np.nan)
                f_abn_vol_1w.append(np.nan); f_mdd_1w.append(np.nan)

            if i + 4 < len(sw) and (sw["week_end"].iloc[i + 4] - sw["week_end"].iloc[i]).days <= 35:
                t4 = sw["week_last_date"].iloc[i + 4]
                f_ret_4w.append(sw["adj_close"].iloc[i + 4] / p0 - 1.0)
                mask4 = (d_dates > t0) & (d_dates <= t4)
                px4 = np.concatenate([[p0], d_px[mask4]])
                peaks = np.maximum.accumulate(px4)
                f_mdd_4w.append(float(np.min(px4 / peaks - 1.0)))
                lr4 = d_lr[mask4]
                lr4 = lr4[np.isfinite(lr4)]
                f_rv_4w.append(float(np.sqrt(np.mean(lr4 ** 2) * ANN)) if len(lr4) >= 10 else np.nan)
                f_skew_4w.append(float(pd.Series(lr4).skew()) if len(lr4) >= 15 else np.nan)
                lv4 = sw["log_vol_1w"].iloc[i + 1:i + 5].mean()
                f_abn_vol_4w.append(lv4 - bv_w if np.isfinite(bv_w) else np.nan)
            else:
                f_ret_4w.append(np.nan); f_mdd_4w.append(np.nan); f_rv_4w.append(np.nan)
                f_abn_vol_4w.append(np.nan); f_skew_4w.append(np.nan)

        sw["skew_4w"] = skew_4w_lag
        sw["fwd_ret_1w"] = f_ret_1w
        sw["fwd_mdd_1w"] = f_mdd_1w
        sw["fwd_log_rv_1w"] = np.log(np.clip(f_rv_1w, 1e-4, None))
        sw["fwd_abn_vol_1w"] = f_abn_vol_1w
        sw["fwd_ret_4w"] = f_ret_4w
        sw["fwd_mdd_4w"] = f_mdd_4w
        sw["fwd_log_rv_4w"] = np.log(np.clip(f_rv_4w, 1e-4, None))
        sw["fwd_abn_vol_4w"] = f_abn_vol_4w
        sw["fwd_skew_4w"] = f_skew_4w

        sw = sw[sw["week_last_date"] >= PRETEST_START].copy()
        wp_sym = weekly_posts[weekly_posts["scope"] == sym].drop(columns=["scope"])
        sw = sw.merge(wp_sym, on="week_end", how="left")
        sw = _add_xsec_wsb_ratios_and_z(sw.sort_values("week_end").reset_index(drop=True), z_window=12, min_p=6)
        sw = sw.merge(spy_w[["week_end", "spy_fwd_ret_1w", "spy_fwd_ret_4w"]], on="week_end", how="left")
        sw["fwd_exret_1w"] = sw["fwd_ret_1w"] - sw["spy_fwd_ret_1w"]
        sw["fwd_exret_4w"] = sw["fwd_ret_4w"] - sw["spy_fwd_ret_4w"]

        weekly_sd = sw["rv_4w"] / np.sqrt(52.0)
        sw["fwd_crash10_1w"] = np.where(sw["fwd_mdd_1w"].notna(), (sw["fwd_mdd_1w"] <= -0.10).astype(float), np.nan)
        sw["fwd_crash2sd_1w"] = np.where(
            sw["fwd_exret_1w"].notna() & weekly_sd.notna() & (weekly_sd > 0),
            (sw["fwd_exret_1w"] <= -2.0 * weekly_sd).astype(float),
            np.nan,
        )
        stock_weeks.append(sw)

    weekly_panel = pd.concat(stock_weeks, ignore_index=True)
    assert daily_panel["date"].max() < PRETEST_END
    assert weekly_panel["week_last_date"].max() < PRETEST_END
    assert all_d["date"].max() < PRETEST_END
    assert all_w["week_last_date"].max() < PRETEST_END
    return daily_panel, weekly_panel, mkt_d, mkt_w, all_d, all_w


# =============================================================================
# 8. DELIVERABLE 5: MATCHED SURGE EVENTS (MATCH A VS MATCH B) + WEEKLY NULL
# =============================================================================

def _match_events(
    events_df: pd.DataFrame,
    pool_df: pd.DataFrame,
    match_cols: list[str],
    k: int = 3,
    caliper: float = 1.5,
) -> tuple[pd.DataFrame, dict]:
    mu = pool_df[match_cols].mean().to_numpy(dtype=float)
    sd = pool_df[match_cols].std().replace(0, 1.0).to_numpy(dtype=float)
    pool_z = (pool_df[match_cols].to_numpy(dtype=float) - mu) / sd
    ev_z = (events_df[match_cols].to_numpy(dtype=float) - mu) / sd

    trees = {}
    pool_indices = {}
    for dec, grp_idx in pool_df.groupby("vol_decile").indices.items():
        if len(grp_idx) >= k:
            trees[dec] = cKDTree(pool_z[grp_idx])
            pool_indices[dec] = grp_idx

    out_cols = [f"{p}_{h}d" for h in (1, 5, 20) for p in ("fwd_abn_vol", "fwd_log_rv")]
    balance_cols = ["ret_1d", "ret_5d", "log_rv_20d", "abn_vol_1d", "log_dvol_60d"]
    bal_t = {c: [] for c in balance_cols}
    bal_c = {c: [] for c in balance_cols}

    matched_rows = []
    ev_reset = events_df.reset_index(drop=True)
    pool_reset = pool_df.reset_index(drop=True)
    n_total = len(ev_reset)
    n_matched = 0

    for i in range(n_total):
        if not np.all(np.isfinite(ev_z[i])):
            continue
        key = ev_reset["vol_decile"].iloc[i]
        if key not in trees:
            continue
        q_k = min(k + 15, len(pool_indices[key]))
        dists, loc_idx = trees[key].query(ev_z[i], k=q_k)
        if np.ndim(dists) == 0:
            dists, loc_idx = np.array([dists]), np.array([loc_idx])
        ev_date = ev_reset["date"].iloc[i]
        ev_ticker = ev_reset["ticker"].iloc[i]

        chosen = []
        for d, li in zip(dists, loc_idx):
            if d > caliper:
                break
            p_i = pool_indices[key][li]
            if pool_reset["ticker"].iloc[p_i] == ev_ticker and abs((pool_reset["date"].iloc[p_i] - ev_date).days) <= 35:
                continue
            chosen.append(p_i)
            if len(chosen) == k:
                break
        if len(chosen) < max(1, min(k, 2)):
            continue

        n_matched += 1
        ctrl = pool_reset.iloc[chosen]
        row = {
            "date": ev_date,
            "week_id": ev_date.to_period("W-FRI").start_time,
            "ticker": ev_ticker,
        }
        for c in balance_cols:
            bal_t[c].append(float(ev_reset[c].iloc[i]))
            bal_c[c].append(float(ctrl[c].mean()))
        for c in out_cols:
            vt = float(ev_reset[c].iloc[i])
            vc = float(ctrl[c].mean())
            row[f"t_{c}"] = vt
            row[f"c_{c}"] = vc
            row[f"diff_{c}"] = vt - vc
        matched_rows.append(row)

    bal_summary = {"n_events_raw": n_total, "n_matched": n_matched}
    for c in balance_cols:
        arr_t = np.array(bal_t[c], dtype=float)
        arr_c = np.array(bal_c[c], dtype=float)
        pooled_sd = np.sqrt(0.5 * (np.nanvar(arr_t) + np.nanvar(arr_c)))
        bal_summary[f"smd_{c}"] = float((np.nanmean(arr_t) - np.nanmean(arr_c)) / max(pooled_sd, 1e-9))
    return pd.DataFrame(matched_rows), bal_summary


def _newey_west_mean_test(series: np.ndarray, maxlags: int = 4) -> dict:
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return {"mean": np.nan, "se": np.nan, "t": np.nan, "p": np.nan, "n": n}
    res = sm.OLS(x, np.ones((n, 1))).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    tstat = float(res.tvalues[0])
    return {"mean": float(res.params[0]), "se": float(res.bse[0]), "t": tstat, "p": float(2.0 * stats.t.sf(abs(tstat), df=n - 1)), "n": n}


def _fama_macbeth_weekly(df: pd.DataFrame, y_col: str, x_col: str, ctrl_cols: list[str], nw_lags: int = 4, min_stocks: int = 20) -> dict:
    cols = [y_col, x_col] + ctrl_cols
    sub = df[["ticker", "week_end"] + cols].dropna().copy()
    betas = []
    for _, g in sub.groupby("week_end", sort=True):
        if len(g) < min_stocks:
            continue
        x = g[x_col].to_numpy(dtype=float)
        xsd = np.std(x, ddof=1)
        if not np.isfinite(xsd) or xsd < 1e-9:
            continue
        x = (x - np.mean(x)) / xsd
        y = g[y_col].to_numpy(dtype=float)
        X = np.column_stack([np.ones(len(g)), x, g[ctrl_cols].to_numpy(dtype=float)])
        if np.linalg.matrix_rank(X) < X.shape[1]:
            continue
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        betas.append(float(coef[1]))
    res = _newey_west_mean_test(np.array(betas), maxlags=nw_lags)
    return {"beta": res["mean"], "t": res["t"], "p": res["p"], "n_weeks": res["n"]}


def _twoway_fe_weekly(df: pd.DataFrame, y_col: str, x_col: str, ctrl_cols: list[str], lag_time: int = 0) -> dict:
    cols = [y_col, x_col] + ctrl_cols
    sub = df[["ticker", "week_end"] + cols].dropna().copy()
    n = len(sub)
    n_firms = sub["ticker"].nunique()
    n_weeks = sub["week_end"].nunique()
    if n < 200 or n_firms < 10 or n_weeks < 20:
        return {"beta": np.nan, "t": np.nan, "p": np.nan, "n": n}
    x_sd = sub[x_col].std()
    if not np.isfinite(x_sd) or x_sd == 0:
        return {"beta": np.nan, "t": np.nan, "p": np.nan, "n": n}
    sub[x_col] = sub[x_col] / x_sd

    c1 = pd.Categorical(sub["ticker"]).codes
    c2 = pd.Categorical(sub["week_end"]).codes
    dem = two_way_demean(sub[cols].to_numpy(dtype=float), c1, c2, max_iter=100, tol=1e-11)
    y = dem[:, 0]
    X = dem[:, 1:]
    k = X.shape[1]
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta
    scores = X * resid[:, None]

    g_f = c1.max() + 1
    s_f = np.zeros((g_f, k))
    np.add.at(s_f, c1, scores)
    m_f = s_f.T @ s_f

    weeks_sorted = np.sort(sub["week_end"].unique())
    w_map = {w: idx for idx, w in enumerate(weeks_sorted)}
    t_codes = sub["week_end"].map(w_map).to_numpy()
    g_t = len(weeks_sorted)
    s_t = np.zeros((g_t, k))
    np.add.at(s_t, t_codes, scores)
    m_t = s_t.T @ s_t
    if lag_time > 0:
        for lag in range(1, lag_time + 1):
            wt = 1.0 - lag / (lag_time + 1.0)
            cross = s_t[lag:].T @ s_t[:-lag]
            m_t += wt * (cross + cross.T)
    m_ft = scores.T @ scores

    v_f = xtx_inv @ ((g_f / max(g_f - 1, 1)) * m_f) @ xtx_inv
    v_t = xtx_inv @ ((g_t / max(g_t - 1, 1)) * m_t) @ xtx_inv
    v_ft = xtx_inv @ m_ft @ xtx_inv
    v_2w = v_f + v_t - v_ft
    var0 = float(v_2w[0, 0]) if v_2w[0, 0] > 0 else float(max(v_f[0, 0], v_t[0, 0]))
    se = float(np.sqrt(max(var0, 1e-18)))
    tstat = float(beta[0] / se)
    pval = float(2.0 * stats.t.sf(abs(tstat), df=max(min(g_f, g_t) - 1, 5)))
    return {"beta": float(beta[0]), "t": tstat, "p": pval, "n": n}


def run_matched_surge_events(daily_xsec: pd.DataFrame, weekly_xsec: pd.DataFrame) -> pd.DataFrame:
    """Deliverable 5: Match A vs Match B volume-confounder expose + 48-stock weekly panel null."""
    daily = daily_xsec[daily_xsec["volume"] > 0].copy()
    daily["log_rv_20d"] = np.log(daily["rv_20d"].clip(lower=1e-4))
    daily["log_dvol_60d"] = np.log1p(daily["med_dvol_60d"].clip(lower=0))
    for h in EVENT_HORIZONS:
        daily[f"fwd_log_rv_{h}d"] = np.log(daily[f"fwd_rv_{h}d"].clip(lower=1e-4))
    daily["vol_decile"] = pd.qcut(daily["rv_20d"].rank(method="first"), 10, labels=False)

    pool_req = ["ret_1d", "ret_5d", "log_rv_20d", "log_dvol_60d", "abn_vol_1d", "vol_decile", "fwd_exret_5d"]
    stock_pool = daily[(daily["log_posts_z"].fillna(0) < 1.0) & (daily["posts"] <= 2)].dropna(subset=pool_req).copy()

    event_defs = {
        "E1_attn_3sd": lambda d: (d["log_posts_z"] >= 3.0) & (d["posts"] >= 5),
        "E4_viral_p10": lambda d: (d["log_posts_z"] >= 2.5) & (d["posts"] >= 10),
    }
    match_specs = {
        "MatchA_PriceVol": (["ret_1d", "ret_5d", "log_rv_20d", "log_dvol_60d"], 1.5),
        "MatchB_PriceVolContempVol": (["ret_1d", "ret_5d", "log_rv_20d", "log_dvol_60d", "abn_vol_1d"], 1.8),
    }

    rows = []
    for ev_name, fn in event_defs.items():
        ev_frames = []
        for _, g in daily.groupby("ticker", sort=True):
            g = g.sort_values("date").reset_index(drop=True)
            sel = select_non_overlapping(fn(g).fillna(False).to_numpy(), cooldown=20)
            if sel.any():
                ev_frames.append(g[sel])
        ev_df = pd.concat(ev_frames, ignore_index=True).dropna(subset=pool_req)

        for mname, (mcols, cal) in match_specs.items():
            matched, bal = _match_events(ev_df, stock_pool, mcols, k=3, caliper=cal)
            is_jf21 = (matched["date"] >= "2021-01-01") & (matched["date"] <= "2021-03-05")
            sub_map = {
                "full_pretest": matched,
                "excl_jf2021": matched[~is_jf21],
                "excl_gme_amc": matched[~matched["ticker"].isin(["GME", "AMC"])],
                "post2021": matched[matched["date"] >= "2022-01-01"],
            }
            for sname, sdf in sub_map.items():
                for out_prefix in ["fwd_abn_vol", "fwd_log_rv"]:
                    for h in (1, 5, 20):
                        col = f"diff_{out_prefix}_{h}d"
                        tcol = f"t_{out_prefix}_{h}d"
                        ccol = f"c_{out_prefix}_{h}d"
                        res = clustered_mean_test(sdf[col].to_numpy(), sdf["week_id"].to_numpy())
                        pct_lift = (np.exp(res["mean"]) - 1.0) * 100.0 if (out_prefix == "fwd_abn_vol" and np.isfinite(res["mean"])) else np.nan
                        rows.append(
                            {
                                "section": "matched_event_study",
                                "event": ev_name,
                                "match_spec": mname,
                                "sample": sname,
                                "outcome": out_prefix,
                                "horizon_d": h,
                                "treated_mean": float(sdf[tcol].mean()),
                                "control_mean": float(sdf[ccol].mean()),
                                "diff_mean": res["mean"],
                                "pct_lift": pct_lift,
                                "se_cl": res["se"],
                                "t_cl": res["t"],
                                "p_t": res["p_t"],
                                "p_wilcoxon": res["p_wilcoxon"],
                                "n_events": int(res["n"]),
                                "n_events_raw": int(bal["n_events_raw"]),
                                "n_matched": int(bal["n_matched"]),
                                "smd_ret_1d": bal["smd_ret_1d"],
                                "smd_ret_5d": bal["smd_ret_5d"],
                                "smd_log_rv_20d": bal["smd_log_rv_20d"],
                                "smd_abn_vol_1d": bal["smd_abn_vol_1d"],
                                "n_hypotheses": np.nan,
                                "n_raw_p05": np.nan,
                                "n_bh_p05": np.nan,
                                "n_holm_p05": np.nan,
                                "min_p": np.nan,
                                "min_p_bh": np.nan,
                                "pct_active_stock_weeks": np.nan,
                            }
                        )

    # Part B: 48-stock weekly cross-sectional panel null (FM & 2-way FE, 96 hypotheses each!)
    pct_active_wk = float((weekly_xsec["posts"] >= 1).mean())
    wdf = weekly_xsec[weekly_xsec["volume_1w"] > 0].copy()
    wdf["log_rv_1w"] = np.log(wdf["rv_1w"].clip(lower=1e-4))
    wdf["log_rv_4w"] = np.log(wdf["rv_4w"].clip(lower=1e-4))
    for col in ["fwd_exret_1w", "fwd_exret_4w", "ret_1w", "ret_4w", "ret_12w", "abn_vol_1w", "fwd_abn_vol_1w", "fwd_abn_vol_4w"]:
        ql, qh = wdf[col].quantile(0.01), wdf[col].quantile(0.99)
        wdf[f"{col}_w"] = wdf[col].clip(lower=ql, upper=qh)

    predictors = ["attn_surge", "log_posts", "greed", "fear", "greed_minus_fear", "gain_share", "dir_disagreement", "finbert"]
    outcomes = [
        ("exret_1w_raw", "fwd_exret_1w", 1, []),
        ("exret_1w_win", "fwd_exret_1w_w", 1, []),
        ("exret_4w_win", "fwd_exret_4w_w", 4, []),
        ("mdd_1w", "fwd_mdd_1w", 1, []),
        ("crash10_1w", "fwd_crash10_1w", 1, []),
        ("crash2sd_1w", "fwd_crash2sd_1w", 1, []),
        ("mdd_4w", "fwd_mdd_4w", 4, []),
        ("log_rv_1w", "fwd_log_rv_1w", 1, []),
        ("log_rv_4w", "fwd_log_rv_4w", 4, []),
        ("abn_vol_1w", "fwd_abn_vol_1w_w", 1, []),
        ("abn_vol_4w", "fwd_abn_vol_4w_w", 4, []),
        ("skew_4w", "fwd_skew_4w", 4, ["skew_4w"]),
    ]
    base_ctrls = ["ret_1w_w", "ret_4w_w", "ret_12w_w", "log_rv_1w", "log_rv_4w", "abn_vol_1w_w", "log_dvol_1w"]
    is_jf21_w = (wdf["week_end"] >= "2021-01-01") & (wdf["week_end"] <= "2021-03-05")

    for sname, sdf in [("full_pretest", wdf), ("excl_jf2021", wdf[~is_jf21_w])]:
        fm_p, fe_p = [], []
        for _, ycol, h, extra in outcomes:
            ctrls = base_ctrls + extra
            nw_lags = 4 if h == 1 else 8
            lag_t = 0 if h == 1 else 4
            for xcol in predictors:
                fm_p.append(_fama_macbeth_weekly(sdf, ycol, xcol, ctrls, nw_lags=nw_lags)["p"])
                fe_p.append(_twoway_fe_weekly(sdf, ycol, xcol, ctrls, lag_time=lag_t)["p"])

        for method_lbl, pvals in [("FamaMacBeth_Weekly48", np.array(fm_p)), ("TwoWayFE_Weekly48", np.array(fe_p))]:
            valid = np.isfinite(pvals)
            p_bh = multipletests(pvals[valid], method="fdr_bh")[1]
            p_holm = multipletests(pvals[valid], method="holm")[1]
            rows.append(
                {
                    "section": "weekly_panel_null",
                    "event": method_lbl,
                    "match_spec": "12_outcomes_x_8_predictors",
                    "sample": sname,
                    "outcome": "all_96_weekly_tests",
                    "horizon_d": -1,
                    "treated_mean": np.nan,
                    "control_mean": np.nan,
                    "diff_mean": np.nan,
                    "pct_lift": np.nan,
                    "se_cl": np.nan,
                    "t_cl": np.nan,
                    "p_t": np.nan,
                    "p_wilcoxon": np.nan,
                    "n_events": int(len(sdf)),
                    "n_events_raw": np.nan,
                    "n_matched": np.nan,
                    "smd_ret_1d": np.nan,
                    "smd_ret_5d": np.nan,
                    "smd_log_rv_20d": np.nan,
                    "smd_abn_vol_1d": np.nan,
                    "n_hypotheses": int(valid.sum()),
                    "n_raw_p05": int((pvals[valid] < 0.05).sum()),
                    "n_bh_p05": int((p_bh < 0.05).sum()),
                    "n_holm_p05": int((p_holm < 0.05).sum()),
                    "min_p": float(np.min(pvals[valid])),
                    "min_p_bh": float(np.min(p_bh)),
                    "pct_active_stock_weeks": pct_active_wk,
                }
            )
    return pd.DataFrame(rows)


# =============================================================================
# 9. DELIVERABLE 6: REFRAMED TIER B2 (PCA CONGRUENCE, WF CONTEMP/FWD, OOS GMM)
# =============================================================================

def run_pca_gmm_tier_b2(
    results_dir: Path,
    mkt_d: pd.DataFrame,
    all_d: pd.DataFrame,
    all_w: pd.DataFrame,
) -> pd.DataFrame:
    """Deliverable 6: Strictly honest reframed Tier B2 PCA+GMM contemporaneous stress audit."""
    hmm = pd.read_csv(results_dir / "hmm" / "stress_prob.csv", parse_dates=["date"])
    hmm = hmm[hmm["date"] < PRETEST_END].copy()
    assert hmm["date"].max() < PRETEST_END

    mkt_d = mkt_d.copy()
    all_d = all_d.copy()
    all_w = all_w.copy()

    for d in (mkt_d, all_d):
        m = d.merge(hmm[["date", "stress_prob_walk_forward"]], on="date", how="left")
        d["hmm_stress_bin"] = np.where(
            m["stress_prob_walk_forward"].notna(),
            (m["stress_prob_walk_forward"] > 0.5).astype(float),
            np.nan,
        )
        d["high_vix"] = (d["vix"] >= 22.0).astype(float)
        d["log_spy_rv_5d"] = np.log(d["spy_rv_5d"].clip(lower=1e-4))
        d["log_spy_rv_20d"] = np.log(d["spy_rv_20d"].clip(lower=1e-4))
        d["log_spy_rv_60d"] = np.log(d["spy_rv_60d"].clip(lower=1e-4))
        d["fwd_log_rv_5d"] = np.log(d["spy_fwd_rv_5d"].clip(lower=1e-4))
        d["fwd_log_rv_20d"] = np.log(d["spy_fwd_rv_20d"].clip(lower=1e-4))
        d["fwd_log_vix_5d"] = d["log_vix"].shift(-5)

    all_w["log_vix"] = np.log(all_w["spy_vix"].clip(lower=1.0))
    all_w["high_vix"] = (all_w["spy_vix"] >= 22.0).astype(float)
    all_w["log_spy_rv_1w"] = np.log(all_w["spy_rv_1w"].clip(lower=1e-4))
    all_w["log_spy_rv_4w"] = np.log(all_w["spy_rv_4w"].clip(lower=1e-4))
    all_w["fwd_log_rv_1w"] = np.log(all_w["spy_fwd_rv_1w"].clip(lower=1e-4))
    all_w["fwd_log_rv_4w"] = np.log(all_w["spy_fwd_rv_4w"].clip(lower=1e-4))

    rows = []

    # (a) PCA scree & split-half Tucker congruence (PC1..PC4)
    for label, df, dcol in [
        ("ALL_WSB_daily", all_d, "date"),
        ("ALL_WSB_weekly", all_w, "week_last_date"),
        ("MARKET_daily", mkt_d, "date"),
    ]:
        sub = df[[dcol] + STATE_10].dropna().copy().reset_index(drop=True)
        X = StandardScaler().fit_transform(sub[STATE_10].to_numpy(dtype=float))
        pca = PCA(random_state=5800).fit(X)
        m1 = sub[dcol] < "2023-01-01"
        m2 = sub[dcol] >= "2023-01-01"
        m_no21 = ~((sub[dcol] >= "2021-01-01") & (sub[dcol] <= "2021-03-05"))
        pca_h1 = PCA(n_components=4, random_state=5800).fit(StandardScaler().fit_transform(sub.loc[m1, STATE_10]))
        pca_h2 = PCA(n_components=4, random_state=5800).fit(StandardScaler().fit_transform(sub.loc[m2, STATE_10]))
        pca_no21 = PCA(n_components=4, random_state=5800).fit(StandardScaler().fit_transform(sub.loc[m_no21, STATE_10]))
        cum = 0.0
        for i in range(4):
            evr = float(pca.explained_variance_ratio_[i])
            cum += evr
            rows.append(
                {
                    "section": "pca_scree",
                    "dataset": label,
                    "sample": "full_pretest",
                    "target": f"PC{i + 1}",
                    "model": "PCA_10var",
                    "metric": "var_explained_and_tucker",
                    "score": evr,
                    "aux_value_1": cum,
                    "aux_value_2": tucker_congruence(pca_h1.components_[i], pca_h2.components_[i]),
                    "aux_value_3": tucker_congruence(pca.components_[i], pca_no21.components_[i]),
                    "p_value": np.nan,
                    "n_obs": int(len(sub)),
                    "n_pos_or_stress": np.nan,
                    "n_euphoria": np.nan,
                }
            )

    # (b) Walk-forward contemporaneous classification (Test 3A: RawLvl_9 vs BearGainOnly vs PCA3+GMM3 vs UnivLvl_4 vs UnivZ_4)
    mnames_3a = [
        "UnivZ_4", "UnivLvl_4", "RawLvl_9", "RawLvl_8_noLogPosts",
        "FearOnly", "BearGainOnly", "PCA3", "GMM3", "PCA3+GMM3",
    ]
    for label, df, dcol, targets, min_tr, step in [
        ("ALL_WSB_daily", all_d, "date", [("log_vix", False), ("high_vix", True), ("hmm_stress_bin", True)], 252, 63),
        ("ALL_WSB_weekly", all_w, "week_last_date", [("log_vix", False), ("high_vix", True)], 52, 13),
    ]:
        req = list(set([dcol] + STATE_9 + UNIV_Z + ["greed", "fear", "gain_share", "log_posts"]))
        sub = df.dropna(subset=req).copy().sort_values(dcol).reset_index(drop=True)
        n = len(sub)
        x_state = sub[STATE_9].to_numpy(dtype=float)
        x_univ_z = sub[UNIV_Z].to_numpy(dtype=float)
        x_univ_lvl = sub[["greed", "fear", "gain_share", "log_posts"]].to_numpy(dtype=float)
        x_fear = sub[["fear"]].to_numpy(dtype=float)
        x_bg = sub[["bear_gain_share"]].to_numpy(dtype=float)
        x_no_lp = sub[[c for c in STATE_9 if c != "log_posts"]].to_numpy(dtype=float)

        for ycol, is_bin in targets:
            y_all = sub[ycol].to_numpy(dtype=float)
            preds = {m: np.full(n, np.nan) for m in mnames_3a}
            for s in range(min_tr, n, step):
                stop = min(s + step, n)
                tr_m = np.isfinite(y_all[:s])
                if tr_m.sum() < 40 or (is_bin and len(np.unique(y_all[:s][tr_m])) < 2):
                    continue
                y_tr = y_all[:s][tr_m]
                sc_s = StandardScaler().fit(x_state[:s][tr_m])
                xs_tr, xs_te = sc_s.transform(x_state[:s][tr_m]), sc_s.transform(x_state[s:stop])
                pca = PCA(n_components=3, random_state=5800).fit(xs_tr)
                p_tr, p_te = pca.transform(xs_tr), pca.transform(xs_te)
                gmm = GaussianMixture(n_components=3, covariance_type="full", reg_covar=1e-3, n_init=3, random_state=5800).fit(xs_tr)
                ord_g = np.argsort(gmm.means_[:, 0])
                g_tr = gmm.predict_proba(xs_tr)[:, ord_g][:, :-1]
                g_te = gmm.predict_proba(xs_te)[:, ord_g][:, :-1]

                def _sc(x_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                    sc = StandardScaler().fit(x_arr[:s][tr_m])
                    return sc.transform(x_arr[:s][tr_m]), sc.transform(x_arr[s:stop])

                fmap = {
                    "UnivZ_4": _sc(x_univ_z),
                    "UnivLvl_4": _sc(x_univ_lvl),
                    "RawLvl_9": (xs_tr, xs_te),
                    "RawLvl_8_noLogPosts": _sc(x_no_lp),
                    "FearOnly": _sc(x_fear),
                    "BearGainOnly": _sc(x_bg),
                    "PCA3": (p_tr, p_te),
                    "GMM3": (g_tr, g_te),
                    "PCA3+GMM3": (np.hstack([p_tr, g_tr]), np.hstack([p_te, g_te])),
                }
                for mname, (xtr_m, xte_m) in fmap.items():
                    if is_bin:
                        clf = LogisticRegression(C=0.5, max_iter=1000).fit(xtr_m, y_tr.astype(int))
                        preds[mname][s:stop] = clf.predict_proba(xte_m)[:, 1]
                    else:
                        reg = Ridge(alpha=10.0).fit(xtr_m, y_tr)
                        preds[mname][s:stop] = reg.predict(xte_m)

            valid = np.isfinite(y_all) & np.isfinite(preds["UnivZ_4"])
            for sname, vm in [
                ("full_pretest", valid),
                ("post2021", valid & (sub[dcol] >= "2022-01-01").to_numpy()),
                ("2023_2025", valid & (sub[dcol] >= "2023-01-01").to_numpy()),
            ]:
                if vm.sum() < 30:
                    continue
                yv = y_all[vm]
                if is_bin and (yv.sum() < 3 or (1 - yv).sum() < 3):
                    continue
                for mname in mnames_3a:
                    pv = preds[mname][vm]
                    sc_val = float(roc_auc_score(yv, pv)) if is_bin else float(stats.spearmanr(yv, pv).statistic)
                    rows.append(
                        {
                            "section": "wf_contemp_classification",
                            "dataset": label,
                            "sample": sname,
                            "target": ycol,
                            "model": mname,
                            "metric": "ROC_AUC" if is_bin else "Spearman_rho",
                            "score": sc_val,
                            "aux_value_1": np.nan,
                            "aux_value_2": np.nan,
                            "aux_value_3": np.nan,
                            "p_value": np.nan,
                            "n_obs": int(vm.sum()),
                            "n_pos_or_stress": int(yv.sum()) if is_bin else np.nan,
                            "n_euphoria": np.nan,
                        }
                    )

    # (c) Strictly OOS GMM regime separation (Test 3B: fit 2020-2022 -> predict 2023-2025 & refit 2022-2025)
    for label, df, dcol, vix_c, rv_c, min_sh in [
        ("ALL_WSB_daily", all_d, "date", "vix", "spy_rv_20d", 20),
        ("ALL_WSB_weekly", all_w, "week_last_date", "spy_vix", "spy_rv_1w", 6),
    ]:
        sub = df.dropna(subset=STATE_9 + [vix_c, rv_c]).copy().reset_index(drop=True)
        # 1. Fit 2020-2022 -> predict strictly OOS 2023-2025
        m_tr = sub[dcol] < "2023-01-01"
        m_te = sub[dcol] >= "2023-01-01"
        sc = StandardScaler().fit(sub.loc[m_tr, STATE_9].to_numpy(float))
        gmm_tr = GaussianMixture(n_components=3, covariance_type="full", reg_covar=1e-3, n_init=15, random_state=5800).fit(
            sc.transform(sub.loc[m_tr, STATE_9].to_numpy(float))
        )
        lab_tr = gmm_tr.predict(sc.transform(sub.loc[m_tr, STATE_9].to_numpy(float)))
        c_fear = int(np.argmax([sub.loc[m_tr].iloc[lab_tr == k]["fear"].mean() for k in range(3)]))
        c_greed = int(np.argmax([sub.loc[m_tr].iloc[lab_tr == k]["greed"].mean() for k in range(3)]))
        lab_te = gmm_tr.predict(sc.transform(sub.loc[m_te, STATE_9].to_numpy(float)))
        te_df = sub.loc[m_te].reset_index(drop=True)

        for yname, ycol in [("VIX", vix_c), ("RV", rv_c)]:
            res = circular_shift_diff_test(te_df[ycol].to_numpy(), lab_te == c_fear, lab_te == c_greed, n_shifts=1000, min_shift=min_sh, seed=5800)
            rows.append(
                {
                    "section": "oos_gmm_separation",
                    "dataset": label,
                    "sample": "fit_2020_2022_predict_2023_2025",
                    "target": yname,
                    "model": "GMM_K3_full",
                    "metric": "stress_minus_euphoria",
                    "score": res["diff"],
                    "aux_value_1": res["mean_a"],
                    "aux_value_2": res["mean_b"],
                    "aux_value_3": np.nan,
                    "p_value": res["p_shift"],
                    "n_obs": int(len(te_df)),
                    "n_pos_or_stress": int((lab_te == c_fear).sum()),
                    "n_euphoria": int((lab_te == c_greed).sum()),
                }
            )

        # 2. Refit purely on 2022-2025
        sp = sub.loc[sub[dcol] >= "2022-01-01"].reset_index(drop=True)
        sc2 = StandardScaler().fit(sp[STATE_9].to_numpy(float))
        gmm2 = GaussianMixture(n_components=3, covariance_type="full", reg_covar=1e-3, n_init=15, random_state=5800).fit(
            sc2.transform(sp[STATE_9].to_numpy(float))
        )
        lab2 = gmm2.predict(sc2.transform(sp[STATE_9].to_numpy(float)))
        cf2 = int(np.argmax([sp.iloc[lab2 == k]["fear"].mean() for k in range(3)]))
        cg2 = int(np.argmax([sp.iloc[lab2 == k]["greed"].mean() for k in range(3)]))
        for yname, ycol in [("VIX", vix_c), ("RV", rv_c)]:
            res = circular_shift_diff_test(sp[ycol].to_numpy(), lab2 == cf2, lab2 == cg2, n_shifts=1000, min_shift=min_sh, seed=5800)
            rows.append(
                {
                    "section": "oos_gmm_separation",
                    "dataset": label,
                    "sample": "refit_2022_2025",
                    "target": yname,
                    "model": "GMM_K3_full",
                    "metric": "stress_minus_euphoria",
                    "score": res["diff"],
                    "aux_value_1": res["mean_a"],
                    "aux_value_2": res["mean_b"],
                    "aux_value_3": np.nan,
                    "p_value": res["p_shift"],
                    "n_obs": int(len(sp)),
                    "n_pos_or_stress": int((lab2 == cf2).sum()),
                    "n_euphoria": int((lab2 == cg2).sum()),
                }
            )

    # (d) Strictly walk-forward FORWARD OOS failure (PriceOnly vs Price+UnivZ/PCA3/GMM3/PCA+GMM)
    daily_price = ["spy_ret_1d", "spy_ret_5d", "spy_ret_20d", "log_spy_rv_5d", "log_spy_rv_20d", "log_spy_rv_60d", "log_vix"]
    daily_fwd = [
        ("fwd_log_rv_5d", "fwd_log_rv_5d", 5),
        ("fwd_log_rv_20d", "fwd_log_rv_20d", 20),
        ("fwd_log_vix_5d", "fwd_log_vix_5d", 5),
        ("fwd_spy_mdd_20d", "spy_fwd_mdd_20d", 20),
    ]
    weekly_price = ["spy_ret_1w", "spy_ret_4w", "spy_ret_12w", "log_spy_rv_1w", "log_spy_rv_4w", "log_vix"]
    weekly_fwd = [
        ("fwd_log_rv_1w", "fwd_log_rv_1w", 1),
        ("fwd_log_rv_4w", "fwd_log_rv_4w", 4),
        ("fwd_spy_mdd_4w", "spy_fwd_mdd_4w", 4),
    ]

    for label, df, dcol, pcols, fwd_targets, min_tr, step, nw_lags in [
        ("ALL_WSB_daily", all_d, "date", daily_price, daily_fwd, 252, 63, 10),
        ("ALL_WSB_weekly", all_w, "week_last_date", weekly_price, weekly_fwd, 52, 13, 4),
    ]:
        req = list(set([dcol] + pcols + STATE_9 + UNIV_Z))
        sub = df.dropna(subset=req).copy().sort_values(dcol).reset_index(drop=True)
        n = len(sub)
        x_wsb = sub[STATE_9].to_numpy(dtype=float)
        x_prc = sub[pcols].to_numpy(dtype=float)
        x_uni = sub[UNIV_Z].to_numpy(dtype=float)
        gmm_cache: dict = {}

        fwd_models = ["PriceOnly", "Price+UnivZ", "Price+PCA3", "Price+GMM3", "Price+PCA+GMM"]
        for tname, ycol, embargo in fwd_targets:
            y_all = sub[ycol].to_numpy(dtype=float)
            preds = {m: np.full(n, np.nan) for m in fwd_models}
            for s in range(min_tr, n, step):
                stop = min(s + step, n)
                tr_end = s - embargo
                if tr_end < max(60, min_tr // 2):
                    continue
                tr_mask = np.isfinite(y_all[:tr_end])
                if tr_mask.sum() < 50:
                    continue
                ckey = (tr_end, int(tr_mask.sum()))
                if ckey not in gmm_cache:
                    sc_w = StandardScaler().fit(x_wsb[:tr_end][tr_mask])
                    xw_tr_c = sc_w.transform(x_wsb[:tr_end][tr_mask])
                    pca_c = PCA(n_components=3, random_state=5800).fit(xw_tr_c)
                    gmm_c = GaussianMixture(n_components=3, covariance_type="full", reg_covar=1e-3, n_init=3, random_state=5800).fit(xw_tr_c)
                    ord_g_c = np.argsort(gmm_c.means_[:, 0])
                    gmm_cache[ckey] = (sc_w, pca_c, gmm_c, ord_g_c)
                sc_w, pca, gmm, ord_g = gmm_cache[ckey]
                xw_tr, xw_te = sc_w.transform(x_wsb[:tr_end][tr_mask]), sc_w.transform(x_wsb[s:stop])
                p_tr, p_te = pca.transform(xw_tr), pca.transform(xw_te)
                g_tr = gmm.predict_proba(xw_tr)[:, ord_g][:, :-1]
                g_te = gmm.predict_proba(xw_te)[:, ord_g][:, :-1]

                sc_p = StandardScaler().fit(x_prc[:tr_end][tr_mask])
                xp_tr, xp_te = sc_p.transform(x_prc[:tr_end][tr_mask]), sc_p.transform(x_prc[s:stop])
                sc_u = StandardScaler().fit(x_uni[:tr_end][tr_mask])
                xu_tr, xu_te = sc_u.transform(x_uni[:tr_end][tr_mask]), sc_u.transform(x_uni[s:stop])
                y_tr = y_all[:tr_end][tr_mask]

                for mname, (xtr_m, xte_m) in [
                    ("PriceOnly", (xp_tr, xp_te)),
                    ("Price+UnivZ", (np.hstack([xp_tr, xu_tr]), np.hstack([xp_te, xu_te]))),
                    ("Price+PCA3", (np.hstack([xp_tr, p_tr]), np.hstack([xp_te, p_te]))),
                    ("Price+GMM3", (np.hstack([xp_tr, g_tr]), np.hstack([xp_te, g_te]))),
                    ("Price+PCA+GMM", (np.hstack([xp_tr, p_tr, g_tr]), np.hstack([xp_te, p_te, g_te]))),
                ]:
                    reg = Ridge(alpha=10.0).fit(xtr_m, y_tr)
                    preds[mname][s:stop] = reg.predict(xte_m)

            valid = np.isfinite(y_all) & np.isfinite(preds["PriceOnly"])
            yv = y_all[valid]
            base_p = preds["PriceOnly"][valid]
            base_r2 = float(r2_score(yv, base_p))
            loss_base = (yv - base_p) ** 2
            for mname in fwd_models:
                pv = preds[mname][valid]
                r2_m = float(r2_score(yv, pv))
                if mname == "PriceOnly":
                    dr2, dm_t, dm_p = np.nan, np.nan, np.nan
                else:
                    dr2 = r2_m - base_r2
                    dm = _dm_newey_west_test((yv - pv) ** 2, loss_base, maxlags=nw_lags)
                    dm_t, dm_p = dm["t"], dm["p"]
                rows.append(
                    {
                        "section": "wf_forward_failure",
                        "dataset": label,
                        "sample": "full_pretest",
                        "target": tname,
                        "model": mname,
                        "metric": "OOS_R2",
                        "score": r2_m,
                        "aux_value_1": dr2,
                        "aux_value_2": dm_t,
                        "aux_value_3": np.nan,
                        "p_value": dm_p,
                        "n_obs": int(valid.sum()),
                        "n_pos_or_stress": np.nan,
                        "n_euphoria": np.nan,
                    }
                )
    return pd.DataFrame(rows)


# =============================================================================
# 10. CLI ENTRY POINT
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Run volatility, microstructure & regime deep-exploration suite.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data", help="Repository data directory.")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results", help="Repository results directory.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "deep_exploration", help="Output directory for the 6 CSVs.")
    parser.add_argument("--workers", type=int, default=min(16, max(1, (os.cpu_count() or 1) // 2)), help="Parallel worker processes for OOS suite.")
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/6] Loading pre-test (< {PRETEST_END:%Y-%m-%d}) volatility panels...", flush=True)
    idx_daily = _load_index_daily_pretest(args.data_dir)
    all_48 = sorted([s for s in idx_daily["scope"].unique() if s != "MARKET"])
    p48_d = _add_clean_volume_and_har_cols(_build_vol_daily_panel(args.data_dir, idx_daily, all_48))
    p8_d = p48_d[p48_d["ticker"].isin(PANEL8_TICKERS)].copy()
    p48_w = _build_vol_weekly_panel(args.data_dir, idx_daily, all_48)
    print(f"      Panel-48 daily={len(p48_d):,}, weekly={len(p48_w):,} ({time.time() - t0:.1f}s)", flush=True)

    t1 = time.time()
    df_ctrl = run_control_collapse(p48_d, max_workers=args.workers)
    df_ctrl.to_csv(args.out_dir / "vol_control_collapse.csv", index=False)
    print(f"[2/6] Saved vol_control_collapse.csv ({len(df_ctrl)} rows, {time.time() - t1:.1f}s)", flush=True)

    t2 = time.time()
    df_dis = run_disagreement_bias(p48_d)
    df_dis.to_csv(args.out_dir / "disagreement_bias.csv", index=False)
    print(f"[3/6] Saved disagreement_bias.csv ({len(df_dis)} rows, {time.time() - t2:.1f}s)", flush=True)

    t3 = time.time()
    df_echo = run_echo_vs_lead_symmetric(p48_d)
    df_echo.to_csv(args.out_dir / "echo_vs_lead_symmetric.csv", index=False)
    print(f"[4/6] Saved echo_vs_lead_symmetric.csv ({len(df_echo)} rows, {time.time() - t3:.1f}s)", flush=True)

    t4 = time.time()
    df_oos = run_oos_suite(args.data_dir, idx_daily, p48_d, p8_d, p48_w, max_workers=args.workers)
    df_oos.to_csv(args.out_dir / "vol_oos_summary.csv", index=False)
    print(f"[5/6] Saved vol_oos_summary.csv ({len(df_oos)} rows, {time.time() - t4:.1f}s)", flush=True)

    t5 = time.time()
    daily_xsec, weekly_xsec, mkt_d, _, all_d, all_w = _build_xsec_panels(args.data_dir)
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=2) as pool:
            fut_ev = pool.submit(run_matched_surge_events, daily_xsec, weekly_xsec)
            fut_b2 = pool.submit(run_pca_gmm_tier_b2, args.results_dir, mkt_d, all_d, all_w)
            df_ev = fut_ev.result()
            df_b2 = fut_b2.result()
    else:
        df_ev = run_matched_surge_events(daily_xsec, weekly_xsec)
        df_b2 = run_pca_gmm_tier_b2(args.results_dir, mkt_d, all_d, all_w)
    df_ev.to_csv(args.out_dir / "matched_surge_events.csv", index=False)
    df_b2.to_csv(args.out_dir / "pca_gmm_regimes_tier_b2.csv", index=False)
    print(
        f"[6/6] Saved matched_surge_events.csv ({len(df_ev)} rows) & "
        f"pca_gmm_regimes_tier_b2.csv ({len(df_b2)} rows, {time.time() - t5:.1f}s)",
        flush=True,
    )
    print(f"DONE in {time.time() - t0:.1f}s total.", flush=True)


if __name__ == "__main__":
    main()
