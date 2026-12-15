"""Fast offline unit tests for Stage-2 deep exploration production pipelines.

Tests core mathematical, causal, parsing, econometric, and ledger functions across:
  - ``src/ocr_audit_and_denoising.py``
  - ``src/volatility_and_microstructure.py``
  - ``src/behavioral_and_archive.py``

Uses only tiny synthetic DataFrames and deterministic RNG seeds (zero network,
zero dependency on ``data/interim/`` or ``data/raw/``).
"""
from __future__ import annotations

from datetime import date
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import behavioral_and_archive as ba
import ocr_audit_and_denoising as oa
import volatility_and_microstructure as vm


# =============================================================================
# Pillar I & Tier B1: OCR Audit, Parser V2, Causal Denoising, Dollar Stakes
# =============================================================================
def test_classify_undecided_row_categories():
    assert oa.classify_undecided_row("abc 123") == "1_tiny_or_garbled_ocr"
    assert oa.classify_undecided_row("Robinhood Investing\nBuying Power $12,345.00\n1D 1W 1M 3M 1Y ALL") == "5_portfolio_summary_pnl_chart"
    assert oa.classify_undecided_row("TSLA Option Chain\n10 Contracts Exp Date 04/18 Breakeven $250.00") == "2_unparsed_option_screen"
    assert oa.classify_undecided_row("Your Position\nShares\n150\nAverage Cost $42.10\nPortfolio Diversity 35%") == "3_unparsed_equity_position_screen"


def test_parse_positions_v2_rules_and_guards():
    syms = {"SPY", "GME", "SQQQ", "TSLA"}
    # R1: date + strike + C/P
    pos_r1, tag_r1 = oa.parse_positions_v2("SPY\n04/18 $500 P\nTotal Return +$1,200", syms, ["SPY"])
    assert "R1_date_strike_cp" in tag_r1
    assert oa.positions_direction(pos_r1) == oa.BEAR

    # R2: OCR typo Ca11s
    pos_r2, tag_r2 = oa.parse_positions_v2("TSLA\n250 Ca11s\nMarket Value $4,500", syms, ["TSLA"])
    assert "R2_call_typo" in tag_r2
    assert oa.positions_direction(pos_r2) == oa.BULL

    # R3: Robinhood equity shares (long bull), and inverse ETF flip (SQQQ -> bear)
    pos_r3, tag_r3 = oa.parse_positions_v2("GME\nYour Position\nShares\n100\nAverage Cost $20.00", syms, ["GME"])
    assert tag_r3 == "R3_equity_shares"
    assert oa.positions_direction(pos_r3) == oa.BULL

    pos_inv, tag_inv = oa.parse_positions_v2("SQQQ\nYour Position\nShares\n500\nAverage Cost $10.00", syms, ["SQQQ"])
    assert tag_inv == "R3_equity_shares"
    assert oa.positions_direction(pos_inv) == oa.BEAR

    # R3 guard: option UI cues must NOT trigger R3 equity shares!
    pos_guard, tag_guard = oa.parse_positions_v2("SPY\nYour Position\nContracts\n10\nBreakeven $500", syms, ["SPY"])
    assert pos_guard == [] and tag_guard == "none"

    # SHORT_RE-only filter excludes ambiguous "shorts" rant, keeps explicit puts
    assert oa.is_clean_text_direction(oa.BEAR, "GME shorts are trapped!", "", ["GME"]) is False
    assert oa.is_clean_text_direction(oa.BEAR, "Bought SPY 500 puts", "", ["SPY"]) is True


def test_causal_denoisers_zero_future_leakage():
    rng = np.random.default_rng(42)
    T = 200
    n = rng.integers(0, 12, size=T).astype(float)
    k = rng.binomial(n.astype(int), 0.35).astype(float)
    half = T // 2

    k_pert, n_pert = k.copy(), n.copy()
    k_pert[half:] = 0.0
    n_pert[half:] = 50.0

    eb1, _, _ = oa.causal_eb_betabinom(k, n, min_history=40, refit_every=20)
    eb2, _, _ = oa.causal_eb_betabinom(k_pert, n_pert, min_history=40, refit_every=20)
    assert np.nanmax(np.abs(eb1[:half] - eb2[:half])) == 0.0

    kf1, _, _ = oa.causal_heteroskedastic_kalman(k, n, min_history=40, refit_every=40)
    kf2, _, _ = oa.causal_heteroskedastic_kalman(k_pert, n_pert, min_history=40, refit_every=40)
    assert np.nanmax(np.abs(kf1[:half] - kf2[:half])) == 0.0


def test_safe_rolling_z_clip_prevents_ar1_explosion():
    # Simulate 65 days of near-constant exponential AR(1) decay followed by a single shock
    vals = 0.35 + 0.001 * (0.85 ** np.arange(70))
    vals[-1] = 0.80
    s = pd.Series(vals)
    z_unclipped = oa.safe_rolling_z(s, window=60, min_std=1e-6, clip=None)
    z_clipped = oa.safe_rolling_z(s, window=60, min_std=1e-6, clip=5.0)
    z_floor = oa.safe_rolling_z(s, window=60, min_std=1e-2, clip=None)
    assert z_unclipped.iloc[-1] > 100.0
    assert z_clipped.iloc[-1] == pytest.approx(5.0)
    assert np.isnan(z_floor.iloc[-1])


def test_extract_ocr_dollars_tiers_and_price_exclusions():
    # Tier 1: labeled stake ignores average cost / strike prices
    st1, pnl1, tier1 = oa.extract_ocr_dollars("SPY $500C\nAvg Cost $450.00\nMarket Value\n$25,400.50\nToday's Return +$3,200.00")
    assert tier1 == "labeled_stake"
    assert st1 == pytest.approx(25400.50)
    assert pnl1 == pytest.approx(3200.0)

    # Tier 2: signed P&L only (symmetric |P&L|)
    st2, pnl2, tier2 = oa.extract_ocr_dollars("Bid $1.20 Ask $1.25\n-$8,500.00 (-42%)")
    assert tier2 == "signed_pnl"
    assert st2 == pytest.approx(8500.0)
    assert pnl2 == pytest.approx(8500.0)

    # Pure strike/price lines must yield NaN
    st0, _, tier0 = oa.extract_ocr_dollars("SPY $500C\nShare Price $501.20\nBreakeven $505.00")
    assert tier0 == "none" and np.isnan(st0)


def test_nw_wald_f_numpy_matches_statsmodels():
    rng = np.random.default_rng(7)
    n = 150
    X = np.column_stack([np.ones(n), rng.normal(size=(n, 3))])
    y = 0.5 + 0.8 * X[:, 1] - 0.4 * X[:, 2] + rng.normal(scale=0.5, size=n)
    stat_np, coef_np = oa.nw_wald_f_numpy(y, X, [1, 2], hac_lags=5)
    fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    wald = fit.f_test(np.eye(4)[[1, 2]])
    assert stat_np == pytest.approx(float(np.squeeze(wald.fvalue)), rel=1e-4)
    assert coef_np == pytest.approx(float(fit.params[[1, 2]].sum()), rel=1e-6)


# =============================================================================
# Pillar II & Tier B2: Volatility, Disagreement Bias, TWFE, Regimes
# =============================================================================
def test_compute_garman_klass_rv_and_qlike():
    dates = pd.date_range("2023-01-02", periods=30, freq="B")
    quiet = pd.DataFrame({"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.1, "adj_close": 100.1}, index=dates)
    noisy = pd.DataFrame({"open": 100.0, "high": 105.0, "low": 95.0, "close": 101.0, "adj_close": 101.0}, index=dates)
    gk_q = vm.compute_garman_klass_rv(quiet)
    gk_n = vm.compute_garman_klass_rv(noisy)
    assert (gk_n["var_gk"] > gk_q["var_gk"]).all()
    assert (gk_q["var_gk"] > 0).all()

    # QLIKE loss is uniquely minimized when pred_var == y_var
    y_var = np.array([0.04, 0.09, 0.16])
    loss_exact = vm.qlike_loss(y_var, y_var).mean()
    loss_over = vm.qlike_loss(y_var, y_var * 1.5).mean()
    loss_under = vm.qlike_loss(y_var, y_var * 0.5).mean()
    assert loss_exact < loss_over and loss_exact < loss_under


def test_unbiased_disagreement_eliminates_count_bias():
    # n < 2 must be NaN; n=2 split (1,1) -> 2/(1) * 4 * 0.5 * 0.5 = 2.0
    d_edge = vm.compute_unbiased_disagreement(np.array([0, 1, 1, 2]), np.array([0, 0, 1, 0]))
    assert np.isnan(d_edge[0]) and np.isnan(d_edge[1])
    assert d_edge[2] == pytest.approx(2.0)
    assert d_edge[3] == pytest.approx(0.0)

    # Monte Carlo unbiasedness check: E[D_unb] == 4*p*(1-p) regardless of sample size n!
    rng = np.random.default_rng(123)
    p = 0.30
    true_d = 4.0 * p * (1.0 - p)  # 0.84
    for n_val in (2, 5, 50):
        bull = rng.binomial(n_val, p, size=50_000)
        bear = n_val - bull
        est = vm.compute_unbiased_disagreement(bull, bear)
        assert float(np.mean(est)) == pytest.approx(true_d, abs=0.015)


def test_panel_twfe_ols_recovers_slope_and_monotonic_r2():
    rng = np.random.default_rng(5800)
    tickers = [f"T{i}" for i in range(10)]
    dates = pd.date_range("2023-01-02", periods=40, freq="B")
    rows = []
    tk_fe = {t: rng.normal(0, 1.0) for t in tickers}
    dt_fe = {d: rng.normal(0, 0.5) for d in dates}
    for t in tickers:
        for d in dates:
            c1 = rng.normal()
            x = 0.4 * c1 + rng.normal()
            y = tk_fe[t] + dt_fe[d] + 1.5 * x + 2.0 * c1 + rng.normal(scale=0.2)
            rows.append({"ticker": t, "date": d, "y": y, "x": x, "c1": c1})
    df = pd.DataFrame(rows)
    r0 = vm.panel_twfe_ols(df, "y", ["x"], [], two_way_cluster=True)
    r1 = vm.panel_twfe_ols(df, "y", ["x"], ["c1"], two_way_cluster=True)
    assert r1["beta"] == pytest.approx(1.5, abs=0.08)
    assert r1["r2_within"] > r0["r2_within"]


def test_tucker_congruence_and_circular_shift_diff():
    v = np.array([1.0, -2.0, 3.0, 0.5])
    assert vm.tucker_congruence(v, 5.0 * v) == pytest.approx(1.0)
    assert vm.tucker_congruence(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(0.0)

    rng = np.random.default_rng(11)
    T = 160
    mask_a = np.zeros(T, dtype=bool)
    mask_b = np.zeros(T, dtype=bool)
    mask_a[20:45] = True
    mask_b[90:120] = True
    y_sig = rng.normal(0, 0.3, size=T) + 4.0 * mask_a - 4.0 * mask_b
    res_sig = vm.circular_shift_diff_test(y_sig, mask_a, mask_b, n_shifts=200, min_shift=15, seed=5800)
    assert res_sig["diff"] > 6.0 and res_sig["p_shift"] < 0.05


# =============================================================================
# Pillar III & IV: Behavioral Mechanisms, Archive Forensics & Global Ledger
# =============================================================================
def test_extract_pure_text_ticker_blocks_ocr_collider():
    assert ba.extract_pure_text_ticker("title", ["SPY", "QQQ"]) == "SPY"
    assert ba.extract_pure_text_ticker("body", ["TSLA"]) == "TSLA"
    # OCR-derived or missing tickers MUST map to NO_TEXT_TICKER to prevent collider bias!
    assert ba.extract_pure_text_ticker("ocr", ["GME"]) == "NO_TEXT_TICKER"
    assert ba.extract_pure_text_ticker("none", ["GME"]) == "NO_TEXT_TICKER"
    assert ba.extract_pure_text_ticker("title", []) == "NO_TEXT_TICKER"


def test_extract_option_expiry_dte_and_host_and_session():
    post_dt = date(2024, 5, 10)
    assert ba.extract_option_expiry_dte("SPY240510C00520000", post_dt) == 0
    assert ba.extract_option_expiry_dte("SPY 05/17 $525 Call", post_dt) == 7
    assert ba.extract_option_expiry_dte("SPY 05/03 $510 Put", post_dt) == -7

    assert ba.classify_image_host(["https://i.redd.it/abc.png"]) == "i.redd.it"
    assert ba.classify_image_host(["https://i.imgur.com/xyz.jpg"]) == "imgur"
    assert ba.classify_image_host([]) == "none"

    assert ba.classify_session_bucket(1, 8.0) == "premarket_0400_0930"
    assert ba.classify_session_bucket(1, 10.0) == "open_0930_1100"
    assert ba.classify_session_bucket(5, 12.0) == "weekend"


def test_ols_fe_cluster_and_global_multiplicity_ledger():
    rng = np.random.default_rng(99)
    rows = []
    for d in range(25):
        for tk in ("AAPL", "TSLA", "SPY", "NVDA"):
            x = rng.normal()
            y = 0.2 * d + (0.5 if tk == "SPY" else -0.1) + 0.04 * x + rng.normal(scale=0.01)
            rows.append({"trade_date": d, "txt_ticker": tk, "y": y, "x": x})
    res = ba.ols_fe_cluster(pd.DataFrame(rows), "y", ["x"], ["trade_date", "txt_ticker"], "trade_date")
    assert res["beta"][0] == pytest.approx(0.04, abs=0.005)
    assert res["t"][0] > 10.0

    ledger = ba.build_global_multiplicity_ledger()
    assert int(ledger["n_tests"].sum()) == 7242
    assert int(ledger["n_genuine_fwd_improvements"].sum()) == 0
    assert set(ledger["track"].unique()) == {
        "Track1_Volatility_Volume",
        "Track2_Behavioral_Archive",
        "Track3_CrossSection_Regimes",
        "Track4_OCR_Denoising_Stakes",
    }
