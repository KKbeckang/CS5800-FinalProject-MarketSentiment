#!/usr/bin/env python3
"""Figures for the presentation and the report, from the saved results.

Each figure is drawn from files the pipeline already wrote; nothing is refit except
the per-year breakdown of the price-only model, which repeats the walk-forward run
on pre-test days only.

Example
-------
    python src/make_figures.py

Output
------
    results/figures/april2025.png        SPY and bullish/bearish Gain posts around the April 2025 sell-off
    results/figures/echo_profile.png     correlation of the index with past and future SPY returns
    results/figures/main_contrast.png    what adding direction changes in ROC-AUC, pre-test and test year
    results/figures/auc_by_year.png      price-only drawdown model, ROC-AUC by year
    results/figures/ablation.png         what all Reddit features add to price, six models (pre-test ablation)
    results/figures/calibration.png      predicted against observed rates, L2 logistic, pre-test
    results/figures/lasso_path.png       LASSO coefficient paths and the one-SE choice, pre-test (exploratory)
    results/figures/hmm_regimes.png      HMM stress regimes on SPY, and the index around stress onsets (exploratory)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import train_models as tm  # noqa: E402

# Validated two-series palette (dataviz reference slots 1 and 2) on the deck's light surface.
SURFACE, INK, MUTED, GRID = "#F7F6F2", "#14213D", "#4A5568", "#D9D7CF"
BLUE, ORANGE = "#257de0", "#f47230"

# Publication-grade Okabe-Ito + slate palette for the IEEE report figures (pure white canvas).
P_WHITE = "#FFFFFF"
P_NAVY = "#1E293B"
P_SLATE = "#334155"
P_MUTED = "#64748B"
P_GRID = "#E2E8F0"
P_SUBTLE = "#F8FAFC"
P_BLUE = "#0072B2"
P_SKY = "#56B4E9"
P_TEAL = "#009E73"
P_CORAL = "#D55E00"
P_AMBER = "#E69F00"
P_PURPLE = "#CC79A7"
P_RED = "#B91C1C"

MODEL_NAMES = {"logit_l2": "Logistic (L2)", "logit_l1": "Logistic (L1)", "svm_rbf": "RBF SVM", "mlp": "MLP",
               "random_forest": "Random forest", "gbdt": "Gradient boosting"}


def paper_style() -> None:
    """Clean white-canvas publication style for IEEE two-column report figures."""
    plt.rcParams.update({
        "font.family": ["DejaVu Sans", "Segoe UI", "Arial"],
        "font.size": 13,
        "text.color": P_NAVY,
        "axes.facecolor": P_WHITE,
        "figure.facecolor": P_WHITE,
        "savefig.facecolor": P_WHITE,
        "axes.edgecolor": "#94A3B8",
        "axes.linewidth": 0.9,
        "axes.labelcolor": P_NAVY,
        "axes.labelsize": 13,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "xtick.color": P_SLATE,
        "ytick.color": P_SLATE,
        "xtick.labelsize": 11.5,
        "ytick.labelsize": 11.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "legend.frameon": True,
        "legend.facecolor": P_WHITE,
        "legend.edgecolor": "#CBD5E1",
        "legend.framealpha": 0.95,
        "legend.fontsize": 11,
    })


def _draw_card(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    header_h: float,
    title: str,
    lines: list[tuple[str, str]],
    accent: str,
    fill: str,
    title_fs: float = 12.5,
    body_fs: float = 11.0,
) -> None:
    """Draw a rounded pipeline card with a seamless top header band and crisp body lines."""
    # Outer card fill
    card_bg = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.14",
        facecolor=fill, edgecolor="none", zorder=2,
    )
    ax.add_patch(card_bg)
    # Seamless top header bar: rounded top matching card, flat bottom inside card
    hdr_top = mpatches.FancyBboxPatch(
        (x, y + h - header_h), w, header_h,
        boxstyle="round,pad=0.0,rounding_size=0.14",
        facecolor=accent, edgecolor="none", zorder=3,
    )
    ax.add_patch(hdr_top)
    hdr_flat = mpatches.Rectangle(
        (x, y + h - header_h), w, 0.16,
        facecolor=accent, edgecolor="none", zorder=3,
    )
    ax.add_patch(hdr_flat)
    # Crisp outer border framing both fill and header
    card_edge = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.14",
        facecolor="none", edgecolor=accent, linewidth=1.7, zorder=5,
    )
    ax.add_patch(card_edge)
    ax.text(
        x + w / 2, y + h - header_h / 2, title,
        ha="center", va="center", fontsize=title_fs, fontweight="bold",
        color=P_WHITE, zorder=6,
    )
    # Body lines evenly spaced inside remaining area with generous top/bottom padding
    body_top = y + h - header_h - 0.28
    body_bot = y + 0.24
    n_lines = len(lines)
    ys = np.linspace(body_top, body_bot, n_lines) if n_lines > 1 else [(body_top + body_bot) / 2]
    for yi, (txt, style_kind) in zip(ys, lines):
        weight = "bold" if style_kind in ("bold", "accent") else "normal"
        fstyle = "italic" if style_kind == "italic" else "normal"
        color = accent if style_kind == "accent" else (P_MUTED if style_kind == "italic" else P_NAVY)
        ax.text(
            x + w / 2, yi, txt,
            ha="center", va="center", fontsize=body_fs,
            fontweight=weight, fontstyle=fstyle, color=color, zorder=6,
        )


def fig1_pipeline(out: Path, deep: Path | None = None) -> None:
    """Fig. 1: End-to-end study architecture and leakage-safe validation schematic."""
    paper_style()
    v2_gain_txt = "Parser V2 (+7,530)"
    v2_prec_txt = "96.4% clean holdout"
    ml_spy_txt = "ML ceiling: 0.553 SPY"
    total_tests_txt = "7,242 Holm / BH Tests (4 Pillars)"
    if deep is not None:
        om_path = deep / "ocr_ml_and_parser_v2.csv"
        if om_path.exists():
            om = pd.read_csv(om_path)
            net_row = om[(om["section"] == "parser_v2_composition") & (om["variant"] == "net_decided_gain_corpus")]
            if len(net_row):
                v2_gain_txt = f"Parser V2 (+{int(round(net_row['decided_n'].iloc[0])):,})"
            prec_row = om[(om["section"] == "parser_v2_ablation") & (om["variant"] == "V2_R1_R2_R3_full") & (om["eval_set"] == "Holdout_UnkTxt_Clean")]
            if len(prec_row):
                v2_prec_txt = f"{100 * prec_row['overall_prec'].iloc[0]:.1f}% clean holdout"
            ens_row = om[(om["section"] == "ml_holdout") & (om["variant"] == "ocr_full") & (om["model"] == "Ensemble_OCR") & (om["eval_set"] == "Holdout_UnkTxt_Clean")]
            if len(ens_row):
                ml_spy_txt = f"ML ceiling: {ens_row['auc_market'].iloc[0]:.3f} SPY"
        gl_path = deep / "global_multiplicity_ledger.csv"
        if gl_path.exists():
            gl = pd.read_csv(gl_path)
            total_tests_txt = f"{int(gl['n_tests'].sum()):,} Holm / BH Tests (4 Pillars)"

    fig, ax = plt.subplots(figsize=(13.4, 4.45))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.985, bottom=0.015)
    ax.set_xlim(0.0, 13.4)
    ax.set_ylim(0.0, 4.45)
    ax.axis("off")

    # Main pipeline boxes (left to right, y=0.94..4.28)
    y0, h_main, hdr_h = 0.94, 3.34, 0.56
    boxes = [
        (
            0.08, 2.12, "1. WSB Corpus", "#1E3A5F", "#F8FAFC",
            [
                ("329,015 posts", "bold"),
                ("Gain 66% · Loss 34%", "normal"),
                ("Jan 2020 – Oct 2026", "normal"),
                ("SPY, VIX & 48 stocks", "normal"),
                ("Archive break: Jul '23", "italic"),
            ],
        ),
        (
            2.48, 2.02, "2. NYSE Clock", P_BLUE, "#F0F7FF",
            [
                ("4:00 PM ET Close", "bold"),
                ("Exact UTC alignment", "normal"),
                ("Post-close → next day", "normal"),
                ("Zero look-ahead", "accent"),
                ("56% pre · 44% intra", "italic"),
            ],
        ),
        (
            4.78, 2.38, "3. Direction & OCR", P_TEAL, "#F0FBF7",
            [
                ("2-Layer OCR + Text", "bold"),
                ("90.8% blind precision", "normal"),
                (v2_gain_txt, "bold"),
                (v2_prec_txt, "accent"),
                (ml_spy_txt, "italic"),
            ],
        ),
        (
            7.44, 2.16, "4. Causal Denoising", P_CORAL, "#FFF8F3",
            [
                ("EB Beta-Binomial", "bold"),
                (r"Kalman ($R_t = v_0/n_t$)", "bold"),
                ("9.5× WSB pooling", "normal"),
                ("Noise: 60% → 18–22%", "accent"),
                ("Bit-exact causal", "italic"),
            ],
        ),
    ]

    for bx, bw, title, accent, fill, lines in boxes:
        _draw_card(ax, bx, y0, bw, h_main, hdr_h, title, lines, accent, fill, title_fs=12.4, body_fs=11.0)

    # Arrows between boxes 1 -> 2 -> 3 -> 4
    y_mid = y0 + (h_main - hdr_h) / 2
    for x_start, x_end in [(2.21, 2.47), (4.51, 4.77), (7.17, 7.43)]:
        arr = mpatches.FancyArrowPatch(
            (x_start, y_mid), (x_end, y_mid),
            arrowstyle="-|>,head_length=6.5,head_width=4.2",
            color=P_SLATE, linewidth=2.0, zorder=5,
        )
        ax.add_patch(arr)

    # Split panel on right (x=10.10..13.32, w=3.22)
    sx, sw = 10.10, 3.22
    # Top split: Pre-Test Exploration
    _draw_card(
        ax, sx, 2.40, sw, 1.88, 0.50,
        "Pre-Test Exploration",
        [
            ("Jan 2020 – Oct 2025 (310k posts)", "bold"),
            ("Expanding WF + 20d Embargo", "normal"),
            (total_tests_txt, "accent"),
            ("Echo, HAR-RV, 0DTE & Archive", "italic"),
        ],
        P_BLUE, "#EFF6FF",
        title_fs=12.4, body_fs=10.8,
    )
    # Embargo barrier divider between Pre-Test and Test Year
    y_div = 2.09
    ax.plot([sx, sx + sw], [y_div, y_div], color=P_RED, linestyle="--", linewidth=1.4, zorder=4)
    ax.text(
        sx + sw / 2, y_div, "Cutoff < Nov 1, 2025  |  20d Embargo",
        ha="center", va="center", fontsize=9.6, fontweight="bold", color=P_RED,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor=P_RED, linewidth=1.1),
        zorder=6,
    )
    # Bottom split: Held-Out Test Year
    _draw_card(
        ax, sx, 0.16, sw, 1.62, 0.48,
        "Held-Out Test Year",
        [
            ("Nov 2025 – Oct 2026 (19k posts)", "bold"),
            ("Frozen Pre-Test Models", "normal"),
            ("Evaluated Once (ΔAUC ≈ 0)", "accent"),
        ],
        P_RED, "#FFF5F5",
        title_fs=12.4, body_fs=10.8,
    )

    # Fork arrows from Box 4 (x=9.60) to Top & Bottom split cards
    x_fork_start = 9.61
    x_fork_mid = 9.85
    ax.plot([x_fork_start, x_fork_mid], [y_mid, y_mid], color=P_SLATE, linewidth=2.0, zorder=5)
    ax.plot([x_fork_mid, x_fork_mid], [0.97, 3.34], color=P_SLATE, linewidth=2.0, zorder=5)
    for y_target in (3.34, 0.97):
        arr = mpatches.FancyArrowPatch(
            (x_fork_mid, y_target), (sx - 0.02, y_target),
            arrowstyle="-|>,head_length=6.5,head_width=4.2",
            color=P_SLATE, linewidth=2.0, zorder=5,
        )
        ax.add_patch(arr)

    # Bottom methodological rigor bar beneath Boxes 1-4
    guard_bar = mpatches.FancyBboxPatch(
        (0.08, 0.16), 9.52, 0.56,
        boxstyle="round,pad=0.0,rounding_size=0.12",
        facecolor="#F1F5F9", edgecolor="#94A3B8", linewidth=1.2, zorder=2,
    )
    ax.add_patch(guard_bar)
    ax.text(
        0.08 + 9.52 / 2, 0.44,
        "Leakage & Inference Guards:  < Nov 2025 Slicing  •  Circular-Shift p  •  2-Way Cluster SE  •  Text-Only Ticker FE",
        ha="center", va="center", fontsize=10.0, fontweight="bold", color=P_SLATE, zorder=3,
    )

    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def fig2_echo_and_denoising(
    profile_path: Path,
    models_test: Path,
    denoise_path: Path,
    out: Path,
    reach: int = 10,
) -> None:
    """Fig. 2: SPY return echo profile + test-year null (left) and causal denoising proof (right)."""
    paper_style()
    prof = pd.read_csv(profile_path)
    prof = prof[prof["k"].between(-reach, reach)]
    den = pd.read_csv(denoise_path)
    ve = den[den["section"] == "variance_and_echo"].copy()

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(13.5, 4.75),
        gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.24},
    )

    # --- Panel (a): SPY Cross-Correlation Echo Profile ---
    ax_l.axvspan(-reach - 0.5, 0.0, color="#F1F5F9", zorder=0)
    ax_l.axvline(0.0, color="#94A3B8", linestyle="--", linewidth=1.0, zorder=1)
    ax_l.axhline(0.0, color="#64748B", linewidth=1.0, zorder=1)
    ax_l.grid(axis="y", color=P_GRID, linewidth=0.8, zorder=0)
    ax_l.set_axisbelow(True)

    series_spec = [
        ("greed_z", P_BLUE, "o", "-", 2.2, "Greed (bull Gain)"),
        ("fear_z", P_CORAL, "s", "-", 2.2, "Fear (bull Loss/bear Gain)"),
        ("gain_share_z", "#94A3B8", "^", "--", 1.5, "Gain share (no dir.)"),
    ]
    for col, color, marker, ls, lw, lbl in series_spec:
        part = prof[prof["column"] == col].sort_values("k")
        ax_l.plot(
            part["k"], part["corr_return"], color=color, linestyle=ls, linewidth=lw,
            marker=marker, markersize=5.2, markeredgecolor=P_WHITE, markeredgewidth=0.9,
            label=lbl, zorder=3 if col != "gain_share_z" else 2,
        )

    g_peak = float(prof[(prof["column"] == "greed_z") & (prof["k"] == -1)]["corr_return"].iloc[0])
    f_peak = float(prof[(prof["column"] == "fear_z") & (prof["k"] == -1)]["corr_return"].iloc[0])
    fut_max = float(
        prof[(prof["column"].isin(["greed_z", "fear_z"])) & (prof["k"] >= 1)]["corr_return"].abs().max()
    )

    ax_l.annotate(
        f"k = −1: +{g_peak:.2f}", xy=(-1, g_peak), xytext=(-4.5, 0.24),
        fontsize=10.2, fontweight="bold", color=P_BLUE,
        arrowprops=dict(arrowstyle="->", color=P_BLUE, lw=1.2, shrinkA=2, shrinkB=4),
        ha="center", va="center",
    )
    ax_l.annotate(
        f"k = −1: {f_peak:+.2f}".replace("-", "−"), xy=(-1.08, f_peak + 0.005), xytext=(-5.6, -0.19),
        fontsize=10.2, fontweight="bold", color=P_CORAL,
        arrowprops=dict(arrowstyle="->", color=P_CORAL, lw=1.2, shrinkA=2, shrinkB=4, connectionstyle="arc3,rad=-0.12"),
        ha="center", va="center", zorder=7,
    )

    ax_l.text(-reach + 0.25, 0.445, "Past SPY returns\n(before posts)", fontsize=9.8, color=P_SLATE, va="top", fontweight="bold")
    ax_l.text(0.45, 0.445, f"Future SPY returns (k ≥ 1)\n|r| ≤ {fut_max:.3f}, Fwd Holm p = 1.00", fontsize=9.6, color=P_MUTED, va="top")

    ax_l.set_xlim(-reach - 0.5, reach + 0.5)
    ax_l.set_ylim(-0.48, 0.48)
    ax_l.set_xticks(range(-reach, reach + 1, 2))
    ax_l.set_xlabel("Trading days relative to post day (k)")
    ax_l.set_ylabel("Correlation with SPY return")
    ax_l.set_title("(a) SPY Return Echo & Held-Out Test Null", loc="left", pad=10)
    ax_l.legend(loc="lower left", fontsize=8.8, handlelength=1.8, borderpad=0.3, labelspacing=0.22)

    # Clean inset box in bottom-right future dead-zone: Held-Out Test Year linear contrasts
    dd_test = pd.read_csv(models_test / "MARKET_drawdown_contrasts.csv")
    rb_test = pd.read_csv(models_test / "MARKET_rebound_contrasts.csv")
    inset_rows = []
    for kind_lbl, df_t in [("DD", dd_test), ("RB", rb_test)]:
        sub = df_t[(df_t["group"] == "tone_gain_direction") & (df_t["versus"] == "tone_gain")].set_index("model")
        for m_key, m_lbl in [("logit_l2", "L2"), ("logit_l1", "L1")]:
            r = sub.loc[m_key]
            inset_rows.append((f"{kind_lbl} {m_lbl}", float(r["diff"]), float(r["low"]), float(r["high"])))

    ax_in = ax_l.inset_axes([0.625, 0.08, 0.355, 0.32])
    ax_in.set_facecolor("#F8FAFC")
    for sp in ("top", "right"):
        ax_in.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_in.spines[sp].set_color("#94A3B8")
        ax_in.spines[sp].set_linewidth(0.8)
    ax_in.axvline(0.0, color=P_MUTED, linestyle="--", linewidth=0.9)
    y_in = np.arange(len(inset_rows))
    for yi, (lbl, d, lo, hi) in enumerate(inset_rows):
        c_in = P_BLUE if lbl.startswith("DD") else P_TEAL
        ax_in.hlines(yi, lo, hi, color=c_in, linewidth=2.0)
        ax_in.plot(d, yi, "o", color=c_in, markersize=4.6, markeredgecolor=P_WHITE, markeredgewidth=0.6)
    ax_in.set_yticks(y_in, [r[0] for r in inset_rows], fontsize=8.0)
    ax_in.invert_yaxis()
    ax_in.set_xlim(-0.036, 0.032)
    ax_in.set_xticks([-0.02, 0.0, 0.02])
    ax_in.set_xticklabels(["−.02", "0", "+.02"], fontsize=7.8)
    ax_in.set_title("Test Yr (25–26) ΔAUC", fontsize=8.5, fontweight="bold", color=P_NAVY, pad=3)

    # --- Panel (b): Causal Denoising Proof (1d sharpness vs 5d echo & noise share) ---
    specs = [
        ("MARKET_V1_Baseline", "Laplace", "SPY V1\nLaplace\n(4.2/d)"),
        ("MARKET_V2_Parser", "EWMA5_Laplace", "SPY V2\nEWMA5\n(naive)"),
        ("MARKET_V2_Parser", "Kalman_Het", "SPY V2\nKalman\n(adaptive)"),
        ("ALL_WSB_V2_Parser", "Laplace", "9.5× WSB\nLaplace\n(39.3/d)"),
        ("ALL_WSB_V2_Parser", "Kalman_Het", "9.5× WSB\nKalman\n(39.3/d)"),
    ]
    r1_vals, r5_vals, noise_lbls, x_labels = [], [], [], []
    for sc, dn, xlbl in specs:
        row = ve[(ve["scope"] == sc) & (ve["denoiser"] == dn)].iloc[0]
        r1_vals.append(abs(float(row["corr_fear_r1lag"])))
        r5_vals.append(abs(float(row["corr_fear_r5"])))
        ns = row["fear_noise_share"]
        ns_g = row["greed_noise_share"]
        if pd.notna(ns) and pd.notna(ns_g):
            noise_lbls.append(f"Noise:\n{100 * 0.5 * (ns + ns_g):.0f}%")
        else:
            noise_lbls.append("Smoothed\n(smears 1d)")
        x_labels.append(xlbl)

    x = np.arange(len(specs))
    w = 0.35
    ax_r.grid(axis="y", color=P_GRID, linewidth=0.8, zorder=0)
    ax_r.set_axisbelow(True)

    c_r1 = [P_CORAL if i == 1 else P_BLUE for i in range(len(specs))]
    ax_r.bar(x - w / 2 - 0.015, r1_vals, width=w, color=c_r1, edgecolor=P_WHITE, linewidth=0.8, zorder=3)
    ax_r.bar(x + w / 2 + 0.015, r5_vals, width=w, color=P_TEAL, edgecolor=P_WHITE, linewidth=0.8, zorder=3)

    for i, (v1, v5) in enumerate(zip(r1_vals, r5_vals)):
        lbl_1 = f"{v1:.2f}\n(−15%)" if i == 1 else f"{v1:.2f}"
        ax_r.text(x[i] - w / 2 - 0.015, v1 + 0.012, lbl_1, ha="center", va="bottom",
                  fontsize=9.2 if i == 1 else 9.6, fontweight="bold", color=P_CORAL if i == 1 else P_BLUE)
        ax_r.text(x[i] + w / 2 + 0.015, v5 + 0.012, f"{v5:.2f}", ha="center", va="bottom",
                  fontsize=9.6, fontweight="bold", color=P_TEAL)
        ax_r.text(x[i], 0.035, noise_lbls[i], ha="center", va="bottom", fontsize=8.0,
                  color=P_WHITE, fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.16", facecolor="#1E293B", alpha=0.82, edgecolor="none"), zorder=5)

    # Forward null pill cleanly centered at top above legend (dynamic counts from CSV)
    n_spy_ll = int((den["section"] == "spy_leadlag_strict").sum())
    n_wf = int((den["section"] == "wf_contrasts_strict").sum())
    ax_r.text(
        0.52, 0.97, f"All {n_spy_ll} denoised series: Fwd Holm p = 1.00 (pure echo, 0/{n_wf} WF)",
        transform=ax_r.transAxes, ha="center", va="top", fontsize=8.6, fontweight="bold", color=P_NAVY,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F1F5F9", edgecolor="#94A3B8", linewidth=0.9),
    )

    handles = [
        mpatches.Patch(facecolor=P_BLUE, label=r"1d echo $|r(\mathrm{Fear}_t, r_{t-1})|$ (EWMA5 drop in coral)"),
        mpatches.Patch(facecolor=P_TEAL, label=r"5d echo $|r(\mathrm{Fear}_t, r_{5d})|$ (Kalman keeps 1d sharp)"),
    ]
    ax_r.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.88), fontsize=8.8, borderpad=0.3, labelspacing=0.25)
    ax_r.set_xticks(x, x_labels, fontsize=9.6)
    ax_r.set_ylim(0.0, 0.84)
    ax_r.set_ylabel("Absolute correlation with past SPY returns")
    ax_r.set_title("(b) Causal Denoising Sharpens Echo, Not Forecasts", loc="left", pad=10)

    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def fig3_vol_control_collapse(
    collapse_path: Path,
    surge_path: Path,
    sym_path: Path,
    oos_path: Path,
    out: Path,
) -> None:
    """Fig. 3: Common-sample HAR-RV control collapse (left) and Match A vs B + echo/lead asymmetry (right)."""
    paper_style()
    vc = pd.read_csv(collapse_path)
    ms = pd.read_csv(surge_path)
    el = pd.read_csv(sym_path)
    vo = pd.read_csv(oos_path)

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(13.8, 4.85),
        gridspec_kw={"width_ratios": [1.0, 1.08], "wspace": 0.42},
    )

    # --- Panel (a): Common-Sample HAR-RV Control-Collapse Ladder (N=65,546) ---
    ladder_order = ["L0_TWFE_only", "L1_1d_lag", "L2_HAR_RV", "L3_HAR_RV+Lev", "L4_Full_HAR+Vol"]
    ladder_labels = ["L0\nTWFE", "L1\n+1d Lag", "L2\n+HAR-RV", "L3\n+Leverage", "L4\n+HAR-Vol"]
    sub_lp = vc[(vc["sample"] == "CommonSample_Full") & (vc["target"] == "tgt_log_rv_gk_1") & (vc["predictor"] == "log_posts")].set_index("ladder_level").loc[ladder_order]
    sub_dc = vc[(vc["sample"] == "CommonSample_Full") & (vc["target"] == "tgt_log_rv_gk_1") & (vc["predictor"] == "disagree_cn")].set_index("ladder_level").loc[ladder_order]
    n_obs = int(sub_lp["n_obs"].iloc[0])

    x = np.arange(len(ladder_order))
    ax_l.axhspan(0.0, 1.96, color="#F1F5F9", zorder=0)
    ax_l.axhline(1.96, color=P_RED, linestyle="--", linewidth=1.2, zorder=1)
    ax_l.text(0.06, 1.62, "Null zone (|t| < 1.96)", fontsize=9.2, color=P_RED, fontweight="bold", va="top")
    ax_l.grid(axis="y", color=P_GRID, linewidth=0.8, zorder=0)
    ax_l.set_axisbelow(True)

    l1, = ax_l.plot(
        x, sub_lp["t_2w"].to_numpy(), color=P_CORAL, linewidth=2.4, marker="o", markersize=7.5,
        markeredgecolor=P_WHITE, markeredgewidth=1.2, label="Post volume (log_posts) t-stat", zorder=4,
    )
    l2, = ax_l.plot(
        x, sub_dc["t_2w"].to_numpy(), color=P_BLUE, linewidth=2.2, marker="s", markersize=7.0,
        markeredgecolor=P_WHITE, markeredgewidth=1.2, label="Naive disagreement (disagree_cn) t-stat", zorder=4,
    )

    # Annotate L0 and L4 t-stats cleanly
    ax_l.text(0.08, sub_lp["t_2w"].iloc[0] + 0.35, f"{sub_lp['t_2w'].iloc[0]:.1f}", color=P_CORAL, fontsize=10.2, fontweight="bold")
    ax_l.text(0.08, sub_dc["t_2w"].iloc[0] + 0.35, f"{sub_dc['t_2w'].iloc[0]:.1f}", color=P_BLUE, fontsize=10.2, fontweight="bold")
    p_sh_lp = float(sub_lp["p_shift"].iloc[-1])
    p_sh_dc = float(sub_dc["p_shift"].iloc[-1])
    ax_l.annotate(
        f"t={sub_lp['t_2w'].iloc[-1]:.2f}\n(p_shift={p_sh_lp:.2f})",
        xy=(4, sub_lp["t_2w"].iloc[-1]), xytext=(3.15, 0.32),
        fontsize=9.0, fontweight="bold", color=P_CORAL, ha="center", va="bottom",
        arrowprops=dict(arrowstyle="->", color=P_CORAL, lw=1.1), zorder=6,
    )
    ax_l.annotate(
        f"t={sub_dc['t_2w'].iloc[-1]:.2f} (p={p_sh_dc:.2f})",
        xy=(4, sub_dc["t_2w"].iloc[-1]), xytext=(3.15, 3.15),
        fontsize=9.0, fontweight="bold", color=P_BLUE, ha="center", va="bottom",
        arrowprops=dict(arrowstyle="->", color=P_BLUE, lw=1.1), zorder=6,
    )

    ax_l.set_xticks(x, ladder_labels, fontsize=10.0)
    ax_l.set_xlim(-0.25, 4.35)
    ax_l.set_ylim(0.0, 13.4)
    ax_l.set_ylabel("Two-way clustered t-statistic (1d GK RV)")
    ax_l.set_title(f"(a) Common-Sample Control Collapse (N = {n_obs:,})", loc="left", pad=10)

    # Secondary axis: monotonic Within-R^2
    ax_l2 = ax_l.twinx()
    ax_l2.spines["top"].set_visible(False)
    ax_l2.spines["right"].set_color(P_TEAL)
    l3, = ax_l2.plot(
        x, sub_lp["r2_within"].to_numpy(), color=P_TEAL, linewidth=2.0, linestyle="--",
        marker="^", markersize=6.8, markeredgecolor=P_WHITE, markeredgewidth=0.9,
        label="Within-R² (right axis)", zorder=3,
    )
    ax_l2.set_ylim(0.0, 0.48)
    ax_l2.set_ylabel("Within-R² (monotonic across L0–L4)", color=P_TEAL, fontsize=11.5)
    ax_l2.tick_params(axis="y", colors=P_TEAL)
    ax_l2.text(4.0, sub_lp["r2_within"].iloc[-1] + 0.018, f"{sub_lp['r2_within'].iloc[-1]:.3f}",
               color=P_TEAL, fontsize=9.8, fontweight="bold", ha="center")
    ax_l2.text(0.05, sub_lp["r2_within"].iloc[0] + 0.018, f"{sub_lp['r2_within'].iloc[0]:.3f}",
               color=P_TEAL, fontsize=9.5, fontweight="bold", ha="left")

    ax_l.legend([l1, l2, l3], [l1.get_label(), l2.get_label(), l3.get_label()],
                loc="upper right", fontsize=9.2, borderpad=0.35, labelspacing=0.25)

    # --- Panel (b): Match A vs Match B Volume-Confounder Collapse + Echo/Lead Asymmetry Callout ---
    ev = ms[(ms["section"] == "matched_event_study") & (ms["event"] == "E1_attn_3sd") & (ms["outcome"] == "fwd_abn_vol") & (ms["horizon_d"] == 1)]
    samp_order = ["full_pretest", "excl_jf2021", "excl_gme_amc", "post2021"]
    samp_labels = ["Full\nPre-Test", "Excl. Jan–Feb\n2021", "Excl. GME\n& AMC", "Post-2021\n(2022–25)"]
    ma = ev[ev["match_spec"] == "MatchA_PriceVol"].set_index("sample").loc[samp_order]
    mb = ev[ev["match_spec"] == "MatchB_PriceVolContempVol"].set_index("sample").loc[samp_order]

    xr = np.arange(len(samp_order))
    wr = 0.35
    ax_r.axhline(0.0, color="#64748B", linewidth=1.0, zorder=1)
    ax_r.grid(axis="y", color=P_GRID, linewidth=0.8, zorder=0)
    ax_r.set_axisbelow(True)

    ax_r.bar(
        xr - wr / 2 - 0.015, ma["diff_mean"].to_numpy(), width=wr, color=P_CORAL,
        yerr=1.96 * ma["se_cl"].to_numpy(), capsize=3.5, error_kw={"elinewidth": 1.3, "ecolor": "#7C2D12"},
        edgecolor=P_WHITE, linewidth=0.8, label="Match A: Price+Vol (SMD=0.79)", zorder=3,
    )
    ax_r.bar(
        xr + wr / 2 + 0.015, mb["diff_mean"].to_numpy(), width=wr, color=P_TEAL,
        yerr=1.96 * mb["se_cl"].to_numpy(), capsize=3.5, error_kw={"elinewidth": 1.3, "ecolor": "#065F46"},
        edgecolor=P_WHITE, linewidth=0.8, label="Match B: +Contemp. Vol (SMD=0.17)", zorder=3,
    )

    for i in range(len(samp_order)):
        va_m = float(ma["diff_mean"].iloc[i])
        va_p = float(ma["pct_lift"].iloc[i])
        va_t = float(ma["t_cl"].iloc[i])
        va_e = 1.96 * float(ma["se_cl"].iloc[i])
        ax_r.text(xr[i] - wr / 2 - 0.015, va_m + va_e + 0.018, f"+{va_p:.0f}%\n(t={va_t:.1f})",
                  ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=P_CORAL)

        vb_m = float(mb["diff_mean"].iloc[i])
        vb_p = float(mb["pct_lift"].iloc[i])
        vb_t = float(mb["t_cl"].iloc[i])
        vb_e = 1.96 * float(mb["se_cl"].iloc[i])
        y_txt = vb_m + vb_e + 0.018 if vb_m >= 0 else vb_m - vb_e - 0.018
        va_align = "bottom" if vb_m >= 0 else "top"
        sign_p = "+" if vb_p >= 0 else "−"
        t_str = f"{vb_t:.1f}".replace("-", "−")
        ax_r.text(xr[i] + wr / 2 + 0.015, y_txt, f"{sign_p}{abs(vb_p):.1f}%\n(t={t_str})",
                  ha="center", va=va_align, fontsize=8.8, fontweight="bold", color=P_TEAL)

    # Read exact symmetric echo-vs-lead ratio and OOS null count for callout box
    el_full = el[(el["sample"] == "Full_Pretest") & (el["direction"] == "reverse_strict_lag1")]
    r_rv_min, r_rv_max = float(el_full["ratio_vs_rv"].min()), float(el_full["ratio_vs_rv"].max())
    r_vol_min, r_vol_max = float(el_full["ratio_vs_vol"].min()), float(el_full["ratio_vs_vol"].max())
    oos_all = vo[vo["dataset"] == "OVERALL_ALL_1707"].iloc[0]
    oos_main = vo[vo["dataset"] == "OVERALL_MAIN_1680"].iloc[0]
    callout_txt = (
        f"Symmetric Lag-1 Echo / Lead pR²:  {r_rv_min:.0f}×–{r_rv_max:.0f}× (RV)  |  {r_vol_min:.0f}×–{r_vol_max:.0f}× (Vol)\n"
        f"Walk-Forward OOS Grid:  {int(oos_all['n_beats_best_m0_holm05'])} / {int(oos_all['n_contrasts']):,} beat HAR  ({oos_main['pct_degrade_dm']:.1f}% degrade)"
    )
    ax_r.text(
        0.50, 0.98, callout_txt, transform=ax_r.transAxes,
        ha="center", va="top", fontsize=8.8, fontweight="bold", color=P_NAVY,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8FAFC", edgecolor=P_SLATE, linewidth=1.0),
        zorder=6,
    )

    ax_r.set_xticks(xr, samp_labels, fontsize=9.8)
    ax_r.set_ylim(-0.22, 0.92)
    ax_r.set_ylabel("+1d abnormal log-volume lift (95% CI)")
    ax_r.set_title("(b) Surge Volume Confounder & Echo-vs-Lead Gap", loc="left", pad=10)
    ax_r.legend(loc="upper center", bbox_to_anchor=(0.50, 0.83), ncol=2, fontsize=8.3, columnspacing=0.9, handlelength=1.4, borderpad=0.28)

    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def fig4_options_behavior(
    trans_path: Path,
    opt_path: Path,
    out: Path,
) -> None:
    """Fig. 4: 3-panel behavioral mechanism figure (Transmission inversion, 0DTE surge, Sub-daily clock)."""
    paper_style()
    ti = pd.read_csv(trans_path)
    oc = pd.read_csv(opt_path)

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(15.4, 4.65),
        gridspec_kw={"width_ratios": [1.05, 1.05, 0.92], "wspace": 0.48},
    )

    # --- Panel (a): Options-Driven Transmission Inversion (SPY equal-|ret| buckets + 48-stock badge) ---
    bkt = ti[ti["part"] == "part_c_equal_magnitude_buckets"].copy()
    order = [("|1%-2%|", "UP"), ("|1%-2%|", "DOWN"), ("|2%-4%|", "UP"), ("|2%-4%|", "DOWN")]
    rows = [bkt[(bkt["bucket_label"] == b) & (bkt["direction_side"] == s)].iloc[0] for b, s in order]

    x1 = np.array([0.0, 0.85, 2.05, 2.90])
    bg = np.array([r["mean_bull_gain_2d"] for r in rows])
    brg = np.array([r["mean_bear_gain_2d"] for r in rows])
    bl = np.array([r["mean_bull_loss_2d"] for r in rows])
    tot = np.array([r["mean_tot_2d"] for r in rows])
    other = np.maximum(0.0, tot - bg - brg - bl)

    ax1.grid(axis="y", color=P_GRID, linewidth=0.8, zorder=0)
    ax1.set_axisbelow(True)
    bw = 0.62
    ax1.bar(x1, bg, width=bw, color=P_BLUE, edgecolor=P_WHITE, lw=0.6, label="Bullish Gain", zorder=3)
    ax1.bar(x1, brg, width=bw, bottom=bg, color=P_CORAL, edgecolor=P_WHITE, lw=0.6, label="Bearish Gain (puts)", zorder=3)
    ax1.bar(x1, bl, width=bw, bottom=bg + brg, color=P_AMBER, edgecolor=P_WHITE, lw=0.6, label="Bullish Loss", zorder=3)
    ax1.bar(x1, other, width=bw, bottom=bg + brg + bl, color="#CBD5E1", edgecolor=P_WHITE, lw=0.6, label="Other / Undecided", zorder=3)

    for xi, t_val, bg_v, brg_v in zip(x1, tot, bg, brg):
        ax1.text(xi, t_val + 0.55, f"{t_val:.1f}", ha="center", va="bottom", fontsize=10.0, fontweight="bold", color=P_NAVY)
        if brg_v >= 4.0:
            ax1.text(xi, bg_v + brg_v / 2, f"{brg_v:.1f}", ha="center", va="center", fontsize=9.2, fontweight="bold", color=P_WHITE, zorder=4)
        if bg_v >= 3.2:
            ax1.text(xi, bg_v / 2, f"{bg_v:.1f}", ha="center", va="center", fontsize=9.0, fontweight="bold", color=P_WHITE, zorder=4)

    # Single-stock 2.89x contrast badge
    p48_ratio = float(ti[(ti["part"] == "part_a_panel48_paired") & (ti["regime"] == "Full_2020_2025")]["ratio_pos_to_neg"].iloc[0])
    ax1.text(
        0.03, 0.97,
        f"48 Single Stocks: Bull Gain {p48_ratio:.2f}× Bull Loss\nSPY (93.6% Options): Crash Puts Invert Total",
        transform=ax1.transAxes, ha="left", va="top", fontsize=8.6, fontweight="bold", color=P_NAVY,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=0.9),
        zorder=6,
    )

    ax1.set_xticks(x1, ["|1–2%|\nRally", "|1–2%|\nDrop", "|2–4%|\nRally", "|2–4%|\nDrop"], fontsize=9.6)
    ax1.set_ylim(0.0, 35.0)
    ax1.set_ylabel("Mean 2-day SPY posts (equal |ret|)")
    ax1.set_title("(a) Options-Driven Inversion", loc="left", pad=10)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.83), ncol=2, fontsize=8.3, columnspacing=0.8, handlelength=1.2, borderpad=0.25)

    # --- Panel (b): SPY 0DTE Explosion 2020-2025 + CBOE May 2022 Launch + Text 0DTE ---
    y_ocr = oc[(oc["part"] == "part_b_0dte_ocr_yearly") & (oc["population"] == "market_decided_opt_ocr") & (oc["period"] != "ALL_2020_2025")].copy()
    y_ocr["yr"] = y_ocr["period"].astype(int)
    y_ocr = y_ocr.sort_values("yr")

    y_txt = oc[(oc["part"] == "part_b_0dte_text_yearly") & (oc["population"] == "market_all_posts_zero_ocr") & (oc["period"] != "ALL_2020_2025")].copy()
    y_txt["yr"] = y_txt["period"].astype(int)
    y_txt = y_txt.sort_values("yr")

    cboe = oc[(oc["part"] == "part_b_0dte_cboe_break") & (oc["population"] == "market_all_ocr")].set_index("period")
    pre_cboe = float(cboe.loc["Pre_CBOE_lt_2022_05_11", "pct_0dte_ge0"])
    post_cboe = float(cboe.loc["Post_CBOE_ge_2022_05_11", "pct_0dte_ge0"])

    ax2.grid(axis="y", color=P_GRID, linewidth=0.8, zorder=0)
    ax2.set_axisbelow(True)
    ax2.axvline(2022.36, color=P_SLATE, linestyle=":", linewidth=1.6, zorder=1)
    ax2.axvspan(2022.36, 2025.35, color="#F8FAFC", zorder=0)

    l_ocr, = ax2.plot(
        y_ocr["yr"], y_ocr["pct_0dte_ge0"], color=P_BLUE, linewidth=2.5, marker="o", markersize=7.2,
        markeredgecolor=P_WHITE, markeredgewidth=1.1, label="OCR 0DTE share (left)", zorder=4,
    )
    ax2.text(2020.0, y_ocr["pct_0dte_ge0"].iloc[0] + 3.0, f"{y_ocr['pct_0dte_ge0'].iloc[0]:.0f}%",
             color=P_BLUE, fontsize=9.8, fontweight="bold", ha="center")
    ax2.text(2025.0, y_ocr["pct_0dte_ge0"].iloc[-1] + 2.8, f"{y_ocr['pct_0dte_ge0'].iloc[-1]:.0f}%",
             color=P_BLUE, fontsize=9.8, fontweight="bold", ha="center")

    ax2.text(
        2022.44, 24.5, f"CBOE Daily SPY\nMay 2022\n{pre_cboe:.0f}% → {post_cboe:.0f}%",
        fontsize=8.8, fontweight="bold", color=P_SLATE, ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=P_WHITE, edgecolor="#94A3B8", linewidth=0.9),
        zorder=5,
    )

    ax2.set_xlim(2019.7, 2025.35)
    ax2.set_ylim(10.0, 76.0)
    ax2.set_xticks(y_ocr["yr"].to_numpy())
    ax2.set_ylabel("OCR 0DTE share of SPY options (%)", color=P_BLUE)
    ax2.tick_params(axis="y", colors=P_BLUE)
    ax2.set_title("(b) SPY 0DTE Explosion (2020–2025)", loc="left", pad=10)

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    ax2r.spines["right"].set_color(P_CORAL)
    l_txt, = ax2r.plot(
        y_txt["yr"], y_txt["pct_text_0dte"], color=P_CORAL, linewidth=2.1, linestyle="--",
        marker="D", markersize=6.0, markeredgecolor=P_WHITE, markeredgewidth=0.9,
        label='Text "0DTE" mentions (right, 14×)', zorder=3,
    )
    ax2r.text(2019.95, y_txt["pct_text_0dte"].iloc[0] + 1.15, f"{y_txt['pct_text_0dte'].iloc[0]:.1f}%",
              color=P_CORAL, fontsize=9.2, fontweight="bold", ha="center")
    ax2r.text(2024.0, y_txt["pct_text_0dte"].iloc[-2] + 0.95, f"{y_txt['pct_text_0dte'].iloc[-2]:.1f}%",
              color=P_CORAL, fontsize=9.2, fontweight="bold", ha="center")
    ax2r.set_ylim(0.0, 18.5)
    ax2r.set_ylabel('Text "0DTE" share (%)', color=P_CORAL, fontsize=11.0)
    ax2r.tick_params(axis="y", colors=P_CORAL)

    ax2.legend([l_ocr, l_txt], [l_ocr.get_label(), l_txt.get_label()],
               loc="upper left", fontsize=8.8, borderpad=0.3, labelspacing=0.25)

    # --- Panel (c): Sub-Daily Echo Clock ---
    sd = oc[(oc["part"] == "part_c_subdaily_echo") & (oc["population"] == "MARKET") & (oc["slice_or_metric"] == "greed_minus_fear_z")].set_index("period")
    pre = sd.loc["PRE_OPEN_1600prev_0930"]
    intra = sd.loc["INTRADAY_0930_1600"]

    x3 = np.arange(3)
    w3 = 0.35
    pre_vals = [float(pre["r_ret_t_minus_1"]), float(pre["r_ret_total_t"]), float(pre["r_ret_t_plus_1"])]
    intra_vals = [float(intra["r_ret_t_minus_1"]), float(intra["r_ret_total_t"]), float(intra["r_ret_t_plus_1"])]

    ax3.axhline(0.0, color="#64748B", linewidth=1.0, zorder=1)
    ax3.grid(axis="y", color=P_GRID, linewidth=0.8, zorder=0)
    ax3.set_axisbelow(True)

    ax3.bar(x3 - w3 / 2 - 0.015, pre_vals, width=w3, color=P_BLUE, edgecolor=P_WHITE, lw=0.8,
            label=f"Pre-open ({pre['share_pct']:.1f}%)", zorder=3)
    ax3.bar(x3 + w3 / 2 + 0.015, intra_vals, width=w3, color=P_TEAL, edgecolor=P_WHITE, lw=0.8,
            label=f"Intraday ({intra['share_pct']:.1f}%)", zorder=3)

    for i, (vp, vi) in enumerate(zip(pre_vals, intra_vals)):
        yp = vp + 0.018 if vp >= 0 else vp - 0.018
        ax3.text(x3[i] - w3 / 2 - 0.015, yp, f"{vp:+.2f}".replace("-", "−"),
                 ha="center", va="bottom" if vp >= 0 else "top", fontsize=9.3, fontweight="bold", color=P_BLUE)
        yi = vi + 0.018 if vi >= 0 else vi - 0.018
        ax3.text(x3[i] + w3 / 2 + 0.015, yi, f"{vi:+.2f}".replace("-", "−"),
                 ha="center", va="bottom" if vi >= 0 else "top", fontsize=9.3, fontweight="bold", color=P_TEAL)

    ax3.set_xticks(x3, ["Prior Day\nr(t−1)", "Same Day\nr(t)", "Next Day\nr(t+1)"], fontsize=9.8)
    ax3.set_ylim(-0.14, 0.58)
    ax3.set_ylabel("Corr. with SPY return (Greed − Fear)")
    ax3.set_title("(c) Sub-Daily Echo Clock", loc="left", pad=10)
    ax3.legend(loc="upper right", fontsize=9.0, borderpad=0.3)

    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def fig5_archive_forensics(arch_path: Path, out: Path) -> None:
    """Fig. 5: Jul-Aug 2023 Pushshift->Live archive break (left) & Loss self-censorship vs placebos (right)."""
    paper_style()
    af = pd.read_csv(arch_path)

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(13.8, 4.75),
        gridspec_kw={"width_ratios": [1.0, 1.06], "wspace": 0.56},
    )

    # --- Panel (a): Jul-Aug 2023 Archive Break (Yearly Rates + Jun->Aug Jump Callout) ---
    yr = af[af["part"] == "part_a_archive_break_yearly"].copy()
    yr["y"] = yr["subset"].str.replace("Year_", "", regex=False).astype(int)
    yr = yr.sort_values("y")
    mo = af[af["part"] == "part_a_archive_break_monthly"].set_index("subset")
    jun_del = float(mo.loc["Month_2023-06", "author_deleted_pct"])
    era = af[af["part"] == "part_a_archive_break_era"].set_index("subset")
    live_del = float(era.loc["Live_2024_2025", "author_deleted_pct"])
    bf_404 = float(era.loc["Backfill_le_2023_07", "unrem_ireddit_404_pct"])
    lv_404 = float(era.loc["Live_ge_2023_08", "unrem_ireddit_404_pct"])

    ax_l.grid(axis="y", color=P_GRID, linewidth=0.8, zorder=0)
    ax_l.set_axisbelow(True)
    ax_l.axvspan(2023.58, 2025.35, color="#FEF2F2", alpha=0.55, zorder=0)
    ax_l.axvline(2023.58, color=P_RED, linestyle="--", linewidth=1.5, zorder=2)

    ax_l.plot(
        yr["y"], yr["author_deleted_pct"], color=P_CORAL, linewidth=2.5, marker="o", markersize=7.5,
        markeredgecolor=P_WHITE, markeredgewidth=1.1, label="Author-deleted metadata (%)", zorder=4,
    )
    ax_l.plot(
        yr["y"], yr["unrem_ireddit_404_pct"], color=P_BLUE, linewidth=2.5, marker="s", markersize=7.2,
        markeredgecolor=P_WHITE, markeredgewidth=1.1, label="Unremoved i.redd.it 404 rate (%)", zorder=4,
    )

    # Clean value labels on key points
    for xi, d_v, r_v in zip(yr["y"], yr["author_deleted_pct"], yr["unrem_ireddit_404_pct"]):
        if xi in (2020, 2022, 2024, 2025):
            ax_l.text(xi, d_v + 2.5, f"{d_v:.1f}%" if d_v < 5 else f"{d_v:.0f}%",
                      color=P_CORAL, fontsize=9.3, fontweight="bold", ha="center", va="bottom")
        if xi in (2020, 2022, 2024, 2025):
            dy_r = -3.8 if xi in (2020, 2022) else 2.6
            va_r = "top" if dy_r < 0 else "bottom"
            ax_l.text(xi, r_v + dy_r, f"{r_v:.0f}%",
                      color=P_BLUE, fontsize=9.3, fontweight="bold", ha="center", va=va_r)

    ax_l.annotate(
        f"Jul–Aug 2023 Break\nDeleted: {jun_del:.1f}% → {live_del:.1f}%\n404s: {bf_404:.0f}% → {lv_404:.0f}%",
        xy=(2023.58, 44.0), xytext=(2021.85, 44.0),
        fontsize=8.7, fontweight="bold", color=P_RED, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=P_WHITE, edgecolor=P_RED, linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color=P_RED, lw=1.2),
        zorder=6,
    )

    ax_l.set_xlim(2019.65, 2025.45)
    ax_l.set_ylim(-2.0, 53.5)
    ax_l.set_xticks(yr["y"].to_numpy())
    ax_l.set_ylabel("Share of posts (%)")
    ax_l.set_title("(a) Jul–Aug 2023 Pushshift → Live Archive Break", loc="left", pad=10)
    ax_l.legend(loc="lower left", fontsize=9.0, borderpad=0.35)

    # --- Panel (b): Asymmetric Loss Self-Censorship vs Dual Placebos + 6/6 Yearly Consistency ---
    sc = af[af["part"] == "part_b_loss_self_censorship"]
    scy = af[(af["part"] == "part_b_loss_self_censorship_yearly") & (af["spec_or_variant"] == "Date_FE_plus_PureTextTicker_FE")].copy()
    scy["yr"] = scy["subset"].str.replace("Unrem_iReddIt_Year_", "", regex=False).astype(int)
    scy = scy.sort_values("yr")

    r_main = sc[(sc["subset"] == "Unrem_iReddIt_ALL") & (sc["spec_or_variant"] == "Date_FE_plus_PureTextTicker_FE")].iloc[0]
    r_txt = sc[(sc["subset"] == "Unrem_iReddIt_TextTickered") & (sc["spec_or_variant"] == "Date_FE_plus_PureTextTicker_FE")].iloc[0]
    r_img = sc[sc["subset"] == "Placebo_Imgur_Unremoved"].iloc[0]
    r_mod = sc[(sc["subset"] == "Placebo_ModRemoved_vs_Unremoved") & (sc["spec_or_variant"] == "YM_FE_only")].iloc[0]

    forest_items = [
        ("Unrem. i.redd.it (All)", float(r_main["effect"]), float(r_main["se"]), P_CORAL, "o", True),
        ("Unrem. i.redd.it (Tickered)", float(r_txt["effect"]), float(r_txt["se"]), P_CORAL, "o", True),
        ("Placebo: Imgur Host", float(r_img["effect"]), float(r_img["se"]), P_TEAL, "s", True),
        ("Placebo: Mod-Removed", float(r_mod["effect"]), float(r_mod["se"]), P_BLUE, "^", True),
    ]
    for _, yr_row in scy.iterrows():
        forest_items.append((f"Year {int(yr_row['yr'])}", float(yr_row["effect"]), float(yr_row["se"]), "#EA580C", "D", False))

    ax_r.axvline(0.0, color="#64748B", linestyle="--", linewidth=1.2, zorder=1)
    ax_r.grid(axis="x", color=P_GRID, linewidth=0.8, zorder=0)
    ax_r.set_axisbelow(True)

    # Space out top 4 main/placebo rows cleanly from 6 yearly rows below a divider
    y_pos = [0.0, 1.0, 2.0, 3.0, 4.65, 5.45, 6.25, 7.05, 7.85, 8.65]
    ax_r.axhline(3.65, color="#CBD5E1", linewidth=1.0, linestyle="-", zorder=1)
    ax_r.text(-8.7, 4.10, "Yearly unremoved i.redd.it (6/6 positive, Date+Text FE):",
              fontsize=8.5, fontstyle="italic", color=P_MUTED, va="center", ha="left",
              bbox=dict(boxstyle="square,pad=0.05", facecolor=P_WHITE, edgecolor="none"), zorder=2)

    for yi, (lbl, eff, se, col, mk, is_main) in zip(y_pos, forest_items):
        ci = 1.96 * se
        lw = 2.4 if is_main else 1.5
        ms = 7.2 if is_main else 5.2
        if ci > 0:
            ax_r.hlines(yi, eff - ci, eff + ci, color=col, linewidth=lw, zorder=3)
        ax_r.plot(eff, yi, marker=mk, color=col, markersize=ms, markeredgecolor=P_WHITE, markeredgewidth=0.9, zorder=4)
        sign_str = "+" if eff > 0 else ("−" if eff < 0 else "")
        txt = f"{sign_str}{abs(eff):.2f} pp"
        if eff < -1.0:
            ax_r.text(eff + ci + 0.35, yi, txt, va="center", ha="left", fontsize=9.2, fontweight="bold", color=col)
        elif eff == 0.0:
            ax_r.text(0.45, yi, "0.00 pp (exact)", va="center", ha="left", fontsize=9.2, fontweight="bold", color=col)
        else:
            ax_r.text(eff + ci + 0.30, yi, txt, va="center", ha="left",
                      fontsize=9.3 if is_main else 8.6, fontweight="bold" if is_main else "normal", color=col)

    ax_r.set_yticks(y_pos, [it[0] for it in forest_items], fontsize=9.4)
    ax_r.invert_yaxis()
    ax_r.set_xlim(-9.0, 12.2)
    ax_r.set_ylim(9.35, -0.7)
    ax_r.set_xlabel("Loss minus Gain missing-image / removal gap (pp, 95% CI)")
    ax_r.set_title("(b) Loss Self-Censorship (Date+Text FE) vs. Placebos", loc="left", pad=10)

    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def style() -> None:
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 22, "text.color": INK,
        "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "axes.labelsize": 22,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 21, "ytick.labelsize": 21,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "legend.frameon": False, "legend.fontsize": 21,
    })


def recessive_grid(ax, axis: str = "y") -> None:
    ax.grid(axis=axis, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def april2025(posts: Path, prices: Path, out: Path) -> None:
    spy = pd.read_csv(prices / "SPY.csv", parse_dates=["date"]).set_index("date")["close"]
    spy = spy.loc["2025-03-24":"2025-04-17"]
    table = pd.read_parquet(posts, columns=["trade_date", "flair", "direction"])
    gains = table[(table["flair"] == "Gain") & table["trade_date"].isin(spy.index)]
    counts = pd.crosstab(gains["trade_date"], gains["direction"]).reindex(spy.index, fill_value=0)

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(14, 7.6), sharex=True,
                                      gridspec_kw={"height_ratios": [1, 1.6], "hspace": 0.12})
    x = np.arange(len(spy))
    top.plot(x, spy.to_numpy(), color=INK, linewidth=2)
    top.set_ylabel("SPY close ($)")
    recessive_grid(top)
    crash = [i for i, d in enumerate(spy.index) if d in (pd.Timestamp("2025-04-03"), pd.Timestamp("2025-04-04"))]
    for ax in (top, bottom):
        ax.axvspan(crash[0] - 0.5, crash[-1] + 0.5, color="#E8E5DC", zorder=0)
    top.text(crash[0] - 0.4, spy.max() - 2, "Apr 3–4 tariff sell-off", fontsize=21, color=MUTED, va="top")

    width = 0.38
    bottom.bar(x - width / 2 - 0.01, counts["bull"], width, color=BLUE, label="Bullish Gain (calls, shares)")
    bottom.bar(x + width / 2 + 0.01, counts["bear"], width, color=ORANGE, label="Bearish Gain (puts, shorts, inverse ETFs)")
    for i in crash:
        bottom.text(x[i] + width / 2, counts["bear"].iloc[i] + 1.5, str(counts["bear"].iloc[i]), ha="center", fontsize=21)
        bottom.text(x[i] - width / 2, counts["bull"].iloc[i] + 1.5, str(counts["bull"].iloc[i]), ha="center", fontsize=21)
    bottom.set_ylabel("Gain posts")
    recessive_grid(bottom)
    top.legend(*bottom.get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2, borderaxespad=0)
    bottom.set_xticks(x[::2], [d.strftime("%b %-d") if sys.platform != "win32" else d.strftime("%b %#d") for d in spy.index[::2]])
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def echo_profile(profile: Path, out: Path, reach: int = 10) -> None:
    table = pd.read_csv(profile)
    table = table[table["k"].between(-reach, reach)]
    fig, ax = plt.subplots(figsize=(14, 6.6))
    ax.axvspan(-reach - 0.5, -0.5, color="#ECEAE2", zorder=0)
    ax.axhline(0, color=MUTED, linewidth=1)
    for column, color, name in (("greed_z", BLUE, "Greed: bullish Gain share"), ("fear_z", ORANGE, "Fear: bullish Loss + bearish Gain share")):
        part = table[table["column"] == column].sort_values("k")
        ax.plot(part["k"], part["corr_return"], color=color, linewidth=2, marker="o", markersize=7, label=name,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
        peak = part.loc[part["k"] == -1, "corr_return"].iloc[0]
        ax.text(-1.35, peak, f"{peak:+.2f}".replace("-", "−"), ha="right", va="center", fontsize=21)
    ax.text(-reach, 0.37, "SPY return before the posts", fontsize=22, color=MUTED, va="top")
    ax.text(0.6, 0.37, "SPY return after the posts", fontsize=22, color=MUTED, va="top")
    ax.set_xticks(range(-reach, reach + 1, 2))
    ax.set_xlim(-reach - 0.5, reach + 0.5)
    ax.set_ylim(-0.45, 0.4)
    ax.set_xlabel("Trading days from the post day (k)")
    ax.set_ylabel("Correlation with SPY return on day k")
    recessive_grid(ax)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2, borderaxespad=0)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main_contrast(pre: Path, test: Path, out: Path) -> None:
    rows = []
    for period, folder in (("Pre-test, walk-forward (2021–2025)", pre), ("Test year, one fit (Nov 2025–Oct 2026)", test)):
        for kind in ("drawdown", "rebound"):
            table = pd.read_csv(folder / f"MARKET_{kind}_contrasts.csv")
            main = table[(table["group"] == "tone_gain_direction") & (table["versus"] == "tone_gain")]
            for r in main.itertuples():
                rows.append({"period": period, "label": f"{kind.capitalize()} · {MODEL_NAMES[r.model]}",
                             "diff": r.diff, "low": r.low, "high": r.high})
    table = pd.DataFrame(rows)
    labels = list(dict.fromkeys(table["label"]))
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axvline(0, color=MUTED, linewidth=1.2)
    for offset, (period, color) in zip((-0.17, 0.17), ((table["period"].unique()[0], BLUE), (table["period"].unique()[1], ORANGE))):
        part = table[table["period"] == period].set_index("label").loc[labels]
        y = np.arange(len(labels)) + offset
        ax.hlines(y, part["low"], part["high"], color=color, linewidth=2.5)
        ax.plot(part["diff"], y, "o", color=color, markersize=9, markeredgecolor=SURFACE, markeredgewidth=1.5, label=period)
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Change in ROC-AUC from adding direction (95% block-bootstrap interval)")
    ax.axhline(3.5, color=GRID, linewidth=1)
    recessive_grid(ax, "x")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, borderaxespad=0.2)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def auc_by_year(index: Path, prices: Path, test_scores: Path, out: Path) -> None:
    args = SimpleNamespace(index=str(index), scope="MARKET", price_ticker="SPY", pool=False, prices=str(prices),
                           threshold=0.05, horizon=20, start="2019-10-01", end="2025-11-01")
    table, groups = tm.load_design(args)
    frame = table[table["target_drawdown"].notna()]
    y = frame["target_drawdown"].to_numpy()
    scores = tm.out_of_fold_scores(frame[groups["price"]].to_numpy(float), y, tm.make_models(5800)["logit_l2"],
                                   252, 63, 20, dates=frame.index.to_numpy())
    seen = np.isfinite(scores)
    scored = pd.DataFrame({"y": y[seen], "s": scores[seen]}, index=frame.index[seen])
    years = {str(year): roc_auc_score(g["y"], g["s"]) for year, g in scored.groupby(scored.index.year)}
    test = pd.read_csv(test_scores)
    years["Test year"] = test[(test["group"] == "price") & (test["model"] == "logit_l2")]["roc_auc"].iloc[0]

    fig, ax = plt.subplots(figsize=(10, 7))
    names, values = list(years), list(years.values())
    colors = [BLUE] * (len(names) - 1) + [ORANGE]
    ax.bar(names, values, width=0.6, color=colors)
    ax.axhline(0.5, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.text(2.5, 0.51, "chance", fontsize=21, color=MUTED, va="bottom", ha="center")
    for i, v in enumerate(values):
        ax.text(i, v + 0.012, f"{v:.2f}", ha="center", fontsize=22)
    ax.set_ylim(0, 0.9)
    ax.set_ylabel("ROC-AUC, SPY drawdown ≥ 5%")
    recessive_grid(ax)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def ablation(folder: Path, out: Path) -> None:
    """Change in ROC-AUC from adding every Reddit feature to price, per model and target."""
    parts = []
    for kind in ("drawdown", "rebound"):
        table = pd.read_csv(folder / f"MARKET_{kind}_contrasts.csv")
        parts.append(table[(table["set"] == "price_reddit") & (table["versus"] == "price")].assign(kind=kind))
    table = pd.concat(parts)
    models = [m for m in MODEL_NAMES if m in set(table["model"])]
    fig, ax = plt.subplots(figsize=(14, 7.4))
    ax.axvline(0, color=MUTED, linewidth=1.2)
    for offset, (kind, color) in zip((-0.17, 0.17), (("drawdown", BLUE), ("rebound", ORANGE))):
        part = table[table["kind"] == kind].set_index("model").loc[models]
        y = np.arange(len(models)) + offset
        ax.hlines(y, part["low"], part["high"], color=color, linewidth=2.5)
        ax.plot(part["diff"], y, "o", color=color, markersize=9, markeredgecolor=SURFACE, markeredgewidth=1.5,
                label=f"{kind.capitalize()} ≥ 5%")
    ax.set_yticks(np.arange(len(models)), [MODEL_NAMES[m] for m in models])
    ax.invert_yaxis()
    ax.set_xlabel("Change in ROC-AUC, price + all Reddit features vs price only (95% interval)")
    recessive_grid(ax, "x")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, borderaxespad=0.2)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def calibration(models: Path, out: Path, model: str = "logit_l2", min_days: int = 20) -> None:
    """Predicted probability against the observed rate, price only and the full main-test model."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.6), sharey=True)
    groups = (("price", BLUE, "Price only"), ("tone_gain_direction", ORANGE, "Price + FinBERT + Gain share + direction"))
    for ax, kind in zip(axes, ("drawdown", "rebound")):
        table = pd.read_csv(models / f"MARKET_{kind}_calibration.csv")
        ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1.2, linestyle="--")
        for group, color, name in groups:
            part = table[(table["group"] == group) & (table["model"] == model) & (table["n"] >= min_days)].sort_values("bin")
            ax.plot(part["predicted"], part["observed"], "-o", color=color, linewidth=2, markersize=9,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=name)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_title(f"{kind.capitalize()} ≥ 5%", loc="left")
        ax.set_xlabel("Predicted probability")
        recessive_grid(ax, "both")
    axes[0].set_ylabel("Observed rate")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0.0, -0.2), ncol=2, borderaxespad=0.0)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def lasso_path(folder: Path, out: Path) -> None:
    """LASSO coefficients as the penalty is relaxed; price inputs in gray, Reddit inputs in color."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.8), sharey=False)
    colors = {"direction": BLUE, "tone": ORANGE, "attention": ORANGE, "gain": ORANGE}
    for ax, kind in zip(axes, ("drawdown", "rebound")):
        path = pd.read_csv(folder / f"MARKET_{kind}_path.csv")
        cv = pd.read_csv(folder / f"MARKET_{kind}_cv.csv")
        best = cv.loc[cv["loss"].idxmin()]
        within = cv[(cv["loss"] <= best["loss"] + best["se"]) & (cv["C"] <= best["C"])]
        chosen = within["C"].min()
        ax.axhline(0, color=MUTED, linewidth=1)
        for block in ("price", "attention", "tone", "gain", "direction"):  # Reddit drawn last, on top
            for name, part in path[path["block"] == block].groupby("input"):
                ax.plot(part["C"], part["coef"], color=colors.get(block, "#B8B5AC"),
                        linewidth=2.4 if block != "price" else 1.8, zorder=3 if block != "price" else 2)
        ax.axvline(chosen, color=INK, linewidth=1.5, linestyle="--")
        ax.text(chosen * 1.15, 0.97, "one-SE choice", transform=ax.get_xaxis_transform(), fontsize=19, color=INK, va="top")
        ax.set_xscale("log")
        ax.set_title(f"{kind.capitalize()} ≥ 5%", loc="left")
        ax.set_xlabel("C (weaker penalty →)")
        recessive_grid(ax)
    axes[0].set_ylabel("Coefficient (standardized inputs)")
    handles = [plt.Line2D([], [], color="#B8B5AC", linewidth=2, label="Price inputs"),
               plt.Line2D([], [], color=BLUE, linewidth=2.4, label="Direction (greed, fear, coverage)"),
               plt.Line2D([], [], color=ORANGE, linewidth=2.4, label="Other Reddit (tone, posts, Gain share)")]
    axes[0].legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.2), ncol=3, borderaxespad=0.0)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def hmm_regimes(folder: Path, prices: Path, out: Path, reach: int = 20) -> None:
    """Left: SPY with the HMM's stressed days shaded. Right: fear and post volume around stress onsets."""
    prob = pd.read_csv(folder / "stress_prob.csv", parse_dates=["date"], index_col="date")["stress_prob_full_fit"]
    spy = pd.read_csv(prices / "SPY.csv", parse_dates=["date"], index_col="date")["adj_close"].reindex(prob.index)
    study = pd.read_csv(folder / "event_study.csv")
    study = study[study["offset"].between(-reach, reach)]
    fig, (left, right) = plt.subplots(1, 2, figsize=(17, 6.6), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.22})
    stress = (prob > 0.5).to_numpy()
    left.fill_between(prob.index, 0, 1, where=stress, transform=left.get_xaxis_transform(), color="#E8E5DC",
                      step="mid", linewidth=0, zorder=0)
    left.plot(spy.index, spy.to_numpy(), color=INK, linewidth=1.6)
    left.set_yscale("log")
    left.set_yticks([250, 350, 500, 650], ["250", "350", "500", "650"])
    left.minorticks_off()
    left.set_ylabel("SPY (adjusted, log scale)")
    left.text(0.01, 0.98, "shaded: stressed state", transform=left.transAxes, fontsize=19, color=MUTED, va="top")
    recessive_grid(left)
    right.axvspan(-reach - 0.5, -0.5, color="#ECEAE2", zorder=0)
    right.axhline(0, color=MUTED, linewidth=1)
    right.axvline(0, color=INK, linewidth=1.5, linestyle="--")
    tests = pd.read_csv(folder / "event_tests.csv")
    for column, color, name in (("log_posts_z", BLUE, "Post volume"), ("fear_z", ORANGE, "Fear")):
        right.plot(study["offset"], study[column], color=color, linewidth=1.3, label=f"{name} (daily mean)")
        for _, row in tests[tests["column"] == column].iterrows():  # thick bar: the mean over each tested window
            start, stop = (int(v) for v in row["days"].split(".."))
            right.hlines(row["mean"], start - 0.4, stop + 0.4, color=color, linewidth=6, zorder=4)
    right.text(-reach, 0.98, "before onset", transform=right.get_xaxis_transform(), fontsize=19, color=MUTED, va="top")
    right.text(1.5, 0.98, "after onset", transform=right.get_xaxis_transform(), fontsize=19, color=MUTED, va="top")
    right.text(-reach, 0.02, "bars: 10-day means", transform=right.get_xaxis_transform(), fontsize=17,
               color=MUTED, ha="left", va="bottom")
    right.set_xlim(-reach - 0.5, reach + 0.5)
    right.set_xlabel("Trading days from the start of a stress spell")
    right.set_ylabel("Mean z-score (8 onsets)")
    recessive_grid(right)
    right.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, borderaxespad=0.2)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.report_only:
        style()
        prices = Path(args.prices)
        posts = Path(args.posts)
        index = Path(args.index)
        if posts.exists() and (prices / "SPY.csv").exists():
            april2025(posts, prices, out / "april2025.png")
        if (Path(args.lead_lag) / "MARKET_profile.csv").exists():
            echo_profile(Path(args.lead_lag) / "MARKET_profile.csv", out / "echo_profile.png")
        if (Path(args.models) / "MARKET_drawdown_contrasts.csv").exists() and (Path(args.models_test) / "MARKET_drawdown_contrasts.csv").exists():
            main_contrast(Path(args.models), Path(args.models_test), out / "main_contrast.png")
        if index.exists() and (prices / "SPY.csv").exists() and (Path(args.models_test) / "MARKET_drawdown_scores.csv").exists():
            auc_by_year(index, prices, Path(args.models_test) / "MARKET_drawdown_scores.csv", out / "auc_by_year.png")
        if (Path(args.models) / "MARKET_drawdown_calibration.csv").exists():
            calibration(Path(args.models), out / "calibration.png")
        if (Path(args.ablation) / "MARKET_drawdown_contrasts.csv").exists():
            ablation(Path(args.ablation), out / "ablation.png")
        if (Path(args.lasso) / "MARKET_drawdown_path.csv").exists():
            lasso_path(Path(args.lasso), out / "lasso_path.png")
        if (Path(args.hmm) / "stress_prob.csv").exists() and (prices / "SPY.csv").exists():
            hmm_regimes(Path(args.hmm), prices, out / "hmm_regimes.png")

    # Stage 2 publication-grade IEEE report figures (read ONLY from results/ & results/deep_exploration/)
    deep = Path(args.deep)
    fig1_pipeline(out / "fig1_pipeline.png", deep=deep)
    if (Path(args.lead_lag) / "MARKET_profile.csv").exists() and (deep / "denoising_comparison.csv").exists():
        fig2_echo_and_denoising(
            Path(args.lead_lag) / "MARKET_profile.csv",
            Path(args.models_test),
            deep / "denoising_comparison.csv",
            out / "fig2_echo_and_denoising.png",
        )
    if (
        (deep / "vol_control_collapse.csv").exists()
        and (deep / "matched_surge_events.csv").exists()
        and (deep / "echo_vs_lead_symmetric.csv").exists()
        and (deep / "vol_oos_summary.csv").exists()
    ):
        fig3_vol_control_collapse(
            deep / "vol_control_collapse.csv",
            deep / "matched_surge_events.csv",
            deep / "echo_vs_lead_symmetric.csv",
            deep / "vol_oos_summary.csv",
            out / "fig3_vol_control_collapse.png",
        )
    if (deep / "transmission_inversion.csv").exists() and (deep / "options_0dte_and_clock.csv").exists():
        fig4_options_behavior(
            deep / "transmission_inversion.csv",
            deep / "options_0dte_and_clock.csv",
            out / "fig4_options_behavior.png",
        )
    if (deep / "archive_forensics_and_removed.csv").exists():
        fig5_archive_forensics(
            deep / "archive_forensics_and_removed.csv",
            out / "fig5_archive_forensics.png",
        )
    print(f"Wrote {out}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Draw the figures for the presentation and the report.")
    p.add_argument("--posts", default="data/interim/posts_labeled.parquet")
    p.add_argument("--prices", default="data/raw/prices")
    p.add_argument("--index", default="data/processed/index_daily.parquet")
    p.add_argument("--lead-lag", default="results/lead_lag")
    p.add_argument("--models", default="results/models")
    p.add_argument("--models-test", default="results/models_test")
    p.add_argument("--ablation", default="results/ablation")
    p.add_argument("--lasso", default="results/lasso")
    p.add_argument("--hmm", default="results/hmm")
    p.add_argument("--deep", default="results/deep_exploration")
    p.add_argument("--report-only", action="store_true", help="Only draw the Stage 2 report figures (fig1..fig5).")
    p.add_argument("--out", default="results/figures")
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
