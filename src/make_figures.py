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
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import train_models as tm  # noqa: E402

# Validated two-series palette (dataviz reference slots 1 and 2) on the deck's light surface.
SURFACE, INK, MUTED, GRID = "#F7F6F2", "#14213D", "#4A5568", "#D9D7CF"
BLUE, ORANGE = "#257de0", "#f47230"
MODEL_NAMES = {"logit_l2": "Logistic (L2)", "logit_l1": "Logistic (L1)", "svm_rbf": "RBF SVM", "mlp": "MLP",
               "random_forest": "Random forest", "gbdt": "Gradient boosting"}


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
    style()
    prices = Path(args.prices)
    april2025(Path(args.posts), prices, out / "april2025.png")
    echo_profile(Path(args.lead_lag) / "MARKET_profile.csv", out / "echo_profile.png")
    main_contrast(Path(args.models), Path(args.models_test), out / "main_contrast.png")
    auc_by_year(Path(args.index), prices, Path(args.models_test) / "MARKET_drawdown_scores.csv", out / "auc_by_year.png")
    calibration(Path(args.models), out / "calibration.png")
    if (Path(args.ablation) / "MARKET_drawdown_contrasts.csv").exists():
        ablation(Path(args.ablation), out / "ablation.png")
    if (Path(args.lasso) / "MARKET_drawdown_path.csv").exists():
        lasso_path(Path(args.lasso), out / "lasso_path.png")
    if (Path(args.hmm) / "stress_prob.csv").exists():
        hmm_regimes(Path(args.hmm), prices, out / "hmm_regimes.png")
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
    p.add_argument("--out", default="results/figures")
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
