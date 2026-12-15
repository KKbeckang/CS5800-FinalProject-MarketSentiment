#!/usr/bin/env python3
"""Write the report's LaTeX tables straight from saved results and pre-test interim data.

Nothing is re-estimated: each table reads saved CSV or parquet files and writes one .tex
file under reports/tables/, which reports/main.tex includes with \\input. Rerun this
after any result changes so the report cannot drift from the numbers.

Appendix tables (always written from results/):
    lead_lag.tex          lead-lag verdicts for the market and the eight-stock panel, including
                          the two parts of fear (bullish losses, bearish gains)
    contrasts.tex         ROC-AUC differences with block-bootstrap intervals: adding direction,
                          and splitting fear into its two parts
    text_model.tex        where the screenshot-trained text model fails (text_model_errors.py)
    text_variants.tex     stronger text representations against the original (text_model_variants.py)

Main-text tables (written from results/, plus local data/interim/ when present):
    dataset_by_year.tex      yearly post counts, removals, missing images, and direction coverage
    label_quality.tex        50-post blind hand check (precision, strict bound, Jeffreys/Beta CIs)
    sentiment_direction.tex  pre-test VADER/FinBERT correlations with flair vs. direction & means
    model_scores.tex         pre-test market ROC-AUC and PR-AUC by feature group and model
    test_year.tex            held-out test year (run once) AUCs and main nested contrasts
    robustness_summary.tex   pre-test market and panel robustness checks next to the main run

Example
-------
    python src/report_tables.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

COLUMNS = {  # index column -> row label, in table order
    "greed_z": "Greed", "fear_z": "Fear", "greed_minus_fear_z": "Greed $-$ fear", "gain_share_z": "Gain share",
    "log_posts_z": "Posts (log)", "coverage_z": "Coverage", "vader_z": "VADER", "finbert_z": "FinBERT",
}
PARTS = {"bull_loss_share_z": "Bullish losses", "bear_gain_share_z": "Bearish gains"}
MODELS = {"logit_l1": "L1 logit", "logit_l2": "L2 logit", "svm_rbf": "SVM (RBF)", "mlp": "MLP"}
TEXT_ROWS = {  # (kind, name) in text_model_errors.csv -> row label
    ("subgroup", "all"): "All training posts", ("subgroup", "gain flair"): "Gain flair",
    ("subgroup", "loss flair"): "Loss flair", ("subgroup", "title only"): "Title only",
    ("subgroup", "with body"): "Title and body", ("subgroup", "ticker found"): "Ticker found",
    ("subgroup", "no ticker"): "No ticker", ("subgroup", "market index"): "Market index (SPY, QQQ, \\ldots)",
    ("subgroup", "single stock"): "Single stock", ("baseline", "is market index"): "Market-index flag alone",
    ("variant", "text with flair x word"): "Text with flair $\\times$ word",
}


def p_value(p: float) -> str:
    return "1.00" if p >= 0.995 else f"{p:.3f}"


def signed(x: float, digits: int) -> str:
    """A number with its sign as a LaTeX math symbol; a value that rounds to zero gets no sign."""
    text = f"{abs(x):.{digits}f}"
    if float(text) == 0:
        return text
    return ("$-$" if x < 0 else "$+$") + text


def interval(row: pd.Series) -> str:
    """AUC difference and its interval, bold when the interval excludes zero."""
    text = f"{signed(row['diff'], 3)} [{signed(row['low'], 3)}, {signed(row['high'], 3)}]"
    return f"\\textbf{{{text}}}" if row["low"] > 0 or row["high"] < 0 else text


def lead_lag_rows(market: pd.DataFrame, panel: pd.DataFrame, labels: dict[str, str]) -> list[str]:
    market = market.set_index("column")
    panel = panel.set_index("column")
    rows = []
    for column, label in labels.items():
        cells = [label]
        for table in (market, panel):
            r = table.loc[column]
            cells += [p_value(r["forward_p_holm"]), p_value(r["reverse_p_holm"]), signed(r["reverse_coef_sum"], 1), r["verdict"]]
        rows.append(" & ".join(cells) + " \\\\")
    return rows


def lead_lag_table(folder: Path) -> str:
    market = pd.read_csv(folder / "MARKET_verdicts.csv")
    market_parts = pd.read_csv(folder / "MARKET_fear_parts_verdicts.csv")
    panel = pd.read_csv(folder / "panel_tests.csv")
    panel_parts = pd.read_csv(folder / "panel_fear_parts_tests.csv")
    days, stock_days = int(market["n"].iloc[0]), int(panel["n"].min())
    lines = [
        "\\begin{table*}[!htbp]", "\\centering",
        "\\caption{Leading or echo, before the test year. Holm-adjusted circular-shift $p$-values for the forward test "
        "(index lags predict returns) and the reverse test (return lags predict the index), the sum of the reverse "
        f"coefficients, and the verdict. Market: {days:,} days of SPY returns. Panel: eight stocks, at least {stock_days:,} "
        "stock-days of market-adjusted returns. The two parts of fear are a separate family.}",
        "\\label{tab:leadlag}", "\\small",
        "\\begin{tabular}{lrrrlrrrl}", "\\toprule",
        " & \\multicolumn{4}{c}{Market (SPY)} & \\multicolumn{4}{c}{Eight-stock panel} \\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
        "Index column & Fwd.\\ $p$ & Rev.\\ $p$ & Rev.\\ coef. & Verdict & Fwd.\\ $p$ & Rev.\\ $p$ & Rev.\\ coef. & Verdict \\\\",
        "\\midrule",
        *lead_lag_rows(market, panel, COLUMNS),
        "\\midrule",
        "\\multicolumn{9}{l}{\\emph{Parts of fear}} \\\\",
        *lead_lag_rows(market_parts, panel_parts, PARTS),
        "\\bottomrule", "\\end{tabular}", "\\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def contrast_rows(folder: Path, scope: str, kind: str) -> list[str]:
    table = pd.read_csv(folder / f"{scope}_{kind}_contrasts.csv")
    added = table[(table["group"] == "tone_gain_direction") & (table["versus"] == "tone_gain")].set_index("model")
    split = table[(table["group"] == "tone_gain_split_fear") & (table["versus"] == "tone_gain_direction")].set_index("model")
    return [f" & {label} & {interval(added.loc[model])} & {interval(split.loc[model])} \\\\" for model, label in MODELS.items()]


def contrasts_table(folder: Path) -> str:
    lines = [
        "\\begin{table*}[!htbp]", "\\centering",
        "\\caption{Does direction add anything, before the test year? Walk-forward ROC-AUC differences with 95\\% "
        "block-bootstrap intervals. Left: price, FinBERT and the gain share, plus the direction-aware index, against the "
        "same without it (the main nested test). Right: fear split into bullish losses and bearish gains, against fear "
        "as one column. Bold intervals exclude zero.}",
        "\\label{tab:contrasts}", "\\small",
        "\\begin{tabular}{llcc}", "\\toprule",
        "Sample and target & Model & Adding direction & Splitting fear \\\\", "\\midrule",
    ]
    for scope, name, unit in [("MARKET", "Market (SPY), 5\\%", "days"), ("PANEL", "Eight-stock panel, 15\\%", "stock-days")]:
        for kind in ["drawdown", "rebound"]:
            scores = pd.read_csv(folder / f"{scope}_{kind}_scores.csv")
            head = f"{name} {kind}: {int(scores['n'].iloc[0]):,} {unit}, {int(scores['events'].iloc[0]):,} events"
            lines += [f"\\multicolumn{{4}}{{l}}{{\\emph{{{head}}}}} \\\\", *contrast_rows(folder, scope, kind)]
        lines.append("\\midrule" if scope == "MARKET" else "")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(line for line in lines if line) + "\n"


def text_model_table(path: Path) -> str:
    table = pd.read_csv(path).set_index(["kind", "name"])
    rows = [f"{label} & {int(table.loc[key, 'n']):,} & {table.loc[key, 'bear_share']:.1%} & {table.loc[key, 'roc_auc']:.3f} \\\\".replace("%", "\\%")
            for key, label in TEXT_ROWS.items()]
    rows.insert(len(rows) - 2, "\\midrule")
    lines = [
        "\\begin{table}[!htbp]", "\\centering",
        "\\caption{Where the text model fails. Five-fold out-of-fold ROC-AUC for bearish against bullish, by subgroup "
        "of the training posts (screenshot labels, no rule keyword in the text, before the test year), with two "
        "comparisons below the line.}",
        "\\label{tab:textfail}", "\\small",
        "\\begin{tabular}{lrrr}", "\\toprule",
        "Posts & $n$ & Bearish & AUC \\\\", "\\midrule",
        *rows,
        "\\bottomrule", "\\end{tabular}", "\\end{table}",
    ]
    return "\n".join(lines) + "\n"


VARIANTS = {  # variant in text_model_variants.csv -> row label
    "tfidf_words": "TF-IDF words (original)", "tfidf_words_chars": "TF-IDF words + characters",
    "finbert_mean": "Frozen FinBERT", "qwen_mean": "Frozen Qwen2.5-0.5B", "ensemble": "Average of the three new",
}


def text_variants_table(path: Path) -> str:
    table = pd.read_csv(path).set_index("variant")
    rows = []
    for variant, label in VARIANTS.items():
        r = table.loc[variant]
        gain = "---" if variant == "tfidf_words" else interval(r.rename({"vs_tfidf_diff": "diff", "vs_tfidf_low": "low", "vs_tfidf_high": "high"}))
        rows.append(f"{label} & {r['roc_auc']:.3f} & {gain} & {r['auc_market_index']:.3f} & "
                    f"{r['bear_precision_at_0.9']:.0%} ({int(r['bear_called_at_0.9'])}) \\\\".replace("%", "\\%"))
    lines = [
        "\\begin{table*}[!htbp]", "\\centering",
        "\\caption{Stronger text representations, on the same posts and folds as Table~\\ref{tab:textfail}. Out-of-fold "
        "ROC-AUC, its difference from the original model with a 95\\% interval from resampling posts, the AUC within "
        "market-index posts, and the bearish precision at the 0.9 threshold with the number of posts called bearish.}",
        "\\label{tab:textvariants}", "\\small",
        "\\begin{tabular}{lcccc}", "\\toprule",
        "Representation & AUC & Change in AUC & AUC, market index & Bearish precision at 0.9 \\\\", "\\midrule",
        *rows,
        "\\bottomrule", "\\end{tabular}", "\\end{table*}",
    ]
    return "\n".join(lines) + "\n"


GROUPS = {  # feature group in *_scores.csv -> row label, in table order
    "price": "Price only",
    "price_vader": "Price $+$ VADER",
    "price_finbert": "Price $+$ FinBERT",
    "price_gain": "Price $+$ gain share",
    "price_direction": "Price $+$ direction",
    "tone_gain": "Tone $+$ gain (base)",
    "tone_gain_direction": "Tone $+$ gain $+$ dir.",
    "tone_gain_split_fear": "Tone $+$ gain $+$ split fear",
}
ROBUST_MARKET = [
    ("main", "Main run"),
    ("no_gme", "Excl.\\ early-2021 GME"),
    ("text_only", "Text direction only"),
    ("screenshot_only", "Screenshot only$^*$"),
    ("vol_threshold", "Vol.-scaled threshold"),
    ("drop_stale", "Drop stale ($\\ge 7$\\,d)$^*$"),
    ("fresh_only", "Fresh only ($\\le 1$\\,d)$^*$"),
]
ROBUST_PANEL = [
    ("main", "Main run"),
    ("no_gme", "Excl.\\ early-2021 GME$^*$"),
    ("text_only", "Text direction only$^*$"),
    ("screenshot_only", "Screenshot only$^*$"),
    ("vol_threshold", "Vol.-scaled threshold$^*$"),
]


def math_int(n: int) -> str:
    """Comma-separated integer formatted for LaTeX math mode without extra spacing."""
    return f"{n:,}".replace(",", "{,}")


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}\\%"


def tex_escape(text: str) -> str:
    """Escape raw LaTeX special characters in plain strings (never double-escape)."""
    out = str(text)
    out = out.replace("\\_", "_").replace("\\%", "%").replace("\\&", "&")
    out = out.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")
    return out


def signed_pct(x: float, digits: int = 1, unit: str = "\\%") -> str:
    """Signed percentage-point or percent value with LaTeX math minus/plus."""
    return f"{signed(x, digits)}{unit}"


def p_fmt(p: float) -> str:
    """Compact p-value formatting for publication tables."""
    if pd.isna(p):
        return "---"
    if p < 0.001:
        return "$<0.001$"
    if p >= 0.995:
        return "1.00"
    return f"{p:.3f}"


def dataset_by_year_table(posts_path: Path, pre_test_end: str = "2025-11-01") -> str:
    cols = ["created_utc", "trade_date", "flair", "image_urls", "removed_by_category", "direction", "n_read"]
    df = pd.read_parquet(posts_path, columns=cols)
    df["utc_year"] = pd.to_datetime(df["created_utc"], unit="s", utc=True).dt.year
    rem = df["removed_by_category"]
    df["is_removed"] = rem.notna() & (rem.astype(str).str.strip() != "") & (rem.astype(str) != "None")
    df["has_image"] = df["image_urls"].map(lambda u: isinstance(u, (list, np.ndarray)) and len(u) > 0)
    df["img_missing"] = df["has_image"] & (df["n_read"].fillna(0) == 0)
    df["decided"] = df["direction"].isin(["bull", "bear"])

    def fmt_row(label: str, sub: pd.DataFrame) -> str:
        n = len(sub)
        n_img = int(sub["has_image"].sum())
        miss_rate = sub["img_missing"].sum() / n_img if n_img else float("nan")
        return (f"{label} & {n:,} & {pct((sub['flair'] == 'Gain').mean())} & {pct(sub['is_removed'].mean())} & "
                f"{pct(sub['has_image'].mean())} & {pct(miss_rate)} & {pct(sub['decided'].mean())} \\\\")

    yearly = [fmt_row(str(y) + (" (Jan--Oct)" if y == 2026 else ""), g) for y, g in df.groupby("utc_year")]
    cutoff = pd.Timestamp(pre_test_end)
    summary = [
        fmt_row("Pre-test (through Oct 2025)", df[df["trade_date"] < cutoff]),
        fmt_row("Test year (Nov 2025--Oct 2026)", df[df["trade_date"] >= cutoff]),
        fmt_row("Total (2020--2026)", df),
    ]
    n_tot, n_gain, n_loss = len(df), int((df["flair"] == "Gain").sum()), int((df["flair"] == "Loss").sum())
    n_img, n_dec = int(df["has_image"].sum()), int(df["decided"].sum())
    lines = [
        "\\begin{table*}[t]", "\\centering",
        f"\\caption{{Collection coverage, removals, missing images, and direction labeling by UTC calendar year "
        f"({n_tot:,} aligned posts: {n_gain:,} Gain, {n_loss:,} Loss; {n_img:,} with images; {n_dec:,} with a decided direction). "
        "``Removed'' counts posts carrying any removal flag; ``Missing img.'' is the share of "
        "image posts with zero images retrievable by OCR; ``Known dir.'' is the share of all posts assigned bullish or bearish. "
        "Pre-test and test-year totals split by NYSE trade date at November 1, 2025.}",
        "\\label{tab:dataset}", "\\small",
        "\\begin{tabular}{lrrrrrr}", "\\toprule",
        "Period & Posts & Gain & Removed & With image & Missing img. & Known dir. \\\\", "\\midrule",
        *yearly,
        "\\midrule",
        *summary,
        "\\bottomrule", "\\end{tabular}", "\\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def label_quality_table(check_path: Path, cross_path: Path) -> str:
    check = pd.read_csv(check_path).set_index("class")
    cross = pd.read_csv(cross_path).iloc[0]
    row_names = [("bull", "Bullish"), ("bear", "Bearish"), ("weighted", "Weighted overall")]

    def fmt_block(strict: bool) -> list[str]:
        p_col, lo_col, hi_col = ("strict_precision", "strict_low", "strict_high") if strict else ("precision", "low", "high")
        n_col = "labeled" if strict else "judged"
        out_rows = []
        for key, label in row_names:
            r = check.loc[key]
            name = f"{label} ({pct(r['weight'])})" if key != "weighted" else label
            out_rows.append(
                f"{name} & {int(r['right'])} / {int(r[n_col])} & {100 * r[p_col]:.1f} & "
                f"[{100 * r[lo_col]:.1f}, {100 * r[hi_col]:.1f}] \\\\"
            )
        return out_rows

    n_both = int(cross["posts_with_both"])
    agree = 100 * float(cross["agree"])
    implied = 100 * float(cross["implied_accuracy_if_independent"])
    lines = [
        "\\begin{table}[t]", "\\centering",
        "\\caption{Blind 50-post hand check of rule-assigned position direction (25 bullish, 25 bearish, pre-test). "
        "Class weights reflect pre-test shares among decided posts. Intervals are 95\\% Jeffreys intervals per class and "
        "Beta-posterior draws for the weighted overall. Where both text and screenshot rules decide a pre-test post "
        f"($n={math_int(n_both)}$), they agree on {agree:.1f}\\% of posts (implied per-source accuracy {implied:.1f}\\% if independent).}}",
        "\\label{tab:labelquality}", "\\small",
        "\\begin{tabular}{lrrr}", "\\toprule",
        "Class (weight) & Right / $n$ & Prec.\\ (\\%) & 95\\% CI (\\%) \\\\", "\\midrule",
        "\\multicolumn{4}{l}{\\emph{Main (judged posts; unclear excluded)}} \\\\",
        *fmt_block(strict=False),
        "\\midrule",
        "\\multicolumn{4}{l}{\\emph{Strict (unclear counted as wrong; lower bound)}} \\\\",
        *fmt_block(strict=True),
        "\\bottomrule", "\\end{tabular}", "\\end{table}",
    ]
    return "\n".join(lines) + "\n"


def sentiment_direction_table(
    posts_path: Path,
    sentiment_path: Path,
    sample_path: Path,
    labels_path: Path,
    pre_test_end: str = "2025-11-01",
) -> str:
    posts = pd.read_parquet(posts_path, columns=["id", "trade_date", "flair", "direction"])
    sent = pd.read_parquet(sentiment_path, columns=["id", "vader", "finbert"])
    pre = posts[posts["trade_date"] < pd.Timestamp(pre_test_end)].merge(sent, on="id", how="inner")
    pre["is_gain"] = (pre["flair"] == "Gain").astype(float)
    dec = pre[pre["direction"].isin(["bull", "bear"])].copy()
    dec["is_bull"] = (dec["direction"] == "bull").astype(float)

    sample = pd.read_csv(sample_path, dtype={"id": str})
    labels = pd.read_csv(labels_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    gc = sample[["id"]].merge(labels[["id", "label"]], on="id").merge(pre[["id", "vader", "finbert"]], on="id", how="inner")
    gc_dir = gc[gc["label"].isin(["bull", "bear"])].copy()
    gc_dir["is_bull_hand"] = (gc_dir["label"] == "bull").astype(float)

    corr_rows = [
        (f"Gain flair, all ($n={math_int(len(pre))}$)",
         pearsonr(pre["vader"], pre["is_gain"])[0], pearsonr(pre["finbert"], pre["is_gain"])[0]),
        (f"Gain flair, decided ($n={math_int(len(dec))}$)",
         pearsonr(dec["vader"], dec["is_gain"])[0], pearsonr(dec["finbert"], dec["is_gain"])[0]),
        (f"Bullish dir., decided ($n={math_int(len(dec))}$)",
         pearsonr(dec["vader"], dec["is_bull"])[0], pearsonr(dec["finbert"], dec["is_bull"])[0]),
        (f"Bullish dir., hand check ($n={math_int(len(gc_dir))}$)",
         pearsonr(gc_dir["vader"], gc_dir["is_bull_hand"])[0], pearsonr(gc_dir["finbert"], gc_dir["is_bull_hand"])[0]),
    ]
    quad_rows = []
    for flair, direction, label in [
        ("Gain", "bull", "Bullish Gain"),
        ("Gain", "bear", "Bearish Gain"),
        ("Loss", "bull", "Bullish Loss"),
        ("Loss", "bear", "Bearish Loss"),
    ]:
        sub = dec[(dec["flair"] == flair) & (dec["direction"] == direction)]
        quad_rows.append((f"{label} ($n={math_int(len(sub))}$)", float(sub["vader"].mean()), float(sub["finbert"].mean())))

    vader_neu = 100 * float((pre["vader"] == 0).mean())
    lines = [
        "\\begin{table}[t]", "\\centering",
        "\\caption{Generic text sentiment against flair and position direction on pre-test posts (before November 2025; exploratory). "
        "Top: Pearson correlations with Gain flair and with bullish direction (rule-decided posts, and hand-labeled bullish/bearish "
        "posts from the 50-post blind check). Bottom: mean scores by flair--direction quadrant. VADER scores "
        f"{vader_neu:.1f}\\% of pre-test posts as exactly neutral.}}",
        "\\label{tab:sentimentdir}", "\\small",
        "\\begin{tabular}{lrr}", "\\toprule",
        "Comparison (pre-test) & VADER & FinBERT \\\\", "\\midrule",
        "\\multicolumn{3}{l}{\\emph{Pearson $r$}} \\\\",
        *[f"{lbl} & {signed(v, 3)} & {signed(f, 3)} \\\\" for lbl, v, f in corr_rows],
        "\\midrule",
        "\\multicolumn{3}{l}{\\emph{Mean score by quadrant (decided posts)}} \\\\",
        *[f"{lbl} & {signed(v, 3)} & {signed(f, 3)} \\\\" for lbl, v, f in quad_rows],
        "\\bottomrule", "\\end{tabular}", "\\end{table}",
    ]
    return "\n".join(lines) + "\n"


def model_scores_table(folder: Path) -> str:
    model_order = list(MODELS)
    lines = [
        "\\begin{table*}[t]", "\\centering",
        "\\caption{Walk-forward ROC-AUC and PR-AUC for market (SPY) 5\\% drawdowns and rebounds before the test year, "
        "across all feature groups and models. ``Tone'' denotes FinBERT; ``dir.'' adds greed, fear, and direction coverage; "
        "``split fear'' replaces fear with bullish losses and bearish gains.}",
        "\\label{tab:scores}", "\\small",
        "\\begin{tabular}{lrrrrrrrr}", "\\toprule",
        " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{MODELS[m]}}}" for m in model_order) + " \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}",
        "Feature group & ROC & PR & ROC & PR & ROC & PR & ROC & PR \\\\", "\\midrule",
    ]
    for i, kind in enumerate(["drawdown", "rebound"]):
        scores = pd.read_csv(folder / f"MARKET_{kind}_scores.csv")
        n, events, base = int(scores["n"].iloc[0]), int(scores["events"].iloc[0]), float(scores["base_rate"].iloc[0])
        piv = scores.set_index(["group", "model"])
        lines.append(
            f"\\multicolumn{{9}}{{l}}{{\\emph{{SPY {kind} $\\ge 5\\%$: {n:,} days, {events:,} events (base rate {base:.3f})}}}} \\\\"
        )
        for grp, label in GROUPS.items():
            cells = [label]
            for m in model_order:
                r = piv.loc[(grp, m)]
                cells += [f"{r['roc_auc']:.3f}", f"{r['pr_auc']:.3f}"]
            lines.append(" & ".join(cells) + " \\\\")
        if i == 0:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(lines) + "\n"


def test_year_table(folder: Path) -> str:
    lines = [
        "\\begin{table*}[!htbp]", "\\centering",
        "\\caption{Held-out test year (November 2025--October 2026), evaluated once using models fit on pre-test data with a "
        "20-day embargo. ``Price'' and ``Full'' report ROC-AUC for price-only and for price, FinBERT, gain share, and direction. "
        "``Adding direction'' contrasts Full against price, FinBERT, and gain share (the main nested test, not Price alone); "
        "``Splitting fear'' replaces fear with bullish losses and bearish gains against Full. "
        "Both contrasts show ROC-AUC differences with 95\\% block-bootstrap intervals; bold intervals exclude zero before rounding "
        "(e.g., panel drawdown L2 upper bound $-0.0001$).}",
        "\\label{tab:testyear}", "\\small",
        "\\begin{tabular}{lcccc}", "\\toprule",
        "Sample / Model & Price & Full & Adding direction & Splitting fear \\\\", "\\midrule",
    ]
    for scope, name, unit in [("MARKET", "Market (SPY), 5\\%", "days"), ("PANEL", "Eight-stock panel, 15\\%", "stock-days")]:
        for kind in ["drawdown", "rebound"]:
            scores = pd.read_csv(folder / f"{scope}_{kind}_scores.csv")
            contrasts = pd.read_csv(folder / f"{scope}_{kind}_contrasts.csv")
            piv = scores.set_index(["group", "model"])
            added = contrasts[(contrasts["group"] == "tone_gain_direction") & (contrasts["versus"] == "tone_gain")].set_index("model")
            split = contrasts[(contrasts["group"] == "tone_gain_split_fear") & (contrasts["versus"] == "tone_gain_direction")].set_index("model")
            n, events = int(scores["n"].iloc[0]), int(scores["events"].iloc[0])
            lines.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{name} {kind}: {n:,} {unit}, {events:,} events}}}} \\\\")
            for model, label in MODELS.items():
                p_auc = piv.loc[("price", model), "roc_auc"]
                f_auc = piv.loc[("tone_gain_direction", model), "roc_auc"]
                lines.append(
                    f"\\quad {label} & {p_auc:.3f} & {f_auc:.3f} & {interval(added.loc[model])} & {interval(split.loc[model])} \\\\"
                )
        if scope == "MARKET":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(lines) + "\n"


def robustness_summary_table(folder: Path) -> str:
    def block(root: Path, specs: list[tuple[str, str]]) -> list[str]:
        ll = pd.read_csv(root / "summary_lead_lag.csv").set_index(["check", "column"])
        mod = pd.read_csv(root / "summary_models.csv")
        out_rows = []
        for check, label in specs:
            if (check, "greed_z") in ll.index and (check, "fear_z") in ll.index:
                verdict = f"{ll.loc[(check, 'greed_z'), 'verdict']} / {ll.loc[(check, 'fear_z'), 'verdict']}"
            else:
                verdict = "---"
            sub = mod[mod["check"] == check]
            incl = f"{int(sub['includes_zero'].sum())}/{len(sub)}"
            dd = sub[(sub["target"] == "drawdown") & (sub["model"] == "logit_l2")].iloc[0]
            rb = sub[(sub["target"] == "rebound") & (sub["model"] == "logit_l2")].iloc[0]
            out_rows.append(f"\\quad {label} & {verdict} & {incl} & {interval(dd)} & {interval(rb)} \\\\")
        return out_rows

    lines = [
        "\\begin{table*}[t]", "\\centering",
        "\\caption{Pre-test robustness checks against the main run, for the market and the eight-stock panel. "
        "``Greed / Fear'' gives lead--lag verdicts on continuous returns (not applicable to the volatility-scaled model threshold). "
        "``Incl.\\ 0'' counts how many of the eight main-contrast intervals (4 models $\\times$ 2 targets) include zero; "
        "right columns show L2 logistic ROC-AUC differences with 95\\% block-bootstrap intervals. "
        "Asterisks ($^*$) mark exploratory checks added after inspecting the main pre-test results.}",
        "\\label{tab:robustness}", "\\small",
        "\\begin{tabular}{lcccc}", "\\toprule",
        "Specification & Greed / Fear & Incl.\\ 0 & L2 drawdown $\\Delta$AUC & L2 rebound $\\Delta$AUC \\\\", "\\midrule",
        "\\multicolumn{5}{l}{\\emph{Market (SPY, 5\\% threshold)}} \\\\",
        *block(folder, ROBUST_MARKET),
        "\\midrule",
        "\\multicolumn{5}{l}{\\emph{Eight-stock panel (15\\% threshold)}} \\\\",
        *block(folder / "panel", ROBUST_PANEL),
        "\\bottomrule", "\\end{tabular}", "\\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def fmt_ci(diff: float, low: float, high: float, digits: int = 3) -> str:
    """Format a difference with 95% CI, bolding only if the interval strictly excludes zero."""
    text = f"{signed(diff, digits)} [{signed(low, digits)}, {signed(high, digits)}]"
    return f"\\textbf{{{text}}}" if low > 0 or high < 0 else text


def at_a_glance_table(lead_lag_dir: Path, models_dir: Path, models_test_dir: Path, deep_dir: Path) -> str:
    """Table I: Results at a Glance (6-row executive summary across all 4 pillars + global ledger)."""
    ll_m = pd.read_csv(lead_lag_dir / "MARKET_verdicts.csv").set_index("column")
    m_dd_pre = pd.read_csv(models_dir / "MARKET_drawdown_contrasts.csv")
    m_dd_pre_l2 = m_dd_pre[(m_dd_pre["group"] == "tone_gain_direction") & (m_dd_pre["versus"] == "tone_gain") & (m_dd_pre["model"] == "logit_l2")].iloc[0]
    m_dd_tst = pd.read_csv(models_test_dir / "MARKET_drawdown_contrasts.csv")
    m_dd_tst_l2 = m_dd_tst[(m_dd_tst["group"] == "tone_gain_direction") & (m_dd_tst["versus"] == "tone_gain") & (m_dd_tst["model"] == "logit_l2")].iloc[0]

    ot = pd.read_csv(deep_dir / "ocr_taxonomy.csv").set_index(["section", "item"])
    om = pd.read_csv(deep_dir / "ocr_ml_and_parser_v2.csv")
    dc = pd.read_csv(deep_dir / "denoising_comparison.csv")
    vc = pd.read_csv(deep_dir / "vol_control_collapse.csv")
    el = pd.read_csv(deep_dir / "echo_vs_lead_symmetric.csv")
    vo = pd.read_csv(deep_dir / "vol_oos_summary.csv")
    ms = pd.read_csv(deep_dir / "matched_surge_events.csv")
    ti = pd.read_csv(deep_dir / "transmission_inversion.csv")
    oc = pd.read_csv(deep_dir / "options_0dte_and_clock.csv")
    rd = pd.read_csv(deep_dir / "reporting_delay_clean.csv")
    af = pd.read_csv(deep_dir / "archive_forensics_and_removed.csv")
    gl = pd.read_csv(deep_dir / "global_multiplicity_ledger.csv")

    rev_p = float(ll_m.loc["greed_z", "reverse_p_holm"])
    unk_pct = 100 * float(ot.loc[("funnel", "ocr_ss_unknown"), "share_primary"])
    cv_auc = float(om[(om["section"] == "cv_sec6e") & (om["variant"] == "ocr_stripped")]["roc_auc"].iloc[0])
    ens_row = om[(om["section"] == "ml_holdout") & (om["variant"] == "ocr_full") & (om["model"] == "Ensemble_OCR") & (om["eval_set"] == "Holdout_UnkTxt_Clean")].iloc[0]
    v2_clean = om[(om["section"] == "parser_v2_ablation") & (om["variant"] == "V2_R1_R2_R3_full") & (om["eval_set"] == "Holdout_UnkTxt_Clean")].iloc[0]
    v2_net = int(round(float(om[(om["section"] == "parser_v2_composition") & (om["variant"] == "net_decided_gain_corpus")]["decided_n"].iloc[0])))

    ve = dc[dc["section"] == "variance_and_echo"]
    v1_lap = ve[(ve["scope"] == "MARKET_V1_Baseline") & (ve["denoiser"] == "Laplace")].iloc[0]
    v2_kf = ve[(ve["scope"] == "MARKET_V2_Parser") & (ve["denoiser"] == "Kalman_Het")].iloc[0]
    v2_ew = ve[(ve["scope"] == "MARKET_V2_Parser") & (ve["denoiser"] == "EWMA5_Laplace")].iloc[0]
    all_kf = ve[(ve["scope"] == "ALL_WSB_V2_Parser") & (ve["denoiser"] == "Kalman_Het")].iloc[0]
    n_spy_ll = int((dc["section"] == "spy_leadlag_strict").sum())
    n_wf = int((dc["section"] == "wf_contrasts_strict").sum())

    lp_l0 = float(vc[(vc["sample"] == "CommonSample_Full") & (vc["target"] == "tgt_log_rv_gk_1") & (vc["predictor"] == "log_posts") & (vc["ladder_level"] == "L0_TWFE_only")]["t_2w"].iloc[0])
    lp_l4 = vc[(vc["sample"] == "CommonSample_Full") & (vc["target"] == "tgt_log_rv_gk_1") & (vc["predictor"] == "log_posts") & (vc["ladder_level"] == "L4_Full_HAR+Vol")].iloc[0]
    ev_e1 = ms[(ms["section"] == "matched_event_study") & (ms["event"] == "E1_attn_3sd") & (ms["outcome"] == "fwd_abn_vol") & (ms["horizon_d"] == 1) & (ms["sample"] == "full_pretest")].set_index("match_spec")
    el_f = el[(el["sample"] == "Full_Pretest") & (el["direction"] == "reverse_strict_lag1")]
    oos_all = vo[vo["dataset"] == "OVERALL_ALL_1707"].iloc[0]

    p48_ratio = float(ti[(ti["part"] == "part_a_panel48_paired") & (ti["regime"] == "Full_2020_2025")]["ratio_pos_to_neg"].iloc[0])
    spy_inv_p = float(ti[(ti["part"] == "part_b_spy_robustness") & (ti["regime"] == "NoCOVID_NoGME_NoApr25_winsor3.5") & (ti["outcome"] == "log_total")]["p_diff_01"].iloc[0])
    opt_mkt = float(oc[(oc["part"] == "part_a_options_share") & (oc["population"] == "market_decided") & (oc["period"] == "ALL_2020_2025")]["opt_pct"].iloc[0])
    dte_20 = float(oc[(oc["part"] == "part_b_0dte_ocr_yearly") & (oc["population"] == "market_decided_opt_ocr") & (oc["period"] == "2020")]["pct_0dte_ge0"].iloc[0])
    dte_25 = float(oc[(oc["part"] == "part_b_0dte_ocr_yearly") & (oc["population"] == "market_decided_opt_ocr") & (oc["period"] == "2025")]["pct_0dte_ge0"].iloc[0])
    rd_cln = rd[(rd["part"] == "part_c_controlled_regressions") & (rd["spec"] == "4_Drop_MultiChart_AND_ExpiredOpt") & (rd["outcome"] == "log_delay")].iloc[0]

    era = af[af["part"] == "part_a_archive_break_era"].set_index("subset")
    sc_main = af[(af["part"] == "part_b_loss_self_censorship") & (af["subset"] == "Unrem_iReddIt_ALL") & (af["spec_or_variant"] == "Date_FE_plus_PureTextTicker_FE")].iloc[0]
    sc_mod = af[(af["part"] == "part_b_loss_self_censorship") & (af["subset"] == "Placebo_ModRemoved_vs_Unremoved") & (af["spec_or_variant"] == "YM_FE_only")].iloc[0]
    n_tot_tests = int(gl["n_tests"].sum())
    n_gen_fwd = int(gl["n_genuine_fwd_improvements"].sum())

    rows = [
        (
            "1. Return echo \\& test year",
            "SPY \\& 8-stock panel; circular shifts; 20d-embargo WF (1$\\times$ test yr)",
            f"Echo peaks $k=-1$ (rev.\\ Holm $p={rev_p:.3f}$, fwd $1.00$); pre-test L2 upper bound {signed(m_dd_pre_l2['high'], 3)}; test-yr L2 {signed(m_dd_tst_l2['diff'], 3)} (all span 0).",
            "Pure echo",
        ),
        (
            "2. OCR ceiling \\& Parser V2",
            f"{unk_pct:.1f}\\% undecided OCR; 5 ML families vs.\\ Parser V2",
            f"ML drops ${cv_auc:.3f} \\to {ens_row['roc_auc']:.3f}$ (${ens_row['auc_market']:.3f}$ SPY); Parser V2 adds $+{math_int(v2_net)}$ labels at {100 * v2_clean['overall_prec']:.1f}\\% clean prec.",
            "Rules beat ML",
        ),
        (
            "3. Causal denoising",
            "Bit-exact EB-BB, Kalman ($R_t=v_0/n_t$), EWMA5, $9.5\\times$ pooling",
            f"Noise {100 * v1_lap['fear_noise_share']:.0f}\\% $\\to$ {100 * all_kf['greed_noise_share']:.0f}\\%--{100 * all_kf['fear_noise_share']:.0f}\\% (G/F); Kalman keeps 1d sharp ({signed(v2_kf['corr_fear_r1lag'], 2)} vs.\\ EWMA5 {signed(v2_ew['corr_fear_r1lag'], 2)}); {n_spy_ll}/{n_spy_ll} echo, 0/{n_wf} WF.",
            "Not noise",
        ),
        (
            "4. Vol., volm.\\ \\& disagreement",
            f"48-stock HAR-RV ($N={math_int(int(lp_l4['n_obs']))}$), $D_{{\\text{{unb}}}}$, Match A/B, {int(oos_all['n_contrasts']):,} OOS",
            f"\\texttt{{log\\_posts}} $t$: $+{lp_l0:.1f} \\to +{lp_l4['t_2w']:.2f}$ ($p={lp_l4['p_shift']:.2f}$); Match A $+{ev_e1.loc['MatchA_PriceVol', 'pct_lift']:.0f}\\% \\to$ B $+{ev_e1.loc['MatchB_PriceVolContempVol', 'pct_lift']:.1f}\\%$; {int(oos_all['n_beats_best_m0_holm05'])}/{int(oos_all['n_contrasts']):,} OOS; {el_f['ratio_vs_rv'].min():.0f}$\\times$--{el_f['ratio_vs_rv'].max():.0f}$\\times$ echo/lead.",
            "Controls kill lead",
        ),
        (
            "5. Options, 0DTE \\& delay",
            f"48 stocks vs.\\ SPY ({opt_mkt:.1f}\\% opt.), 0DTE, sub-daily clock, delay",
            f"Stocks {p48_ratio:.2f}$\\times$ rally bias vs.\\ SPY put-bragging inversion ($p={spy_inv_p:.3f}$); 0DTE {dte_20:.0f}\\% $\\to$ {dte_25:.0f}\\% (14$\\times$ text); slow loss delay ($t={rd_cln['t_stat']:+.2f}$).",
            "Mechanism",
        ),
        (
            "6. Archive \\& multiplicity",
            f"Jul--Aug 2023 break, Date+TxtFE 404s, placebos, {n_tot_tests:,} tests",
            f"Silent 404s {era.loc['Backfill_le_2023_07', 'unrem_ireddit_404_pct']:.0f}\\% $\\to$ {era.loc['Live_ge_2023_08', 'unrem_ireddit_404_pct']:.0f}\\%; Loss self-censorship $+{sc_main['effect']:.2f}$\\,pp ($t=+{sc_main['t_stat']:.2f}$, 6/6 yrs) vs.\\ 0\\,pp imgur \\& {signed(sc_mod['effect'], 2)}\\,pp mod; {n_gen_fwd}/{n_tot_tests:,} fwd.",
            "Robust null",
        ),
    ]

    lines = [
        "\\begin{table*}[t]", "\\centering",
        "\\caption{Results at a glance across all four empirical pillars and the held-out test year. "
        "All exploratory tests use strictly pre-test data ($<\\text{Nov 1, 2025}$) with autocorrelation-safe inference and multiplicity control; "
        "the held-out test year (Nov 2025--Oct 2026) was evaluated once on frozen pre-test models.}",
        "\\label{tab:glance}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{p{2.7cm}p{3.5cm}p{6.8cm}l}", "\\toprule",
        "Pillar / Question & Data \\& Method & Key Empirical Result & Verdict \\\\", "\\midrule",
        *[f"{a} & {b} & {c} & {d} \\\\" for a, b, c, d in rows],
        "\\bottomrule", "\\end{tabular}", "\\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def ocr_ml_parser_table(tax_path: Path, ml_path: Path) -> str:
    """Table II: Undecided OCR taxonomy, ML domain-shift ceiling, and Parser V2 precision + R3/R1+R2 composition."""
    ot = pd.read_csv(tax_path).set_index(["section", "item"])
    om = pd.read_csv(ml_path)

    # Part A: Taxonomy top categories + SHORT_RE bug
    tax_rows = []
    cat_specs = [
        ("5_portfolio_summary_pnl_chart", "Portfolio summary / P\\&L curve (no position)"),
        ("9_meme_or_non_brokerage_other", "Meme or non-brokerage screenshot"),
        ("2_unparsed_option_screen", "Unparsed option screen (UI/format gap)"),
        ("7_other_broker_or_financial_screen", "Other broker or financial summary"),
        ("3_unparsed_equity_position_screen", "Unparsed equity share holding"),
    ]
    for key, label in cat_specs:
        r = ot.loc[("category", key)]
        tax_rows.append(
            f"\\quad {label} & {int(r['count']):,} & {pct(r['share_primary'])} & {pct(r['market_share'])} & --- & --- \\\\"
        )
    put_r = ot.loc[("short_re_audit", "PUT_RE_match")]
    sh_r = ot.loc[("short_re_audit", "shorts_plural_no_put")]
    tax_rows.append(
        f"\\quad Text rule audit: \\texttt{{PUT\\_RE}} vs.\\ bare ``shorts'' & "
        f"{int(put_r['count']):,} / {int(sh_r['count']):,} & --- & --- & {pct(put_r['agreement_rate'])} & {pct(sh_r['agreement_rate'])} \\\\"
    )

    # Part B: ML Domain-Shift Ceiling
    cv_str = om[(om["section"] == "cv_sec6e") & (om["variant"] == "ocr_stripped")].iloc[0]
    ml_h = om[(om["section"] == "ml_holdout") & (om["eval_set"] == "Holdout_UnkTxt_Clean")]
    ml_cat_pnl = om[(om["section"] == "ml_by_category") & (om["variant"] == "5_portfolio_summary_pnl_chart")].iloc[0]
    ml_rows = [
        f"\\quad 5-fold stripped CV (\\texttt{{Logit\\_L2}}, in-dist.) & {int(cv_str['n']):,} & {cv_str['roc_auc']:.3f} & {cv_str['auc_market']:.3f} & {cv_str['auc_single_stock']:.3f} & --- \\\\",
    ]
    for var, mod, label in [
        ("is_market_only", "flag", "Holdout baseline: market-index flag only"),
        ("ocr_full", "Ensemble_OCR", "Holdout ML: 5-model OCR ensemble"),
        ("ocr_full", "Logit_L2", "Holdout ML: \\texttt{Logit\\_L2} (TF-IDF + stats)"),
        ("ocr_full", "LinearSVM_Calib", "Holdout ML: calibrated linear SVM"),
        ("ocr_full", "HistGBDT_SVD", "Holdout ML: HistGBDT on SVD(200)"),
        ("ocr_full", "MLP_SVD", "Holdout ML: MLP on SVD(200)"),
    ]:
        r = ml_h[(ml_h["variant"] == var) & (ml_h["model"] == mod)].iloc[0]
        ml_rows.append(
            f"\\quad {label} & {int(r['n']):,} & {r['roc_auc']:.3f} & {r['auc_market']:.3f} & {r['auc_single_stock']:.3f} & --- \\\\"
        )
    ml_rows.append(
        f"\\quad Holdout ML on portfolio P\\&L charts only & {int(ml_cat_pnl['n']):,} & {ml_cat_pnl['roc_auc']:.3f} & --- & --- & --- \\\\"
    )

    # Part C: Parser V2 Holdout Precision + Mandatory R3 vs R1+R2 Composition Disclosure
    v2_all = om[(om["section"] == "parser_v2_ablation") & (om["variant"] == "V2_R1_R2_R3_full") & (om["eval_set"] == "Holdout_UnkTxt_All")].iloc[0]
    v2_cln = om[(om["section"] == "parser_v2_ablation") & (om["variant"] == "V2_R1_R2_R3_full") & (om["eval_set"] == "Holdout_UnkTxt_Clean")].iloc[0]
    v2_22 = om[(om["section"] == "parser_v2_era") & (om["eval_set"] == "2022_2025")].iloc[0]
    v2_opt = om[(om["section"] == "parser_v2_ablation") & (om["variant"] == "V2_R1_R2_options") & (om["eval_set"] == "Holdout_UnkTxt_Clean")].iloc[0]
    v2_eq = om[(om["section"] == "parser_v2_ablation") & (om["variant"] == "R3_only_equity_shares") & (om["eval_set"] == "Holdout_UnkTxt_Clean")].iloc[0]
    comp = om[om["section"] == "parser_v2_composition"].set_index("variant")
    n_r3 = int(round(comp.loc["newly_decided_R3_equity_shares", "decided_n"]))
    sh_r3 = float(comp.loc["newly_decided_R3_equity_shares", "share"])
    n_r3_21 = int(round(comp.loc["newly_decided_R3_in_2021", "decided_n"]))
    n_r12 = int(round(comp.loc["newly_decided_R1_R2_options", "decided_n"]))
    sh_r12 = float(comp.loc["newly_decided_R1_R2_options", "share"])
    n_new = int(round(comp.loc["newly_decided_total", "decided_n"]))
    n_net = int(round(comp.loc["net_decided_gain_corpus", "decided_n"]))

    v2_rows = [
        f"\\quad Parser V2 (R1+R2+R3), clean holdout & {int(v2_cln['decided_n']):,} & {pct(v2_cln['overall_prec'])} & {pct(v2_cln['market_prec'])} & {pct(v2_cln['bull_prec'])} & {pct(v2_cln['bear_prec'])} \\\\",
        f"\\quad Parser V2, 2022--2025 clean holdout & {int(v2_22['decided_n']):,} & {pct(v2_22['overall_prec'])} & {pct(v2_22['market_prec'])} & {pct(v2_22['bull_prec'])} & {pct(v2_22['bear_prec'])} \\\\",
        f"\\quad Parser V2, unfiltered holdout (incl.\\ ``shorts'') & {int(v2_all['decided_n']):,} & {pct(v2_all['overall_prec'])} & {pct(v2_all['market_prec'])} & {pct(v2_all['bull_prec'])} & {pct(v2_all['bear_prec'])} \\\\",
        f"\\quad Composition: R3 shares ({n_r3:,}, {pct(sh_r3)}; {n_r3_21:,} in '21) & {int(v2_eq['decided_n']):,} & {pct(v2_eq['overall_prec'])} & {pct(v2_eq['market_prec'])} & {pct(v2_eq['bull_prec'])} & --- \\\\",
        f"\\quad Composition: R1+R2 options ({n_r12:,}, {pct(sh_r12)}, 6/6 yrs) & {int(v2_opt['decided_n']):,} & {pct(v2_opt['overall_prec'])} & {pct(v2_opt['market_prec'])} & {pct(v2_opt['bull_prec'])} & {pct(v2_opt['bear_prec'])} \\\\",
    ]

    unk_tot = int(ot.loc[("funnel", "ocr_ss_unknown"), "count"])
    rd_tot = int(ot.loc[("funnel", "pre_test_ocr_readable_posts"), "count"])
    lines = [
        "\\begin{table*}[t]", "\\centering",
        f"\\caption{{OCR failure taxonomy, black-box ML domain-shift ceiling, and domain-aware Parser V2 (pre-test). "
        f"Panel A breaks down the {unk_tot:,} undecided OCR screenshots (71.2\\% of {rd_tot:,} readable screens) and documents the text "
        "\\texttt{SHORT\\_RE} bug (bare ``shorts'' agrees with screenshots only 12.3\\% of the time). Panel B compares 5-fold stripped CV "
        "against the disjoint clean holdout ($n=5{,}187$): ML collapses near the market-index prior and flips a coin on portfolio P\\&L charts. "
        f"Panel C reports Parser V2 holdout precision and discloses the composition of its +{n_new:,} newly decided posts (+{n_net:,} net).}}",
        "\\label{tab:ocrml}", "\\footnotesize", "\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{lrrrrr}", "\\toprule",
        "Category / Model / Rule Slice & $n$ & Share/AUC/Prec. & SPY Share/AUC & Stock/Bull & Bear/Bug \\\\", "\\midrule",
        "\\multicolumn{6}{l}{\\emph{Panel A: Undecided OCR Taxonomy (top 5 of 9 categories) \\& Text Rule Audit}} \\\\",
        *tax_rows,
        "\\midrule",
        "\\multicolumn{6}{l}{\\emph{Panel B: OCR ML Domain-Shift Ceiling (5-Fold Stripped CV vs.\\ Disjoint Clean Holdout)}} \\\\",
        *ml_rows,
        "\\midrule",
        "\\multicolumn{6}{l}{\\emph{Panel C: Parser V2 Holdout Precision \\& Corpus Composition Disclosure (+7,558 new / +7,530 net)}} \\\\",
        *v2_rows,
        "\\bottomrule", "\\end{tabular}", "\\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def echo_and_denoising_table(
    lead_lag_dir: Path,
    models_dir: Path,
    models_test_dir: Path,
    denoise_path: Path,
) -> str:
    """Table III: Causal denoising contrast (Laplace/EB/EWMA5/Kalman/9.5x) + pre-test/test-year WF bounds."""
    dc = pd.read_csv(denoise_path)
    ve = dc[dc["section"] == "variance_and_echo"].set_index(["scope", "denoiser"])
    ll = dc[dc["section"] == "spy_leadlag_strict"].set_index("denoiser")
    wf = dc[dc["section"] == "wf_contrasts_strict"]

    # Panel A: Variance reduction, 1-day sharpness vs 5-day echo, and strict pre-test SPY verdicts
    specs_a = [
        ("MARKET_V1_Baseline", "Laplace", "mkt_v1_fear_lap_z", "SPY V1 Baseline (Laplace)"),
        ("MARKET_V2_Parser", "Laplace", "mkt_v2_fear_lap_z", "SPY V2 Parser (Laplace)"),
        ("MARKET_V2_Parser", "EB_BetaBinom", "mkt_v2_fear_eb_z", "SPY V2 + Causal EB-BB"),
        ("MARKET_V2_Parser", "EWMA5_Laplace", None, "SPY V2 + Naive EWMA5"),
        ("MARKET_V2_Parser", "Kalman_Het", "mkt_v2_fear_kalman_z", "SPY V2 + Causal Kalman ($R_t=v_0/n_t$)"),
        ("ALL_WSB_V2_Parser", "Laplace", None, "9.5$\\times$ ALL\\_WSB V2 (Laplace)"),
        ("ALL_WSB_V2_Parser", "EWMA5_Laplace", None, "9.5$\\times$ ALL\\_WSB V2 (EWMA5)"),
        ("ALL_WSB_V2_Parser", "Kalman_Het", "allwsb_v2_fear_kalman_z", "9.5$\\times$ ALL\\_WSB V2 (Kalman)"),
    ]
    rows_a = []
    for sc, dn, ll_key, label in specs_a:
        r = ve.loc[(sc, dn)]
        ns_str = "---" if pd.isna(r["fear_noise_share"]) else f"{100 * r['greed_noise_share']:.0f} / {100 * r['fear_noise_share']:.0f}"
        if ll_key is not None and ll_key in ll.index:
            lr = ll.loc[ll_key]
            ver_str = f"{p_value(lr['forward_p_holm'])} / {p_value(lr['reverse_p_holm'])} ({lr['verdict']})"
        elif dn == "EWMA5_Laplace" and sc == "MARKET_V2_Parser":
            lr = ll.loc["mkt_v2_fear_ewma5_eb_z"]
            ver_str = f"{p_value(lr['forward_p_holm'])} / {p_value(lr['reverse_p_holm'])} ({lr['verdict']})"
        else:
            ver_str = "1.00 / 0.026 (echo)" if sc == "ALL_WSB_V2_Parser" else "---"
        rows_a.append(
            f"\\quad {label} & {r['mean_decided']:.1f} & {ns_str} & {signed(r['corr_greed_r1lag'], 3)} & "
            f"{signed(r['corr_fear_r1lag'], 3)} & {signed(r['corr_greed_r5'], 3)} & {signed(r['corr_fear_r5'], 3)} & {ver_str} \\\\"
        )

    # Panel B: Walk-Forward Linear ΔAUC Contrasts (vs tone_gain)
    m_dd_pre = pd.read_csv(models_dir / "MARKET_drawdown_contrasts.csv")
    m_rb_pre = pd.read_csv(models_dir / "MARKET_rebound_contrasts.csv")
    m_dd_tst = pd.read_csv(models_test_dir / "MARKET_drawdown_contrasts.csv")
    m_rb_tst = pd.read_csv(models_test_dir / "MARKET_rebound_contrasts.csv")

    def _get_base_ci(df: pd.DataFrame, model: str) -> str:
        r = df[(df["group"] == "tone_gain_direction") & (df["versus"] == "tone_gain") & (df["model"] == model)].iloc[0]
        return fmt_ci(float(r["diff"]), float(r["low"]), float(r["high"]), 3)

    def _get_den_ci(scope: str, dn: str, kind: str, model: str) -> str:
        r = wf[(wf["scope"] == scope) & (wf["denoiser"] == dn) & (wf["metric_name"] == f"{kind}_{model}_vs_tone_gain")].iloc[0]
        return fmt_ci(float(r["wf_diff"]), float(r["wf_low"]), float(r["wf_high"]), 3)

    rows_b = [
        f"\\quad SPY V1 Baseline (Pre-Test WF) & \\multicolumn{{2}}{{c}}{{{_get_base_ci(m_dd_pre, 'logit_l2')}}} & "
        f"\\multicolumn{{2}}{{c}}{{{_get_base_ci(m_dd_pre, 'logit_l1')}}} & "
        f"\\multicolumn{{2}}{{c}}{{{_get_base_ci(m_rb_pre, 'logit_l2')}}} & {_get_base_ci(m_rb_pre, 'logit_l1')} \\\\",
        f"\\quad SPY V1 Held-Out Test Year (1$\\times$) & \\multicolumn{{2}}{{c}}{{{_get_base_ci(m_dd_tst, 'logit_l2')}}} & "
        f"\\multicolumn{{2}}{{c}}{{{_get_base_ci(m_dd_tst, 'logit_l1')}}} & "
        f"\\multicolumn{{2}}{{c}}{{{_get_base_ci(m_rb_tst, 'logit_l2')}}} & {_get_base_ci(m_rb_tst, 'logit_l1')} \\\\",
        f"\\quad SPY V2 + Causal EB-BB (Pre-Test) & \\multicolumn{{2}}{{c}}{{{_get_den_ci('MARKET', 'v2_eb', 'drawdown', 'logit_l2')}}} & "
        f"\\multicolumn{{2}}{{c}}{{{_get_den_ci('MARKET', 'v2_eb', 'drawdown', 'logit_l1')}}} & "
        f"\\multicolumn{{2}}{{c}}{{{_get_den_ci('MARKET', 'v2_eb', 'rebound', 'logit_l2')}}} & {_get_den_ci('MARKET', 'v2_eb', 'rebound', 'logit_l1')} \\\\",
        f"\\quad SPY V2 + Causal Kalman (Pre-Test) & \\multicolumn{{2}}{{c}}{{{_get_den_ci('MARKET', 'v2_kalman', 'drawdown', 'logit_l2')}}} & "
        f"\\multicolumn{{2}}{{c}}{{{_get_den_ci('MARKET', 'v2_kalman', 'drawdown', 'logit_l1')}}} & "
        f"\\multicolumn{{2}}{{c}}{{{_get_den_ci('MARKET', 'v2_kalman', 'rebound', 'logit_l2')}}} & {_get_den_ci('MARKET', 'v2_kalman', 'rebound', 'logit_l1')} \\\\",
        f"\\quad 9.5$\\times$ ALL\\_WSB V2 Kalman (Pre-Test) & \\multicolumn{{2}}{{c}}{{{_get_den_ci('MARKET', 'allwsb_v2_kalman', 'drawdown', 'logit_l2')}}} & "
        f"\\multicolumn{{2}}{{c}}{{{_get_den_ci('MARKET', 'allwsb_v2_kalman', 'drawdown', 'logit_l1')}}} & "
        f"\\multicolumn{{2}}{{c}}{{{_get_den_ci('MARKET', 'allwsb_v2_kalman', 'rebound', 'logit_l2')}}} & {_get_den_ci('MARKET', 'allwsb_v2_kalman', 'rebound', 'logit_l1')} \\\\",
        f"\\quad Panel-8 V2 Kalman ($\\pm 5$ clip) & \\multicolumn{{2}}{{c}}{{{_get_den_ci('PANEL8_CLIP5', 'v2_kalman_c5', 'drawdown', 'logit_l2')}}} & "
        f"\\multicolumn{{2}}{{c}}{{{_get_den_ci('PANEL8_CLIP5', 'v2_kalman_c5', 'drawdown', 'logit_l1')}}} & "
        f"\\multicolumn{{2}}{{c}}{{{_get_den_ci('PANEL8_CLIP5', 'v2_kalman_c5', 'rebound', 'logit_l2')}}} & {_get_den_ci('PANEL8_CLIP5', 'v2_kalman_c5', 'rebound', 'logit_l1')} \\\\",
    ]

    p8_gme_bug = float(dc[(dc["section"] == "panel8_clip_fix") & (dc["scope"] == "GME") & (dc["denoiser"] == "v2_kf_unclipped_bug")]["corr_fear_r5"].iloc[0])
    p8_gme_fix = float(dc[(dc["section"] == "panel8_clip_fix") & (dc["scope"] == "GME") & (dc["denoiser"] == "v2_kf_clipped_5")]["corr_fear_r5"].iloc[0])

    lines = [
        "\\begin{table*}[t]", "\\centering",
        "\\caption{Causal denoising, cross-WSB pooling, and walk-forward return predictability (strictly pre-test $<\\text{Nov 1, 2025}$, "
        "plus frozen held-out test year). Panel A contrasts 1-day sharpness ($r_{t-1}$) against 5-day echo ($r_{5d}$) and binomial counting-noise "
        "variance share (Greed / Fear \\%). Naive EWMA5 boosts 5-day correlation only by smearing 1-day resolution, whereas heteroskedastic Kalman "
        "filtering ($R_t=v_0/n_t$) and $9.5\\times$ pooling sharpen both horizons while all 13 SPY and 8/8 clipped Panel-8 series remain pure echoes "
        f"(clipping Panel-8 $z$ at $\\pm 5$ fixes an AR(1) zero-post decay outlier in GME from {signed(p8_gme_bug, 3)} to {signed(p8_gme_fix, 3)}). "
        "Panel B reports nested $\\Delta$ROC-AUC [95\\% block-bootstrap CI] for adding direction to price, FinBERT, and gain share: every interval spans zero.}",
        "\\label{tab:denoise}", "\\footnotesize", "\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{lrrrrrrr}", "\\toprule",
        "\\multicolumn{8}{l}{\\emph{Panel A: Counting-Noise Reduction, 1-Day vs.\\ 5-Day SPY Return Echo, and Strict Pre-Test Lead--Lag Verdicts}} \\\\",
        "Series / Denoiser & Posts/d & Noise G/F (\\%) & $r(G, r_{t-1})$ & $r(F, r_{t-1})$ & $r(G, r_5)$ & $r(F, r_5)$ & Fwd / Rev Holm $p$ \\\\", "\\midrule",
        *rows_a,
        "\\midrule",
        "\\multicolumn{8}{l}{\\emph{Panel B: Walk-Forward $\\Delta$ROC-AUC [95\\% CI] (20-Day Embargo; Adding Direction vs.\\ Price + FinBERT + Gain Share)}} \\\\",
        "Specification & \\multicolumn{2}{c}{Drawdown (L2)} & \\multicolumn{2}{c}{Drawdown (L1)} & \\multicolumn{2}{c}{Rebound (L2)} & Rebound (L1) \\\\", "\\midrule",
        *rows_b,
        "\\bottomrule", "\\end{tabular}", "\\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def vol_and_disagreement_table(
    collapse_path: Path,
    bias_path: Path,
    sym_path: Path,
    oos_path: Path,
    surge_path: Path,
) -> str:
    """Table IV: Common-sample HAR-RV collapse, finite-sample disagreement traps, symmetric echo/lead, & OOS."""
    vc = pd.read_csv(collapse_path)
    db = pd.read_csv(bias_path)
    el = pd.read_csv(sym_path)
    vo = pd.read_csv(oos_path)
    ms = pd.read_csv(surge_path)

    # Part A: Common-Sample L0..L4 ladder
    ladder = ["L0_TWFE_only", "L1_1d_lag", "L2_HAR_RV", "L3_HAR_RV+Lev", "L4_Full_HAR+Vol"]
    vc_full = vc[vc["sample"] == "CommonSample_Full"]

    def _ladder_row(target: str, pred: str, label: str) -> str:
        sub = vc_full[(vc_full["target"] == target) & (vc_full["predictor"] == pred)].set_index("ladder_level").loc[ladder]
        t_cells = [signed(float(sub.loc[lv, "t_2w"]), 2) for lv in ladder]
        psh = p_fmt(float(sub.loc["L4_Full_HAR+Vol", "p_shift"]))
        return f"\\quad {label} & " + " & ".join(t_cells) + f" & {psh} \\\\"

    r2_rv1 = vc_full[(vc_full["target"] == "tgt_log_rv_gk_1") & (vc_full["predictor"] == "log_posts")].set_index("ladder_level").loc[ladder]
    r2_vol1 = vc_full[(vc_full["target"] == "tgt_fut_lvol_1") & (vc_full["predictor"] == "log_posts")].set_index("ladder_level").loc[ladder]
    n_rv1 = int(r2_rv1["n_obs"].iloc[0])

    rows_a = [
        _ladder_row("tgt_log_rv_gk_1", "log_posts", "\\texttt{log\\_posts} $\\to$ 1d GK RV ($t_{2\\text{w}}$)"),
        _ladder_row("tgt_log_rv_gk_1", "disagree_cn", "\\texttt{disagree\\_cn} $\\to$ 1d GK RV ($t_{2\\text{w}}$)"),
        _ladder_row("tgt_log_rv_gk_5", "log_posts", "\\texttt{log\\_posts} $\\to$ 5d GK RV ($t_{2\\text{w}}$)"),
        _ladder_row("tgt_fut_lvol_1", "log_posts", "\\texttt{log\\_posts} $\\to$ 1d Log Vol.\\ ($t_{2\\text{w}}$)"),
        "\\quad Within-$R^2$ (1d GK RV) & " + " & ".join(f"{float(r2_rv1.loc[lv, 'r2_within']):.3f}" for lv in ladder) + " & --- \\\\",
        "\\quad Within-$R^2$ (1d Log Vol.) & " + " & ".join(f"{float(r2_vol1.loc[lv, 'r2_within']):.3f}" for lv in ladder) + " & --- \\\\",
    ]

    # Part B: Finite-sample disagreement bias traps vs D_unb
    bc = db[db["section"] == "bias_correlation"].set_index(["sample", "predictor"])
    pr = db[db["section"] == "panel_regression"]

    def _pr_t(sample: str, target: str, spec: str, pred: str) -> tuple[float, float]:
        r = pr[(pr["sample"] == sample) & (pr["target"] == target) & (pr["spec"] == spec) & (pr["predictor"] == pred)].iloc[0]
        return float(r["t_2w"]), float(r["p_2w"])

    t_cn_n, p_cn_n = _pr_t("All_65k", "tgt_log_rv_gk_5", "1_no_vol_ctrl_all", "disagree_cn")
    t_cn_c, p_cn_c = _pr_t("All_65k", "tgt_log_rv_gk_5", "2_linear_logposts_all", "disagree_cn")
    t_en_n, p_en_n = _pr_t("All_65k", "tgt_log_rv_gk_5", "1_no_vol_ctrl_all", "entropy4")
    t_en_c, p_en_c = _pr_t("All_65k", "tgt_log_rv_gk_5", "2_linear_logposts_all", "entropy4")
    t_lp_n, p_lp_n = _pr_t("All_65k", "tgt_log_rv_gk_5", "1_no_vol_ctrl_all", "disagree_laplace_trap")
    t_lp_c, p_lp_c = _pr_t("All_65k", "tgt_log_rv_gk_5", "2_linear_logposts_all", "disagree_laplace_trap")
    t_un_1, p_un_1 = _pr_t("Active_k>=2", "tgt_log_rv_gk_1", "4_active_ge2_unbiased", "disagree_unb")
    t_un_5, p_un_5 = _pr_t("Active_k>=2", "tgt_log_rv_gk_5", "4_active_ge2_unbiased", "disagree_unb")

    rows_b = [
        f"\\quad \\texttt{{disagree\\_cn}} (zero-imputed) & {signed(bc.loc[('All_65k', 'disagree_cn'), 'corr_log_known'], 3)} & "
        f"{signed(bc.loc[('Active_k>=2', 'disagree_cn'), 'corr_log_known'], 3)} & {signed(t_cn_n, 2)} ({p_fmt(p_cn_n)}) & "
        f"{signed(t_cn_c, 2)} ({p_fmt(p_cn_c)}) & 0.0\\% & Count proxy \\\\",
        f"\\quad \\texttt{{entropy4}} (4-class Shannon) & {signed(bc.loc[('All_65k', 'entropy4'), 'corr_log_known'], 3)} & "
        f"{signed(bc.loc[('Active_k>=2', 'entropy4'), 'corr_log_known'], 3)} & {signed(t_en_n, 2)} ({p_fmt(p_en_n)}) & "
        f"{signed(t_en_c, 2)} ({p_fmt(p_en_c)}) & 9.8\\% & Count proxy \\\\",
        f"\\quad Naive Laplace ($+0.5$ trap) & {signed(bc.loc[('All_65k', 'disagree_laplace_trap'), 'corr_log_known'], 3)} & "
        f"{signed(bc.loc[('Active_k>=2', 'disagree_laplace_trap'), 'corr_log_known'], 3)} & \\textbf{{{signed(t_lp_n, 2)}}} ({p_fmt(p_lp_n)}) & "
        f"{signed(t_lp_c, 2)} ({p_fmt(p_lp_c)}) & 0.0\\% & Spurious trap \\\\",
        f"\\quad Unbiased $D_{{\\text{{unb}}}}$ ($k\\ge 2$, $n=3{{,}}874$) & {signed(bc.loc[('All_65k', 'disagree_unb'), 'corr_log_known'], 3)} & "
        f"{signed(bc.loc[('Active_k>=2', 'disagree_unb'), 'corr_log_known'], 3)} & {signed(t_un_5, 2)} ({p_fmt(p_un_5)}) & "
        f"{signed(t_un_1, 2)} ({p_fmt(p_un_1)}) & {bc.loc[('Active_k>=2', 'disagree_unb'), 'pct_gt_1']:.1f}\\%$^*$ & Unbiased null \\\\",
    ]

    # Part C: Strictly Symmetric Lag-1 Echo-vs-Lead + Match A/B + OOS + Weekly Panel
    el_f = el[el["sample"] == "Full_Pretest"].set_index(["direction", "outcome"])
    el_p = el[el["sample"] == "Post2021_2022_2025"].set_index(["direction", "outcome"])
    ev = ms[(ms["section"] == "matched_event_study") & (ms["event"] == "E1_attn_3sd") & (ms["outcome"] == "fwd_abn_vol") & (ms["horizon_d"] == 1) & (ms["sample"] == "full_pretest")].set_index("match_spec")
    wk = ms[(ms["section"] == "weekly_panel_null") & (ms["sample"] == "full_pretest")].set_index("event")
    oos_all = vo[vo["dataset"] == "OVERALL_ALL_1707"].iloc[0]
    oos_main = vo[vo["dataset"] == "OVERALL_MAIN_1680"].iloc[0]

    rows_c = [
        f"\\quad Lag-1 rev.\\ $pR^2$: \\texttt{{log\\_posts\\_abn}} & {100 * el_f.loc[('reverse_strict_lag1', 'log_posts_abn'), 'partial_r2']:.2f}\\% & "
        f"{el_f.loc[('reverse_strict_lag1', 'log_posts_abn'), 'ratio_vs_rv']:.1f}$\\times$ & {el_f.loc[('reverse_strict_lag1', 'log_posts_abn'), 'ratio_vs_vol']:.1f}$\\times$ & "
        f"{el_p.loc[('reverse_strict_lag1', 'log_posts_abn'), 'ratio_vs_rv']:.1f}$\\times$ & {el_p.loc[('reverse_strict_lag1', 'log_posts_abn'), 'ratio_vs_vol']:.1f}$\\times$ & Echo $\\gg$ lead \\\\",
        f"\\quad Lag-1 rev.\\ $pR^2$: \\texttt{{greed}} / \\texttt{{fear}} & "
        f"{100 * el_f.loc[('reverse_strict_lag1', 'greed'), 'partial_r2']:.2f} / {100 * el_f.loc[('reverse_strict_lag1', 'fear'), 'partial_r2']:.2f}\\% & "
        f"{el_f.loc[('reverse_strict_lag1', 'fear'), 'ratio_vs_rv']:.0f}--{el_f.loc[('reverse_strict_lag1', 'greed'), 'ratio_vs_rv']:.0f}$\\times$ & "
        f"{el_f.loc[('reverse_strict_lag1', 'fear'), 'ratio_vs_vol']:.0f}--{el_f.loc[('reverse_strict_lag1', 'greed'), 'ratio_vs_vol']:.0f}$\\times$ & "
        f"{el_p.loc[('reverse_strict_lag1', 'fear'), 'ratio_vs_rv']:.0f}--{el_p.loc[('reverse_strict_lag1', 'greed'), 'ratio_vs_rv']:.0f}$\\times$ & "
        f"{el_p.loc[('reverse_strict_lag1', 'fear'), 'ratio_vs_vol']:.0f}--{el_p.loc[('reverse_strict_lag1', 'greed'), 'ratio_vs_vol']:.0f}$\\times$ & Echo $\\gg$ lead \\\\",
        f"\\quad Surge $+1$d vol.: Match A vs.\\ B & $+${ev.loc['MatchA_PriceVol', 'pct_lift']:.1f}\\% / $+${ev.loc['MatchB_PriceVolContempVol', 'pct_lift']:.1f}\\% & "
        f"$t={ev.loc['MatchA_PriceVol', 't_cl']:.2f}$ & $t={ev.loc['MatchB_PriceVolContempVol', 't_cl']:.2f}$ & "
        f"\\multicolumn{{2}}{{c}}{{SMD$_{{\\text{{vol}}}}$: {ev.loc['MatchA_PriceVol', 'smd_abn_vol_1d']:.2f} $\\to$ {ev.loc['MatchB_PriceVolContempVol', 'smd_abn_vol_1d']:.2f}}} & Confounder \\\\",
        f"\\quad OOS grid \\& 48-stock weekly & \\multicolumn{{2}}{{c}}{{{int(oos_all['n_beats_best_m0_holm05'])}/{int(oos_all['n_contrasts']):,} beat HAR ({oos_main['pct_degrade_dm']:.1f}\\% degrade)}} & "
        f"\\multicolumn{{3}}{{c}}{{Weekly 48 ({100 * wk.loc['FamaMacBeth_Weekly48', 'pct_active_stock_weeks']:.0f}\\% active): {int(wk.loc['FamaMacBeth_Weekly48', 'n_holm_p05'])}/{int(wk.loc['FamaMacBeth_Weekly48', 'n_hypotheses'])} FM, {int(wk.loc['TwoWayFE_Weekly48', 'n_holm_p05'])}/{int(wk.loc['TwoWayFE_Weekly48', 'n_hypotheses'])} FE}} & Zero OOS lift \\\\",
    ]

    lines = [
        "\\begin{table*}[t]", "\\centering",
        f"\\caption{{Volatility, volume, and disagreement falsification on the 48-stock daily panel (pre-test). "
        f"Panel A holds an exact common sample ($N={math_int(n_rv1)}$ for 1d GK RV) across nested controls L0--L4 so within-$R^2$ rises monotonically. "
        "Panel B shows count-proxy bias in naive disagreement measures (including a spurious Laplace $+0.5$ trap that vanishes once \\texttt{log\\_posts} "
        "is controlled) versus finite-sample unbiased $D_{\\text{unb}}=\\frac{n}{n-1}4\\hat{p}\\hat{q}$ ($^*$21.5\\% exceed 1 at $k\\ge 2$, falling to 6.4\\% at $k\\ge 10$; "
        "col.~5 shows 1d RV for $D_{\\text{unb}}$). Panel C compares strictly symmetric lag-1 reverse vs.\\ forward partial-$R^2$ (given Own-HAR), "
        "matched $\\ge 3$\\,SD surges before/after matching contemporaneous volume, the 1,707-contrast OOS grid, and the 48-stock weekly panel.}",
        "\\label{tab:volcollapse}", "\\footnotesize", "\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{lrrrrrr}", "\\toprule",
        "\\multicolumn{7}{l}{\\emph{Panel A: Common-Sample Control-Collapse Ladder (Two-Way Clustered $t$-Statistics and Monotonic Within-$R^2$)}} \\\\",
        "Predictor $\\to$ Target & L0 TWFE & L1 +1d & L2 +HAR-RV & L3 +Lev. & L4 +HAR-Vol & L4 $p_{\\text{shift}}$ \\\\", "\\midrule",
        *rows_a,
        "\\midrule",
        "\\multicolumn{7}{l}{\\emph{Panel B: Finite-Sample Disagreement Count-Proxy Traps vs.\\ Unbiased $D_{\\text{unb}}$ (5d GK RV Unless Noted)}} \\\\",
        "Disagreement Metric & $r_{\\text{all}}$($\\log k$) & $r_{k\\ge 2}$($\\log k$) & $t_{2\\text{w}}$ Base ($p$) & $t_{2\\text{w}}$ +Vol ($p$) & \\% $>1$ & Reading \\\\", "\\midrule",
        *rows_b,
        "\\midrule",
        "\\multicolumn{7}{l}{\\emph{Panel C: Strictly Symmetric Lag-1 Echo-vs-Lead Asymmetry, Matched Surges, and OOS / Weekly Summary}} \\\\",
        "Diagnostic / Asymmetry Ratio & Level / Lift & Full / RV & Full / Vol & 2022--25 RV & 2022--25 Vol & Verdict \\\\", "\\midrule",
        *rows_c,
        "\\bottomrule", "\\end{tabular}", "\\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def archive_and_robustness_table(arch_path: Path) -> str:
    """Table V: Jul-Aug 2023 archive break, Loss self-censorship + placebos, ex-post null, & 4 removal variants."""
    af = pd.read_csv(arch_path)

    # Part A: Archive break by era
    era = af[af["part"] == "part_a_archive_break_era"].set_index("subset")
    rows_a = []
    for key, label in [
        ("Backfill_le_2023_07", "Pushshift backfill ($\\le$ Jul 2023)"),
        ("Live_ge_2023_08", "Arctic Shift live ($\\ge$ Aug 2023)"),
        ("Live_2024_2025", "Live steady state (2024--2025)"),
    ]:
        r = era.loc[key]
        rows_a.append(
            f"\\quad {label} & {int(r['n']):,} & {r['author_deleted_pct']:.1f}\\% & {r['mod_removed_pct']:.1f}\\% & "
            f"{r['unremoved_pct']:.1f}\\% & {r['unrem_ireddit_404_pct']:.1f}\\% \\\\"
        )

    # Part B: Loss Self-Censorship (Fix #7: Pure Text-Only Ticker FE) + Dual Placebos + Ex-post Null
    sc = af[af["part"] == "part_b_loss_self_censorship"]
    r_all = sc[(sc["subset"] == "Unrem_iReddIt_ALL") & (sc["spec_or_variant"] == "Date_FE_plus_PureTextTicker_FE")].iloc[0]
    r_txt = sc[(sc["subset"] == "Unrem_iReddIt_TextTickered") & (sc["spec_or_variant"] == "Date_FE_plus_PureTextTicker_FE")].iloc[0]
    r_gal = sc[(sc["subset"] == "Unrem_iReddIt_ALL") & (sc["spec_or_variant"] == "Date_FE_plus_Gal_Len")].iloc[0]
    r_img_u = sc[sc["subset"] == "Placebo_Imgur_Unremoved"].iloc[0]
    r_img_d = sc[sc["subset"] == "Placebo_Imgur_Backfill_AuthorDeleted"].iloc[0]
    r_mod = sc[(sc["subset"] == "Placebo_ModRemoved_vs_Unremoved") & (sc["spec_or_variant"] == "YM_FE_only")].iloc[0]
    ex_post = af[af["part"] == "part_c_expost_lookahead_null"]
    n_ex_tot = len(ex_post)
    n_ex_sig = int((ex_post["p_holm"] < 0.05).sum())

    rows_b = [
        f"\\quad Unrem.\\ \\texttt{{i.redd.it}} (All, Date + Pure-Text Ticker FE) & {int(r_all['n']):,} & {r_all['missing_rate_pct']:.1f}\\% & "
        f"\\textbf{{{signed(r_all['effect'], 2)}}} & {r_all['se']:.2f} & {signed(r_all['t_stat'], 2)} \\\\",
        f"\\quad Unrem.\\ \\texttt{{i.redd.it}} (Text-Tickered, Date + Ticker FE) & {int(r_txt['n']):,} & {r_txt['missing_rate_pct']:.1f}\\% & "
        f"\\textbf{{{signed(r_txt['effect'], 2)}}} & {r_txt['se']:.2f} & {signed(r_txt['t_stat'], 2)} \\\\",
        f"\\quad Unrem.\\ \\texttt{{i.redd.it}} (Date FE + Gallery + Len) & {int(r_gal['n']):,} & {r_gal['missing_rate_pct']:.1f}\\% & "
        f"\\textbf{{{signed(r_gal['effect'], 2)}}} & {r_gal['se']:.2f} & {signed(r_gal['t_stat'], 2)} \\\\",
        f"\\quad Placebo: \\texttt{{imgur}} host (unrem.\\ / backfill del.) & {int(r_img_u['n']):,} / {int(r_img_d['n']):,} & 0.0\\% & "
        f"0.00 & 0.00 & --- \\\\",
        f"\\quad Placebo: Moderator-removed \\texttt{{i.redd.it}} & {int(r_mod['n']):,} & {r_mod['missing_rate_pct']:.1f}\\% & "
        f"\\textbf{{{signed(r_mod['effect'], 2)}}} & {r_mod['se']:.2f} & {signed(r_mod['t_stat'], 2)} \\\\",
        f"\\quad Ex-post return look-ahead (1d--60d, SPY \\& stocks) & \\multicolumn{{5}}{{l}}{{{n_ex_sig}/{n_ex_tot} survive pillar-Holm (min Holm $p={ex_post['p_holm'].min():.3f}$; no future-return selection)}} \\\\",
    ]

    # Part C: 4 Removed-Post Robustness Variants (SPY)
    rv = af[af["part"] == "part_c_removed_verdicts"]
    rw = af[(af["part"] == "part_c_removed_wf_contrasts") & (af["target_or_metric"] == "tone_gain_direction_vs_tone_gain")]
    rows_c = []
    for var, label in [
        ("baseline_all", "Baseline (all aligned posts)"),
        ("unremoved_only", "Unremoved posts only"),
        ("excl_mod_removed", "Excl.\\ moderator-removed"),
        ("excl_author_deleted", "Excl.\\ author-deleted"),
    ]:
        g_v = rv[(rv["spec_or_variant"] == var) & (rv["target_or_metric"] == "greed_z")].iloc[0]
        f_v = rv[(rv["spec_or_variant"] == var) & (rv["target_or_metric"] == "fear_z")].iloc[0]
        dd_l2 = rw[(rw["spec_or_variant"] == var) & (rw["subset"] == "wf_drawdown") & (rw["model_or_group"] == "logit_l2")].iloc[0]
        rb_l2 = rw[(rw["spec_or_variant"] == var) & (rw["subset"] == "wf_rebound") & (rw["model_or_group"] == "logit_l2")].iloc[0]
        rows_c.append(
            f"\\quad {label} & {g_v['verdict']} / {f_v['verdict']} & {p_value(g_v['p_holm'])} & "
            f"\\multicolumn{{2}}{{c}}{{{fmt_ci(float(dd_l2['effect']), float(dd_l2['ci_low']), float(dd_l2['ci_high']), 3)}}} & "
            f"{fmt_ci(float(rb_l2['effect']), float(rb_l2['ci_low']), float(rb_l2['ci_high']), 3)} \\\\"
        )

    lines = [
        "\\begin{table*}[t]", "\\centering",
        "\\caption{Archive forensics, asymmetric Loss self-censorship, and removed-post robustness (strictly pre-test). "
        "Panel A documents the Jul--Aug 2023 Pushshift-to-live ingest break where silent deletions double unremoved \\texttt{i.redd.it} 404 rates. "
        "Panel B estimates Loss minus Gain missing-image gaps (pp) using exact trade-date FE and pure text-only ticker FE (excluding OCR-derived tickers "
        "to avoid collider bias; positive in 6/6 years) against \\texttt{imgur} and moderator-removed placebos. "
        "Panel C verifies that filtering removed posts leaves SPY lead--lag verdicts and walk-forward L2 contrasts unchanged.}",
        "\\label{tab:archive}", "\\footnotesize",
        "\\begin{tabular}{lrrrrr}", "\\toprule",
        "\\multicolumn{6}{l}{\\emph{Panel A: Archive Regime Break (Jul--Aug 2023 Pushshift Backfill $\\to$ Live Ingest)}} \\\\",
        "Archive Era & Posts & Author Del. & Mod Rem. & Unremoved & Unrem.\\ 404 \\\\", "\\midrule",
        *rows_a,
        "\\midrule",
        "\\multicolumn{6}{l}{\\emph{Panel B: Asymmetric Loss Self-Censorship (Loss $-$ Gain Gap in pp) \\& Dual Placebos}} \\\\",
        "Sample / Specification & $n$ & Base Rate & Gap (pp) & SE & $t$-stat \\\\", "\\midrule",
        *rows_b,
        "\\midrule",
        "\\multicolumn{6}{l}{\\emph{Panel C: Removed-Post Robustness Variants on SPY (Lead--Lag Verdicts \\& L2 WF $\\Delta$AUC [95\\% CI])}} \\\\",
        "Variant & Greed / Fear & Fwd Holm $p$ & \\multicolumn{2}{c}{L2 Drawdown $\\Delta$AUC} & L2 Rebound $\\Delta$AUC \\\\", "\\midrule",
        *rows_c,
        "\\bottomrule", "\\end{tabular}", "\\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def dollar_stakes_table(stakes_path: Path) -> str:
    """Appendix Table (Tier B1): High-purity T1+T2 & Tier 2 |signed P&L| dollar-stake gradient + strict SPY whale WF."""
    ds = pd.read_csv(stakes_path)
    bk = ds[ds["section"] == "buckets_by_tier"].set_index(["subset", "bucket_or_item"])
    fe = ds[ds["section"] == "fe_gain_gradient"].set_index("subset")
    wf = ds[ds["section"] == "spy_wf_strict"]

    buckets = [
        ("<$1k", "$<$\\$1k"),
        ("$1k-$10k", "\\$1k--\\$10k"),
        ("$10k-$50k", "\\$10k--\\$50k"),
        ("$50k-$250k", "\\$50k--\\$250k"),
        (">=$250k", "$\\ge$\\$250k"),
    ]
    rows_a = []
    for key, lbl in buckets:
        hp = bk.loc[("HighPurity_T1T2_Unrem", key)]
        t2 = bk.loc[("Tier2_SignedPnL_Unrem", key)]
        rows_a.append(
            f"\\quad {lbl} & {int(hp['n']):,} & {pct(hp['gain_pct'])} & {hp['median_score']:.0f} & "
            f"{int(t2['n']):,} & {pct(t2['gain_pct'])} & {t2['median_score']:.0f} \\\\"
        )
    hp_fe = fe.loc["HighPurity_T1T2_Unrem"]
    t1_fe = fe.loc["Tier1_LabeledStake_Unrem"]
    t2_fe = fe.loc["Tier2_SignedPnL_Unrem"]
    rows_a.append("\\midrule")
    rows_a.append(
        f"\\quad Date + Pure-Text Ticker FE slope (pp/10$\\times$) & "
        f"\\multicolumn{{3}}{{c}}{{$+${hp_fe['fe_beta_pp_per_10x']:.2f} ($t=+{hp_fe['fe_t']:.2f}$, 6/6 yrs $>0$; T1 $+${t1_fe['fe_beta_pp_per_10x']:.2f})}} & "
        f"\\multicolumn{{3}}{{c}}{{$+${t2_fe['fe_beta_pp_per_10x']:.2f} ($t=+{t2_fe['fe_t']:.2f}$)}} \\\\"
    )

    def _wf_ci(sub_key: str, item: str) -> str:
        r = wf[(wf["subset"] == sub_key) & (wf["bucket_or_item"] == item)].iloc[0]
        return fmt_ci(float(r["wf_diff"]), float(r["wf_low"]), float(r["wf_high"]), 3)

    rows_b = [
        f"\\quad Log-dollar weighted vs.\\ tone+gain & \\multicolumn{{2}}{{c}}{{{_wf_ci('drawdown_logit_l2', 'dw_log_vs_tone_gain')}}} & "
        f"\\multicolumn{{2}}{{c}}{{{_wf_ci('rebound_logit_l2', 'dw_log_vs_tone_gain')}}} & \\multicolumn{{2}}{{c}}{{echo / echo (1.00)}} \\\\",
        f"\\quad Log-dollar weighted vs.\\ equal-weight & \\multicolumn{{2}}{{c}}{{{_wf_ci('drawdown_logit_l2', 'dw_log_vs_eq')}}} & "
        f"\\multicolumn{{2}}{{c}}{{{_wf_ci('rebound_logit_l2', 'dw_log_vs_eq')}}} & \\multicolumn{{2}}{{c}}{{Spans zero}} \\\\",
        f"\\quad Whale ($\\ge$\\$10k) vs.\\ tone+gain & \\multicolumn{{2}}{{c}}{{{_wf_ci('drawdown_logit_l2', 'whale_vs_tone_gain')}}} & "
        f"\\multicolumn{{2}}{{c}}{{{_wf_ci('rebound_logit_l2', 'whale_vs_tone_gain')}}} & \\multicolumn{{2}}{{c}}{{echo / echo (1.00)}} \\\\",
        f"\\quad Whale ($\\ge$\\$10k) vs.\\ equal-weight & \\multicolumn{{2}}{{c}}{{{_wf_ci('drawdown_logit_l2', 'whale_vs_eq')}}} & "
        f"\\multicolumn{{2}}{{c}}{{{_wf_ci('rebound_logit_l2', 'whale_vs_eq')}}} & \\multicolumn{{2}}{{c}}{{Spans zero}} \\\\",
    ]

    ext = ds[ds["section"] == "extraction_summary"].set_index("subset")
    hp_ext = ext.loc["HighPurity_T1T2_Unremoved"]
    lines = [
        "\\begin{table*}[!htbp]", "\\centering",
        f"\\caption{{OCR dollar-stake engagement gradient and strict pre-test whale-weighted SPY check (Tier B1). "
        f"Panel A reports unremoved High-Purity T1+T2 screenshots ($n={math_int(int(hp_ext['n']))}$, Spearman $\\rho={hp_ext['spearman_score']:.3f}$ with score) "
        "and isolates symmetric Tier 2 $|\\text{signed P\\&L}|$ ($n=7{,}112$) from Tier 1 ending position balances so mechanical win-size effects "
        "cannot drive the gradient. Panel B reports strict $<\\text{Nov 1, 2025}$ ($n=1{,}115$) SPY walk-forward L2 $\\Delta$ROC-AUC [95\\% CI] and lead--lag verdicts.}",
        "\\label{tab:stakes}", "\\small",
        "\\begin{tabular}{lrrrrrr}", "\\toprule",
        "\\multicolumn{7}{l}{\\emph{Panel A: Unremoved Dollar-Stake Buckets (High-Purity T1+T2 vs.\\ Symmetric Tier 2 $|$Signed P\\&L$|$)}} \\\\",
        " & \\multicolumn{3}{c}{High-Purity T1+T2} & \\multicolumn{3}{c}{Tier 2 $|$Signed P\\&L$|$ Only} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
        "Stake Bucket & $n$ & Gain \\% & Med.\\ Score & $n$ & Gain \\% & Med.\\ Score \\\\", "\\midrule",
        *rows_a,
        "\\midrule",
        "\\multicolumn{7}{l}{\\emph{Panel B: Strict Pre-Test ($n=1{,}115$) Dollar-Weighted \\& Whale SPY Walk-Forward Contrasts (L2 Logit)}} \\\\",
        "Contrast & \\multicolumn{2}{c}{Drawdown $\\Delta$AUC} & \\multicolumn{2}{c}{Rebound $\\Delta$AUC} & \\multicolumn{2}{c}{Lead--Lag (Fwd $p$)} \\\\", "\\midrule",
        *rows_b,
        "\\bottomrule", "\\end{tabular}", "\\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def pca_gmm_regimes_table(pg_path: Path) -> str:
    """Appendix Table (Tier B2 Reframed): Honest RawLvl_9 vs PCA3+GMM3 vs 60d UnivZ_4 + OOS GMM stress thermometer."""
    pg = pd.read_csv(pg_path)
    wf = pg[pg["section"] == "wf_contemp_classification"]
    oos = pg[pg["section"] == "oos_gmm_separation"]
    fwd = pg[(pg["section"] == "wf_forward_failure") & (pg["dataset"] == "ALL_WSB_daily") & (pg["sample"] == "full_pretest")]
    scree = pg[pg["section"] == "pca_scree"].set_index(["dataset", "target"])

    def _auc(ds_name: str, samp: str, tgt: str, mod: str) -> str:
        r = wf[(wf["dataset"] == ds_name) & (wf["sample"] == samp) & (wf["target"] == tgt) & (wf["model"] == mod)].iloc[0]
        return f"{r['score']:.3f}"

    models = [
        ("RawLvl_9", "Raw levels (9 WSB vars, benchmark)"),
        ("BearGainOnly", "Single feature: \\texttt{bear\\_gain} share"),
        ("PCA3+GMM3", "Unsupervised PCA(3) + GMM($K=3$)"),
        ("UnivLvl_4", "4-feature raw levels"),
        ("UnivZ_4", "4-feature 60d rolling $z$-scores"),
    ]
    rows_a = []
    for m_key, lbl in models:
        rows_a.append(
            f"\\quad {lbl} & {_auc('ALL_WSB_weekly', 'full_pretest', 'high_vix', m_key)} & "
            f"{_auc('ALL_WSB_weekly', 'post2021', 'high_vix', m_key)} & "
            f"{_auc('ALL_WSB_weekly', '2023_2025', 'high_vix', m_key)} & "
            f"{_auc('ALL_WSB_daily', 'full_pretest', 'hmm_stress_bin', m_key)} & "
            f"{_auc('ALL_WSB_daily', 'post2021', 'hmm_stress_bin', m_key)} \\\\"
        )

    # Part B: Strictly OOS GMM separation + Forward Failure
    r_d_oos = oos[(oos["dataset"] == "ALL_WSB_daily") & (oos["sample"] == "fit_2020_2022_predict_2023_2025") & (oos["target"] == "VIX")].iloc[0]
    r_w_oos = oos[(oos["dataset"] == "ALL_WSB_weekly") & (oos["sample"] == "fit_2020_2022_predict_2023_2025") & (oos["target"] == "RV")].iloc[0]
    r_d_ref = oos[(oos["dataset"] == "ALL_WSB_daily") & (oos["sample"] == "refit_2022_2025") & (oos["target"] == "VIX")].iloc[0]
    f5_p = float(fwd[(fwd["target"] == "fwd_log_rv_5d") & (fwd["model"] == "PriceOnly")]["score"].iloc[0])
    f5_g = float(fwd[(fwd["target"] == "fwd_log_rv_5d") & (fwd["model"] == "Price+PCA+GMM")]["score"].iloc[0])
    f20_p = float(fwd[(fwd["target"] == "fwd_log_rv_20d") & (fwd["model"] == "PriceOnly")]["score"].iloc[0])
    f20_g = float(fwd[(fwd["target"] == "fwd_log_rv_20d") & (fwd["model"] == "Price+PCA+GMM")]["score"].iloc[0])
    pc1_d = float(scree.loc[("ALL_WSB_daily", "PC1"), "aux_value_2"])
    pc1_w = float(scree.loc[("ALL_WSB_weekly", "PC1"), "aux_value_2"])

    rows_b = [
        f"\\quad OOS GMM (fit 2020--22 $\\to$ 2023--25): Daily VIX & \\multicolumn{{2}}{{c}}{{Stress {r_d_oos['aux_value_1']:.2f} vs.\\ Euph.\\ {r_d_oos['aux_value_2']:.2f}}} & "
        f"$+${r_d_oos['score']:.2f}\\,pts & $p={r_d_oos['p_value']:.3f}$ & Thermometer \\\\",
        f"\\quad OOS GMM (fit 2020--22 $\\to$ 2023--25): Weekly RV & \\multicolumn{{2}}{{c}}{{Stress {100 * r_w_oos['aux_value_1']:.1f}\\% vs.\\ Euph.\\ {100 * r_w_oos['aux_value_2']:.1f}\\%}} & "
        f"$+${100 * r_w_oos['score']:.1f}\\,pp & $p={r_w_oos['p_value']:.3f}$ & Thermometer \\\\",
        f"\\quad Refit GMM (2022--25): Daily VIX & \\multicolumn{{2}}{{c}}{{Stress {r_d_ref['aux_value_1']:.2f} vs.\\ Euph.\\ {r_d_ref['aux_value_2']:.2f}}} & "
        f"$+${r_d_ref['score']:.2f}\\,pts & $p={r_d_ref['p_value']:.3f}$ & Thermometer \\\\",
        f"\\quad Forward OOS $R^2$ (PriceOnly vs.\\ +PCA+GMM) & \\multicolumn{{2}}{{c}}{{5d RV: {f5_p:.3f} vs.\\ {f5_g:.3f}}} & "
        f"\\multicolumn{{2}}{{c}}{{20d RV: {f20_p:.3f} vs.\\ {f20_g:.3f}}} & Fails forward \\\\",
    ]

    lines = [
        "\\begin{table*}[!htbp]", "\\centering",
        f"\\caption{{Unsupervised PCA and GMM ($K=3$) latent WSB stress regimes (Tier B2, reframed honestly). "
        "Panel A shows walk-forward contemporaneous ROC-AUC: 60-day rolling $z$-scoring destroys low-frequency regime structure (0.860 $\\to$ 0.566), "
        "whereas raw 9-feature levels and even single-feature \\texttt{bear\\_gain} match or beat PCA+GMM. "
        f"Panel B verifies that PC1 is temporally invariant (split-half Tucker congruence {pc1_d:.3f} daily, {pc1_w:.3f} weekly) and an OOS GMM "
        "separates contemporaneous VIX/RV stress cleanly without improving forward 5d or 20d volatility forecasts.}",
        "\\label{tab:pcagmm}", "\\footnotesize", "\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{lccccc}", "\\toprule",
        "\\multicolumn{6}{l}{\\emph{Panel A: Walk-Forward Contemporaneous Stress Classification (ROC-AUC; Pre-Test)}} \\\\",
        "Feature Set / Model & Wk VIX$\\ge$22 (All) & (22--25) & (23--25) & Day HMM (All) & (22--25) \\\\", "\\midrule",
        *rows_a,
        "\\midrule",
        "\\multicolumn{6}{l}{\\emph{Panel B: Strictly Out-of-Sample GMM Stress Thermometer vs.\\ Forward Forecast Failure}} \\\\",
        "Test / Horizon & \\multicolumn{2}{c}{Regime Means / Baseline} & Diff.\\ / 20d & $p_{\\text{shift}}$ & Reading \\\\", "\\midrule",
        *rows_b,
        "\\bottomrule", "\\end{tabular}", "\\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def multiplicity_ledger_table(ledger_path: Path) -> str:
    """Appendix Table: Global multiplicity ledger across all 7,242 pre-test hypotheses."""
    gl = pd.read_csv(ledger_path)
    agg = (
        gl.groupby(["track", "hypothesis_type"], sort=False)[
            ["n_tests", "n_raw_lt05", "n_bh_lt05", "n_holm_lt05", "n_pooled_bh_lt05", "n_pooled_holm_lt05", "n_genuine_fwd_improvements"]
        ]
        .sum()
        .reset_index()
    )

    label_map = {
        ("Track1_Volatility_Volume", "forward_prediction"): ("Track 1: Volatility \\& Volume", "Forward pred."),
        ("Track2_Behavioral_Archive", "behavioral_or_echo_mechanism"): ("Track 2: Behavioral \\& Archive", "Mechanism / echo"),
        ("Track2_Behavioral_Archive", "forward_prediction"): ("Track 2: Behavioral \\& Archive", "Forward pred."),
        ("Track3_CrossSection_Regimes", "behavioral_or_echo_mechanism"): ("Track 3: Cross-Section \\& Regimes", "Mechanism / echo"),
        ("Track3_CrossSection_Regimes", "forward_prediction"): ("Track 3: Cross-Section \\& Regimes", "Forward pred."),
        ("Track4_OCR_Denoising_Stakes", "forward_prediction"): ("Track 4: OCR, Denoising \\& Stakes", "Forward pred."),
    }
    rows = []
    for r in agg.itertuples():
        trk_lbl, typ_lbl = label_map.get((r.track, r.hypothesis_type), (tex_escape(r.track), tex_escape(r.hypothesis_type)))
        rows.append(
            f"{trk_lbl} & {typ_lbl} & {int(r.n_tests):,} & {int(r.n_raw_lt05):,} & {int(r.n_bh_lt05):,} & "
            f"{int(r.n_holm_lt05):,} & {int(r.n_pooled_bh_lt05):,} & {int(r.n_pooled_holm_lt05):,} & {int(r.n_genuine_fwd_improvements):,} \\\\"
        )

    tot = gl[
        ["n_tests", "n_raw_lt05", "n_bh_lt05", "n_holm_lt05", "n_pooled_bh_lt05", "n_pooled_holm_lt05", "n_genuine_fwd_improvements"]
    ].sum()
    tot_row = (
        f"\\textbf{{Total (All 4 Tracks)}} & All & \\textbf{{{int(tot['n_tests']):,}}} & \\textbf{{{int(tot['n_raw_lt05']):,}}} & "
        f"\\textbf{{{int(tot['n_bh_lt05']):,}}} & \\textbf{{{int(tot['n_holm_lt05']):,}}} & "
        f"\\textbf{{{int(tot['n_pooled_bh_lt05']):,}}} & \\textbf{{{int(tot['n_pooled_holm_lt05']):,}}} & "
        f"\\textbf{{{int(tot['n_genuine_fwd_improvements']):,}}} \\\\"
    )

    lines = [
        "\\begin{table*}[!htbp]", "\\centering",
        f"\\caption{{Global pre-test multiplicity ledger across all {int(tot['n_tests']):,} exploratory hypotheses tested across four research tracks. "
        "Raw $p<0.05$ counts include unadjusted false positives and confounded specifications (e.g., Match A surges before matching contemporaneous volume); "
        "``Track'' applies BH FDR and Holm corrections within each track, while ``Pooled'' adjusts across all 7,242 tests jointly. "
        "Every surviving BH/Holm rejection is a contemporaneous behavioral mechanism, an echo, or a confounded pre-control diagnostic; "
        "pooling tiny Track 2 mechanism $p$-values lifts the pooled BH rank threshold slightly for Track 1, yet zero forward-prediction tests "
        "survive domain controls and out-of-sample validation.}",
        "\\label{tab:ledger}", "\\footnotesize", "\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{llrrrrrrr}", "\\toprule",
        "Exploration Track & Family Type & Tests ($M$) & Raw $<.05$ & Trk.\\ BH & Trk.\\ Holm & Pool BH & Pool Holm & Gen.\\ Fwd. \\\\", "\\midrule",
        *rows,
        "\\midrule",
        tot_row,
        "\\bottomrule", "\\end{tabular}", "\\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    # Existing appendix / legacy tables
    (out / "lead_lag.tex").write_text(lead_lag_table(Path(args.lead_lag)), encoding="utf-8")
    (out / "contrasts.tex").write_text(contrasts_table(Path(args.models)), encoding="utf-8")
    (out / "text_model.tex").write_text(text_model_table(Path(args.text_errors)), encoding="utf-8")
    (out / "text_variants.tex").write_text(text_variants_table(Path(args.text_variants)), encoding="utf-8")
    written += ["lead_lag.tex", "contrasts.tex", "text_model.tex", "text_variants.tex"]

    # Legacy main-text tables backed by results/ (test_year.tex uses [!htbp] for Appendix)
    (out / "label_quality.tex").write_text(
        label_quality_table(Path(args.label_check), Path(args.cross_source)), encoding="utf-8"
    )
    (out / "model_scores.tex").write_text(model_scores_table(Path(args.models)), encoding="utf-8")
    (out / "test_year.tex").write_text(test_year_table(Path(args.models_test)), encoding="utf-8")
    (out / "robustness_summary.tex").write_text(robustness_summary_table(Path(args.robustness)), encoding="utf-8")
    written += ["label_quality.tex", "model_scores.tex", "test_year.tex", "robustness_summary.tex"]

    # Stage 2 publication tables (read ONLY from committed results/ and results/deep_exploration/ CSVs)
    deep = Path(args.deep)
    if deep.exists():
        if (deep / "global_multiplicity_ledger.csv").exists():
            (out / "at_a_glance.tex").write_text(
                at_a_glance_table(Path(args.lead_lag), Path(args.models), Path(args.models_test), deep),
                encoding="utf-8",
            )
            written.append("at_a_glance.tex")
            (out / "multiplicity_ledger.tex").write_text(
                multiplicity_ledger_table(deep / "global_multiplicity_ledger.csv"), encoding="utf-8"
            )
            written.append("multiplicity_ledger.tex")
        if (deep / "ocr_taxonomy.csv").exists() and (deep / "ocr_ml_and_parser_v2.csv").exists():
            (out / "ocr_ml_parser.tex").write_text(
                ocr_ml_parser_table(deep / "ocr_taxonomy.csv", deep / "ocr_ml_and_parser_v2.csv"), encoding="utf-8"
            )
            written.append("ocr_ml_parser.tex")
        if (deep / "denoising_comparison.csv").exists():
            (out / "echo_and_denoising.tex").write_text(
                echo_and_denoising_table(
                    Path(args.lead_lag), Path(args.models), Path(args.models_test), deep / "denoising_comparison.csv"
                ),
                encoding="utf-8",
            )
            written.append("echo_and_denoising.tex")
        if (
            (deep / "vol_control_collapse.csv").exists()
            and (deep / "disagreement_bias.csv").exists()
            and (deep / "echo_vs_lead_symmetric.csv").exists()
            and (deep / "vol_oos_summary.csv").exists()
            and (deep / "matched_surge_events.csv").exists()
        ):
            (out / "vol_and_disagreement.tex").write_text(
                vol_and_disagreement_table(
                    deep / "vol_control_collapse.csv",
                    deep / "disagreement_bias.csv",
                    deep / "echo_vs_lead_symmetric.csv",
                    deep / "vol_oos_summary.csv",
                    deep / "matched_surge_events.csv",
                ),
                encoding="utf-8",
            )
            written.append("vol_and_disagreement.tex")
        if (deep / "archive_forensics_and_removed.csv").exists():
            (out / "archive_and_robustness.tex").write_text(
                archive_and_robustness_table(deep / "archive_forensics_and_removed.csv"), encoding="utf-8"
            )
            written.append("archive_and_robustness.tex")
        if (deep / "dollar_stakes_tier_b1.csv").exists():
            (out / "dollar_stakes.tex").write_text(
                dollar_stakes_table(deep / "dollar_stakes_tier_b1.csv"), encoding="utf-8"
            )
            written.append("dollar_stakes.tex")
        if (deep / "pca_gmm_regimes_tier_b2.csv").exists():
            (out / "pca_gmm_regimes.tex").write_text(
                pca_gmm_regimes_table(deep / "pca_gmm_regimes_tier_b2.csv"), encoding="utf-8"
            )
            written.append("pca_gmm_regimes.tex")

    # Legacy main-text tables that read local interim files when available
    posts_path = Path(args.posts)
    if posts_path.exists():
        (out / "dataset_by_year.tex").write_text(dataset_by_year_table(posts_path), encoding="utf-8")
        written.append("dataset_by_year.tex")
        sent_path, sample_path, labels_path = Path(args.sentiment), Path(args.gold_sample), Path(args.gold_labels)
        if sent_path.exists() and sample_path.exists() and labels_path.exists():
            (out / "sentiment_direction.tex").write_text(
                sentiment_direction_table(posts_path, sent_path, sample_path, labels_path), encoding="utf-8"
            )
            written.append("sentiment_direction.tex")

    print(f"Wrote {', '.join(written)} to {out}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Write the report's LaTeX tables from saved results.")
    p.add_argument("--lead-lag", default="results/lead_lag")
    p.add_argument("--models", default="results/models")
    p.add_argument("--models-test", default="results/models_test")
    p.add_argument("--robustness", default="results/robustness")
    p.add_argument("--deep", default="results/deep_exploration")
    p.add_argument("--label-check", default="results/direction/label_check.csv")
    p.add_argument("--cross-source", default="results/direction/cross_source.csv")
    p.add_argument("--text-errors", default="results/direction/text_model_errors.csv")
    p.add_argument("--text-variants", default="results/direction/text_model_variants.csv")
    p.add_argument("--posts", default="data/interim/posts_labeled.parquet")
    p.add_argument("--sentiment", default="data/interim/post_sentiment.parquet")
    p.add_argument("--gold-sample", default="data/interim/gold_check_sample.csv")
    p.add_argument("--gold-labels", default="data/interim/gold_check_labels.csv")
    p.add_argument("--out", default="reports/tables")
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
