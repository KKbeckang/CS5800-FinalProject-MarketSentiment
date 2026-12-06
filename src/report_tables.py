#!/usr/bin/env python3
"""Write the report's appendix tables as LaTeX, straight from the saved results.

Nothing is re-estimated: each table reads CSV files under results/ and writes one .tex
file under reports/tables/, which reports/main.tex includes with \\input. Rerun this
after any result changes so the report cannot drift from the numbers.

    lead_lag.tex     lead-lag verdicts for the market and the eight-stock panel, including
                     the two parts of fear (bullish losses, bearish gains)
    contrasts.tex    ROC-AUC differences with block-bootstrap intervals: adding direction,
                     and splitting fear into its two parts
    text_model.tex   where the screenshot-trained text model fails (text_model_errors.py)
    text_variants.tex  stronger text representations against the original (text_model_variants.py)

Example
-------
    python src/report_tables.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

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
        "\\begin{table*}[t]", "\\centering",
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
        "\\begin{table*}[t]", "\\centering",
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
        "\\begin{table}[t]", "\\centering",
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
        "\\begin{table*}[t]", "\\centering",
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


def run(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "lead_lag.tex").write_text(lead_lag_table(Path(args.lead_lag)), encoding="utf-8")
    (out / "contrasts.tex").write_text(contrasts_table(Path(args.models)), encoding="utf-8")
    (out / "text_model.tex").write_text(text_model_table(Path(args.text_errors)), encoding="utf-8")
    (out / "text_variants.tex").write_text(text_variants_table(Path(args.text_variants)), encoding="utf-8")
    print(f"Wrote lead_lag.tex, contrasts.tex, text_model.tex and text_variants.tex to {out}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Write the report's appendix tables from saved results.")
    p.add_argument("--lead-lag", default="results/lead_lag")
    p.add_argument("--models", default="results/models")
    p.add_argument("--text-errors", default="results/direction/text_model_errors.csv")
    p.add_argument("--text-variants", default="results/direction/text_model_variants.csv")
    p.add_argument("--out", default="reports/tables")
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
