"""Tests for the report's table writer (small made-up result files)."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import report_tables as rt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_signs_are_math_symbols_and_zero_has_none():
    assert rt.signed(-0.0031, 3) == "$-$0.003"
    assert rt.signed(0.0142, 3) == "$+$0.014"
    assert rt.signed(-0.0004, 3) == "0.000"


def test_an_interval_that_excludes_zero_is_bold():
    assert rt.interval(pd.Series({"diff": -0.037, "low": -0.080, "high": -0.002})).startswith("\\textbf{")
    assert not rt.interval(pd.Series({"diff": 0.004, "low": -0.017, "high": 0.025})).startswith("\\textbf{")


def test_lead_lag_rows_put_market_then_panel():
    market = pd.DataFrame({"column": ["greed_z"], "forward_p_holm": [1.0], "reverse_p_holm": [0.016],
                           "reverse_coef_sum": [27.94], "verdict": ["echo"]})
    panel = pd.DataFrame({"column": ["greed_z"], "forward_p_holm": [0.862], "reverse_p_holm": [0.094],
                          "reverse_coef_sum": [-1.44], "verdict": ["none"]})
    row = rt.lead_lag_rows(market, panel, {"greed_z": "Greed"})[0]
    assert row == "Greed & 1.00 & 0.016 & $+$27.9 & echo & 0.862 & 0.094 & $-$1.4 & none \\\\"


def test_text_variants_table_has_no_change_for_the_original(tmp_path):
    rows = [{"variant": v, "roc_auc": 0.7, "vs_tfidf_diff": 0.02, "vs_tfidf_low": 0.01, "vs_tfidf_high": 0.03,
             "auc_market_index": 0.55, "bear_precision_at_0.9": 0.857, "bear_called_at_0.9": 14} for v in rt.VARIANTS]
    path = tmp_path / "variants.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    tex = rt.text_variants_table(path)
    assert "TF-IDF words (original) & 0.700 & --- &" in tex
    assert tex.count("\\textbf{$+$0.020") == len(rt.VARIANTS) - 1 and "86\\% (14)" in tex


def test_text_model_table_lists_every_row(tmp_path):
    rows = [{"kind": kind, "name": name, "n": 100, "bear_share": 0.16, "roc_auc": 0.7} for kind, name in rt.TEXT_ROWS]
    path = tmp_path / "errors.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    tex = rt.text_model_table(path)
    assert tex.count("16.0\\%") == len(rt.TEXT_ROWS) and "\\label{tab:textfail}" in tex


def test_dataset_by_year_table_computes_rates_and_split(tmp_path):
    rows = [
        {"created_utc": 1609459200, "trade_date": pd.Timestamp("2021-01-04"), "flair": "Gain",
         "image_urls": ["http://img/1.png"], "removed_by_category": "moderator", "direction": "bull", "n_read": 1},
        {"created_utc": 1609545600, "trade_date": pd.Timestamp("2021-01-04"), "flair": "Loss",
         "image_urls": ["http://img/2.png"], "removed_by_category": None, "direction": "unknown", "n_read": 0},
        {"created_utc": 1762128000, "trade_date": pd.Timestamp("2025-11-03"), "flair": "Gain",
         "image_urls": [], "removed_by_category": None, "direction": "bear", "n_read": 0},
    ]
    path = tmp_path / "posts_labeled.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    tex = rt.dataset_by_year_table(path)
    assert "\\label{tab:dataset}" in tex
    assert "2021 & 2 & 50.0\\% & 50.0\\% & 100.0\\% & 50.0\\% & 50.0\\%" in tex
    assert "Test year (Nov 2025--Oct 2026) & 1 & 100.0\\% & 0.0\\% & 0.0\\%" in tex
    assert "Total (2020--2026) & 3 &" in tex


def test_label_quality_table_renders_main_and_strict(tmp_path):
    check = pd.DataFrame([
        {"class": "bull", "weight": 0.7, "labeled": 25, "judged": 20, "right": 20, "precision": 1.0,
         "low": 0.88, "high": 1.0, "strict_precision": 0.8, "strict_low": 0.6, "strict_high": 0.92},
        {"class": "bear", "weight": 0.3, "labeled": 25, "judged": 10, "right": 7, "precision": 0.7,
         "low": 0.4, "high": 0.9, "strict_precision": 0.28, "strict_low": 0.14, "strict_high": 0.47},
        {"class": "weighted", "weight": 1.0, "labeled": 50, "judged": 30, "right": 27, "precision": 0.91,
         "low": 0.8, "high": 0.96, "strict_precision": 0.644, "strict_low": 0.52, "strict_high": 0.75},
    ])
    cross = pd.DataFrame([{"posts_with_both": 1000, "agree": 0.914, "implied_accuracy_if_independent": 0.955}])
    p_check, p_cross = tmp_path / "check.csv", tmp_path / "cross.csv"
    check.to_csv(p_check, index=False)
    cross.to_csv(p_cross, index=False)
    tex = rt.label_quality_table(p_check, p_cross)
    assert "\\label{tab:labelquality}" in tex
    assert "Weighted overall & 27 / 30 & 91.0 & [80.0, 96.0]" in tex
    assert "Weighted overall & 27 / 50 & 64.4 & [52.0, 75.0]" in tex
    assert "91.4\\%" in tex


def test_sentiment_direction_table_excludes_test_year(tmp_path):
    posts = pd.DataFrame([
        {"id": "1", "trade_date": pd.Timestamp("2024-01-02"), "flair": "Gain", "direction": "bull"},
        {"id": "2", "trade_date": pd.Timestamp("2024-01-03"), "flair": "Gain", "direction": "bear"},
        {"id": "3", "trade_date": pd.Timestamp("2024-01-04"), "flair": "Loss", "direction": "bull"},
        {"id": "4", "trade_date": pd.Timestamp("2024-01-05"), "flair": "Loss", "direction": "bear"},
        {"id": "5", "trade_date": pd.Timestamp("2026-01-05"), "flair": "Loss", "direction": "bull"},  # test year: excluded
    ])
    sent = pd.DataFrame([
        {"id": "1", "vader": 0.5, "finbert": 0.4},
        {"id": "2", "vader": 0.4, "finbert": 0.3},
        {"id": "3", "vader": -0.3, "finbert": -0.2},
        {"id": "4", "vader": -0.4, "finbert": -0.3},
        {"id": "5", "vader": 9.9, "finbert": 9.9},
    ])
    sample = pd.DataFrame([{"id": "1"}, {"id": "2"}, {"id": "3"}, {"id": "4"}])
    labels = pd.DataFrame([{"id": "1", "label": "bull"}, {"id": "2", "label": "bear"},
                           {"id": "3", "label": "bull"}, {"id": "4", "label": "bear"}])
    p_posts, p_sent = tmp_path / "posts.parquet", tmp_path / "sent.parquet"
    p_samp, p_lab = tmp_path / "samp.csv", tmp_path / "lab.csv"
    posts.to_parquet(p_posts, index=False)
    sent.to_parquet(p_sent, index=False)
    sample.to_csv(p_samp, index=False)
    labels.to_csv(p_lab, index=False)
    tex = rt.sentiment_direction_table(p_posts, p_sent, p_samp, p_lab)
    assert "\\label{tab:sentimentdir}" in tex
    assert "Gain flair, all ($n=4$)" in tex  # test-year row #5 must be excluded
    assert "Bullish Loss ($n=1$) & $-$0.300 & $-$0.200" in tex


def test_model_scores_and_test_year_and_robustness_tables(tmp_path):
    # Synthetic scores & contrasts for model_scores_table and test_year_table
    mod_dir = tmp_path / "models"
    mod_dir.mkdir()
    for scope in ("MARKET", "PANEL"):
        for kind in ("drawdown", "rebound"):
            score_rows = [{"group": g, "model": m, "n": 250, "events": 30, "roc_auc": 0.65, "pr_auc": 0.30,
                           "base_rate": 0.12, "brier": 0.1} for g in rt.GROUPS for m in rt.MODELS]
            pd.DataFrame(score_rows).to_csv(mod_dir / f"{scope}_{kind}_scores.csv", index=False)
            c_rows = []
            for m in rt.MODELS:
                c_rows.append({"group": "tone_gain_direction", "versus": "tone_gain", "model": m,
                               "diff": -0.004, "low": -0.010, "high": 0.002, "n": 250})
                c_rows.append({"group": "tone_gain_split_fear", "versus": "tone_gain_direction", "model": m,
                               "diff": 0.001, "low": -0.003, "high": 0.005, "n": 250})
            pd.DataFrame(c_rows).to_csv(mod_dir / f"{scope}_{kind}_contrasts.csv", index=False)

    tex_scores = rt.model_scores_table(mod_dir)
    assert "\\label{tab:scores}" in tex_scores and tex_scores.count("0.650 & 0.300") == 2 * len(rt.GROUPS) * len(rt.MODELS)
    tex_test = rt.test_year_table(mod_dir)
    assert "\\label{tab:testyear}" in tex_test and tex_test.count("\\quad L2 logit") == 4

    # Synthetic robustness summary files
    rob_dir = tmp_path / "rob"
    (rob_dir / "panel").mkdir(parents=True)
    for sub, specs in [(rob_dir, rt.ROBUST_MARKET), (rob_dir / "panel", rt.ROBUST_PANEL)]:
        ll_rows = [{"check": c, "column": col, "verdict": "echo"}
                   for c, _ in specs if c != "vol_threshold" for col in ("greed_z", "fear_z")]
        pd.DataFrame(ll_rows).to_csv(sub / "summary_lead_lag.csv", index=False)
        m_rows = [{"check": c, "target": t, "model": m, "diff": -0.002, "low": -0.008, "high": 0.004, "includes_zero": True}
                  for c, _ in specs for t in ("drawdown", "rebound") for m in rt.MODELS]
        pd.DataFrame(m_rows).to_csv(sub / "summary_models.csv", index=False)

    tex_rob = rt.robustness_summary_table(rob_dir)
    assert "\\label{tab:robustness}" in tex_rob
    assert "Vol.-scaled threshold & --- & 8/8" in tex_rob
    assert "Drop stale ($\\ge 7$\\,d)$^*$ & echo / echo & 8/8" in tex_rob
    assert "\\begin{table*}[!htbp]" in tex_test


def _extract_tabular_spec(tex: str) -> str:
    tag = "\\begin{tabular}{"
    start = tex.index(tag) + len(tag)
    depth = 1
    i = start
    while i < len(tex) and depth > 0:
        if tex[i] == "{":
            depth += 1
        elif tex[i] == "}":
            depth -= 1
        i += 1
    return tex[start : i - 1]


def _count_tabular_cols(spec: str) -> int:
    cleaned = re.sub(r"[pmb@><]\{[^}]*\}", "X", spec)
    return len(re.findall(r"[lcrX]", cleaned))


def _assert_valid_latex_table(tex: str, expected_label: str, expected_pos: str) -> None:
    non_ascii = [c for c in tex if ord(c) > 127]
    assert not non_ascii, f"Non-ASCII characters found: {set(non_ascii)}"
    assert f"\\label{{{expected_label}}}" in tex
    assert f"\\begin{{table*}}{expected_pos}" in tex
    assert "$$" not in tex, "Double-dollar math typo detected"
    assert not re.search(r"(?<!\\)%", tex), "Unescaped % detected"
    assert tex.count("{") == tex.count("}"), "Unbalanced curly braces"
    for idx, line in enumerate(tex.splitlines(), 1):
        no_esc_dollar = re.sub(r"\\\$", "", line)
        assert no_esc_dollar.count("$") % 2 == 0, f"Unbalanced $ on line {idx}: {line}"
        no_math = re.sub(r"\$[^$]*\$", "", no_esc_dollar)
        assert not re.search(r"(?<!\\)_", no_math), f"Unescaped _ outside math on line {idx}: {line}"
    ncols = _count_tabular_cols(_extract_tabular_spec(tex))
    in_tab = False
    for idx, line in enumerate(tex.splitlines(), 1):
        if "\\begin{tabular}" in line:
            in_tab = True
            continue
        if "\\end{tabular}" in line:
            in_tab = False
            continue
        if in_tab and line.strip().endswith("\\\\"):
            row = line.strip()[:-2]
            cells = re.split(r"(?<!\\)&", row)
            total = sum(int(mc.group(1)) if (mc := re.search(r"\\multicolumn\{(\d+)\}", c)) else 1 for c in cells)
            assert total == ncols, f"Row {idx} has {total} cols, expected {ncols}: {line}"


def test_stage2_helpers():
    assert rt.tex_escape("a_b & 10%") == "a\\_b \\& 10\\%"
    assert rt.p_fmt(0.0002) == "$<0.001$"
    assert rt.p_fmt(0.999) == "1.00"
    assert rt.p_fmt(0.134) == "0.134"
    assert rt.fmt_ci(-0.004, -0.028, 0.020) == "$-$0.004 [$-$0.028, $+$0.020]"
    assert rt.fmt_ci(0.030, 0.011, 0.053).startswith("\\textbf{")


def test_stage2_tables_clean_clone_and_latex_validity(tmp_path):
    """Running report_tables.py without data/interim/ writes all 9 Stage-2 tables with valid LaTeX."""
    results = REPO_ROOT / "results"
    args = SimpleNamespace(
        lead_lag=str(results / "lead_lag"),
        models=str(results / "models"),
        models_test=str(results / "models_test"),
        robustness=str(results / "robustness"),
        deep=str(results / "deep_exploration"),
        label_check=str(results / "direction" / "label_check.csv"),
        cross_source=str(results / "direction" / "cross_source.csv"),
        text_errors=str(results / "direction" / "text_model_errors.csv"),
        text_variants=str(results / "direction" / "text_model_variants.csv"),
        posts=str(tmp_path / "missing_posts.parquet"),
        sentiment=str(tmp_path / "missing_sent.parquet"),
        gold_sample=str(tmp_path / "missing_sample.csv"),
        gold_labels=str(tmp_path / "missing_labels.csv"),
        out=str(tmp_path / "tables"),
    )
    assert rt.run(args) == 0

    main_expected = {
        "at_a_glance.tex": "tab:glance",
        "ocr_ml_parser.tex": "tab:ocrml",
        "echo_and_denoising.tex": "tab:denoise",
        "vol_and_disagreement.tex": "tab:volcollapse",
        "archive_and_robustness.tex": "tab:archive",
    }
    app_expected = {
        "test_year.tex": "tab:testyear",
        "dollar_stakes.tex": "tab:stakes",
        "pca_gmm_regimes.tex": "tab:pcagmm",
        "multiplicity_ledger.tex": "tab:ledger",
    }
    out_dir = tmp_path / "tables"
    for fname, lbl in main_expected.items():
        _assert_valid_latex_table((out_dir / fname).read_text(encoding="utf-8"), lbl, "[t]")
    for fname, lbl in app_expected.items():
        _assert_valid_latex_table((out_dir / fname).read_text(encoding="utf-8"), lbl, "[!htbp]")

    # Verify all 7 mandatory skeptic-audit disclosures/fixes + Gate 1/3 reconciliations appear in generated tables
    glance_tex = (out_dir / "at_a_glance.tex").read_text(encoding="utf-8")
    assert "0/48 WF" in glance_tex and "0/80 WF" not in glance_tex and "\\tabcolsep" in glance_tex

    ocr_tex = (out_dir / "ocr_ml_parser.tex").read_text(encoding="utf-8")
    assert "96.4\\%" in ocr_tex and "R3 shares" in ocr_tex and "R1+R2 options" in ocr_tex
    assert "1,626 & 0.513 & --- & --- & ---" in ocr_tex and "\\footnotesize" in ocr_tex

    den_tex = (out_dir / "echo_and_denoising.tex").read_text(encoding="utf-8")
    assert "Naive EWMA5" in den_tex and "$-$0.262" in den_tex and "18 / 22" in den_tex

    vol_tex = (out_dir / "vol_and_disagreement.tex").read_text(encoding="utf-8")
    assert "65{,}546" in vol_tex and "0.059 & 0.288 & 0.360 & 0.366 & 0.375" in vol_tex
    assert "148.2$\\times$" in vol_tex and "0/1,707" in vol_tex

    arch_tex = (out_dir / "archive_and_robustness.tex").read_text(encoding="utf-8")
    assert "$+$3.72" in arch_tex and "Pure-Text Ticker FE" in arch_tex and "$-$5.39" in arch_tex

    stk_tex = (out_dir / "dollar_stakes.tex").read_text(encoding="utf-8")
    assert "$+$1.90 ($t=+2.82$)" in stk_tex and "6/6 yrs $>0$; T1 $+$7.47" in stk_tex and "1{,}115" in stk_tex

    pg_tex = (out_dir / "pca_gmm_regimes.tex").read_text(encoding="utf-8")
    assert "0.860" in pg_tex and "0.566" in pg_tex and "$+$3.03" in pg_tex and "\\footnotesize" in pg_tex

    led_tex = (out_dir / "multiplicity_ledger.tex").read_text(encoding="utf-8")
    assert "\\textbf{7,242}" in led_tex and "\\textbf{0}" in led_tex and "lifts the pooled BH" in led_tex
