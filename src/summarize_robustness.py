#!/usr/bin/env python3
"""Put the pre-test robustness checks next to the main run, for the market.

Reads what lead_lag.py and train_models.py wrote for the main run and for each check,
and keeps the two results the conclusions rest on: the lead-or-echo verdicts, and the
main nested contrast (does direction add to price, FinBERT and the naive Gain share?).

Checks (all on days before the test year):

    no_gme            index days from 2021-01-01 to 2021-03-01 left out
    text_only         direction from titles and bodies only
    screenshot_only   direction from screenshots only (added after the hand check, exploratory)
    vol_threshold     events are moves above 1.25 x past 20-day volatility x sqrt(20); models only,
                      since the lead-or-echo verdicts are about returns and do not use a threshold

Example
-------
    python src/summarize_robustness.py

Output
------
    results/robustness/summary_lead_lag.csv   verdicts for each check and column
    results/robustness/summary_models.csv     the main contrast for each check, target and model
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

CHECKS = ["main", "no_gme", "text_only", "screenshot_only", "vol_threshold"]
MAIN_CONTRAST = ("tone_gain_direction", "tone_gain")


def folders(results: Path, check: str) -> tuple[Path, Path]:
    if check == "main":
        return results / "lead_lag", results / "models"
    return results / "robustness" / check / "lead_lag", results / "robustness" / check / "models"


def lead_lag_rows(results: Path, scope: str) -> pd.DataFrame:
    rows = []
    for check in CHECKS:
        path = folders(results, check)[0] / f"{scope}_verdicts.csv"
        if path.exists():
            table = pd.read_csv(path)
            rows.append(table[["column", "forward_p", "forward_p_holm", "reverse_p", "reverse_p_holm", "verdict", "n"]]
                        .assign(check=check))
    return pd.concat(rows, ignore_index=True)[["check", "column", "verdict", "reverse_p", "reverse_p_holm",
                                               "forward_p", "forward_p_holm", "n"]]


def model_rows(results: Path, scope: str) -> pd.DataFrame:
    rows = []
    for check in CHECKS:
        folder = folders(results, check)[1]
        for kind in ("drawdown", "rebound"):
            contrasts, scores = folder / f"{scope}_{kind}_contrasts.csv", folder / f"{scope}_{kind}_scores.csv"
            if not contrasts.exists():
                continue
            table = pd.read_csv(contrasts)
            main = table[(table["group"] == MAIN_CONTRAST[0]) & (table["versus"] == MAIN_CONTRAST[1])]
            auc = pd.read_csv(scores).set_index(["group", "model"])
            for r in main.itertuples():
                rows.append({"check": check, "target": kind, "model": r.model, "diff": r.diff, "low": r.low,
                             "high": r.high, "includes_zero": r.low <= 0 <= r.high,
                             "auc_with_direction": auc.loc[(MAIN_CONTRAST[0], r.model), "roc_auc"],
                             "auc_price_only": auc.loc[("price", r.model), "roc_auc"],
                             "events": int(auc.loc[("price", r.model), "events"]), "n": int(r.n)})
    return pd.DataFrame(rows)


def run(args: argparse.Namespace) -> int:
    results = Path(args.results)
    out = results / "robustness"
    out.mkdir(parents=True, exist_ok=True)
    verdicts, models = lead_lag_rows(results, args.scope), model_rows(results, args.scope)
    verdicts.to_csv(out / "summary_lead_lag.csv", index=False)
    models.to_csv(out / "summary_models.csv", index=False)
    keep = verdicts[verdicts["column"].isin(["greed_z", "fear_z", "greed_minus_fear_z", "gain_share_z"])]
    print(keep.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print()
    print(models.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print()
    print(models.groupby("check")["includes_zero"].agg(["sum", "size"]).rename(columns={"sum": "include_0", "size": "intervals"}))
    print(f"\nWrote {out / 'summary_lead_lag.csv'} and {out / 'summary_models.csv'}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compare the robustness checks with the main run.")
    p.add_argument("--results", default="results")
    p.add_argument("--scope", default="MARKET")
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
