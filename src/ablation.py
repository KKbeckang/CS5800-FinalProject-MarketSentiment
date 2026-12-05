#!/usr/bin/env python3
"""Ablation study: which blocks of Reddit features, if any, add to a price-only forecast.

Added on Dec 5, after the main results and the hand check, at a reviewer's suggestion,
so it is exploratory. It uses only days before the test year and refuses to touch it.

Feature sets ("price" is the price-only baseline of the main run: past 1, 5, 20 and
60-day returns, volatility, volume, RSI, MACD and the VIX level):

    price            price only
    reddit           every Reddit feature and no price
    price_reddit     price plus every Reddit feature
    minus_<block>    price_reddit without one block

Reddit blocks: tone (FinBERT, VADER), attention (number of posts), gain (the naive
Gain share) and direction (greed, fear, and the share of posts with a known direction).

Models: the four of the main run plus two tree ensembles, a random forest and
gradient-boosted trees (scikit-learn's histogram GBDT, the same family as XGBoost and
LightGBM). Validation is the main run's walk-forward with a 20-day embargo, so every
set is scored on the same days. Differences in ROC-AUC come with 95% block-bootstrap
intervals:

    price_reddit vs price           do Reddit features add anything at all?
    reddit vs price                 Reddit alone against price alone
    price_reddit vs minus_<block>   what each block adds on top of the others

Example
-------
    python src/ablation.py --scope MARKET --price-ticker SPY --threshold 0.05

Output
------
    results/ablation/<scope>_<target>_scores.csv      ROC-AUC, PR-AUC and Brier score per set and model
    results/ablation/<scope>_<target>_contrasts.csv   differences in ROC-AUC, with 95% intervals
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

import train_models as tm

TEST_START = pd.Timestamp("2025-11-01")
BLOCKS = {
    "tone": ["finbert_z", "vader_z"],
    "attention": ["log_posts_z"],
    "gain": ["gain_share_z"],
    "direction": ["greed_z", "fear_z", "coverage_z"],
}
CONTRASTS = [("price_reddit", "price"), ("reddit", "price")] + [("price_reddit", f"minus_{b}") for b in BLOCKS]


def log(msg: str) -> None:
    print(msg, flush=True)


def ablation_sets(price_columns: list[str], available: set[str]) -> dict[str, list[str]]:
    """Feature sets built from the blocks that are present."""
    reddit = [c for columns in BLOCKS.values() for c in columns if c in available]
    sets = {"price": list(price_columns), "reddit": reddit, "price_reddit": list(price_columns) + reddit}
    for name, columns in BLOCKS.items():
        if any(c in available for c in columns):
            sets[f"minus_{name}"] = list(price_columns) + [c for c in reddit if c not in columns]
    return sets


def make_models(seed: int) -> dict:
    models = tm.make_models(seed)
    models["random_forest"] = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, max_features="sqrt",
                                                     random_state=seed, n_jobs=4)
    models["gbdt"] = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                    l2_regularization=1.0, random_state=seed)
    return models


def evaluate(table: pd.DataFrame, sets: dict[str, list[str]], kind: str, args: argparse.Namespace):
    finished = table[f"target_{kind}"].notna()
    frame, y = table[finished], table.loc[finished, f"target_{kind}"].to_numpy()
    dates = frame.index.to_numpy()
    models = make_models(args.seed)
    predictions = {}
    for name, columns in sets.items():
        x = frame[columns].to_numpy(dtype=float)
        for model_name, model in models.items():
            cap = args.max_svm_rows if model_name == tm.SVM else None
            predictions[(name, model_name)] = tm.out_of_fold_scores(x, y, model, args.min_train, args.val_size,
                                                                    args.horizon, dates=dates, max_train_rows=cap,
                                                                    seed=args.seed)
    rows = []
    for better, base in CONTRASTS:
        for model_name in models:
            if (better, model_name) in predictions and (base, model_name) in predictions:
                result = tm.block_bootstrap_diff(y, predictions[(better, model_name)], predictions[(base, model_name)],
                                                 dates=dates)
                rows.append({"set": better, "versus": base, "model": model_name, **result})
    scores = tm.score_table(y, predictions).rename(columns={"group": "set"})
    return scores, pd.DataFrame(rows)


def run(args: argparse.Namespace) -> int:
    if args.test_start or pd.Timestamp(args.end) > TEST_START:
        raise SystemExit("The ablation is exploratory and uses pre-test days only: leave --end at 2025-11-01 or earlier.")
    table, groups = tm.load_design(args)
    index_columns = {c for c in table.columns if c.endswith("_z") and c != "volume_z"}
    sets = ablation_sets(groups["price"], index_columns)
    label = "PANEL" if args.pool else args.scope
    log(f"{label}: {table.index.nunique()} days; sets: {', '.join(sets)}.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for kind in tm.TARGETS:
        scores, contrasts = evaluate(table, sets, kind, args)
        scores.to_csv(out / f"{label}_{kind}_scores.csv", index=False)
        contrasts.to_csv(out / f"{label}_{kind}_contrasts.csv", index=False)
        log(f"\n--- {kind}")
        log(scores.pivot(index="set", columns="model", values="roc_auc").to_string(float_format=lambda v: f"{v:.3f}"))
        log(contrasts.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    log(f"\nWrote {out}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = tm.build_parser()
    p.description = "Ablation study of Reddit feature blocks, on pre-test days only."
    p.set_defaults(out="results/ablation")
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
