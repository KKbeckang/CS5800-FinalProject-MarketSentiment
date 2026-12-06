#!/usr/bin/env python3
"""Exploratory: extend the direction labels with a text model, then check the null again.

Rules decide the direction of only 16.4% of posts, so a fair question is whether the
null result comes from too few labels. This script trains a text model and lets it
decide posts the rules left unknown.

Labels and features come from different places, so the model cannot just relearn the
rules. It learns from posts whose screenshot gave a direction (29 of 31 right in the
50-post hand check) but whose title and body the keyword rules could not read, and it
sees only that title and body. Those posts look like the unknown ones: their text holds
no rule keyword either. The model is TF-IDF of words and word pairs with a class-balanced
logistic regression (train_direction.make_classifiers).

The threshold is fixed before looking at any result: the lowest of 0.6, 0.7, 0.8 and
0.9 at which 5-fold cross-validated precision reaches 80% for both classes. Precision
is measured against screenshot labels, so it is an estimate for posts like the training
ones, not a hand check of the posts the model decides.

Only days before the test year are used, for training and for the posts it decides.
The output is a posts table for build_index.py --posts; nothing in data/interim changes.

Example
-------
    python src/extend_direction.py
    python src/build_index.py --posts data/processed/robustness/posts_text_model.parquet --scopes MARKET \
        --sentiment data/interim/post_sentiment.parquet --out data/processed/robustness/index_text_model.parquet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_direction import BEAR, BULL, UNKNOWN  # noqa: E402
from text_sentiment import post_text  # noqa: E402
from train_direction import make_classifiers  # noqa: E402

TEST_START = pd.Timestamp("2025-11-01")
THRESHOLDS = (0.6, 0.7, 0.8, 0.9)
MIN_PRECISION = 0.80
SOURCE = "text_model"


def log(msg: str) -> None:
    print(msg, flush=True)


def training_posts(posts: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    """Posts before `end` whose screenshot decided the direction while the text rules could not."""
    chosen = (posts["trade_date"] < end) & posts["screenshot_direction"].isin([BULL, BEAR]) & (posts["text_direction"] == UNKNOWN)
    return posts[chosen]


def cross_validated_probabilities(model, texts: list[str], labels: np.ndarray, seed: int, folds: int = 5) -> pd.DataFrame:
    """Out-of-fold probability of each class for every training post."""
    classes = np.array(sorted(set(labels)))
    out = np.zeros((len(texts), len(classes)))
    texts = np.asarray(texts, dtype=object)
    for train, held in StratifiedKFold(folds, shuffle=True, random_state=seed).split(texts, labels):
        fitted = clone(model).fit(list(texts[train]), labels[train])
        out[held] = fitted.predict_proba(list(texts[held]))[:, [list(fitted.classes_).index(c) for c in classes]]
    return pd.DataFrame(out, columns=classes)


def precision_by_threshold(probabilities: pd.DataFrame, labels: np.ndarray, thresholds=THRESHOLDS) -> pd.DataFrame:
    """For each threshold: share of posts decided, and precision of each class among them."""
    best = probabilities.idxmax(axis=1).to_numpy()
    sure = probabilities.max(axis=1).to_numpy()
    rows = []
    for threshold in thresholds:
        decided = sure >= threshold
        row = {"threshold": threshold, "decided_share": float(decided.mean())}
        for label in probabilities.columns:
            called = decided & (best == label)
            row[f"{label}_called"] = int(called.sum())
            row[f"{label}_precision"] = float((labels[called] == label).mean()) if called.any() else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def choose_threshold(table: pd.DataFrame, minimum: float = MIN_PRECISION) -> float | None:
    """The lowest threshold at which every class reaches the precision floor."""
    columns = [c for c in table.columns if c.endswith("_precision")]
    passing = table[(table[columns] >= minimum).all(axis=1)]
    return float(passing["threshold"].min()) if len(passing) else None


def decide_unknown(posts: pd.DataFrame, model, threshold: float, end: pd.Timestamp) -> pd.DataFrame:
    """Let the model decide unknown posts before `end`; every other post keeps its label."""
    table = posts.copy()
    target = (table["direction"] == UNKNOWN) & (table["trade_date"] < end)
    if not target.any():
        return table
    texts = [post_text(t, b) for t, b in zip(table.loc[target, "title"], table.loc[target, "selftext"])]
    probabilities = model.predict_proba(texts)
    best = np.asarray(model.classes_)[probabilities.argmax(axis=1)]
    sure = probabilities.max(axis=1) >= threshold
    where = table.index[target][sure]
    table.loc[where, "direction"] = best[sure]
    table.loc[where, "direction_source"] = SOURCE
    return table


def run(args: argparse.Namespace) -> int:
    end = pd.Timestamp(args.end)
    if end > TEST_START:
        raise SystemExit(f"--end {args.end} reaches into the test year; this exploratory script stops at {TEST_START.date()}.")
    posts = pd.read_parquet(args.posts)
    train = training_posts(posts, end)
    texts = [post_text(t, b) for t, b in zip(train["title"], train["selftext"])]
    labels = train["screenshot_direction"].to_numpy(dtype=object)
    log(f"Training posts: {len(train):,} ({(labels == BULL).sum():,} bull, {(labels == BEAR).sum():,} bear).")

    model = make_classifiers()["logit"]
    probabilities = cross_validated_probabilities(model, texts, labels, args.seed)
    table = precision_by_threshold(probabilities, labels)
    table["bear_roc_auc"] = roc_auc_score(labels == BEAR, probabilities[BEAR])
    log(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    threshold = choose_threshold(table)
    results = Path(args.results)
    results.mkdir(parents=True, exist_ok=True)
    table.assign(chosen=table["threshold"] == threshold).to_csv(results / "text_model_cv.csv", index=False)
    if threshold is None:
        log(f"No threshold reaches {MIN_PRECISION:.0%} precision for both classes; no posts are decided.")
        return 0

    fitted = clone(model).fit(texts, labels)
    extended = decide_unknown(posts, fitted, threshold, end)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    extended.to_parquet(out, index=False)

    pre = extended["trade_date"] < end
    before = posts.loc[pre, "direction"].isin([BULL, BEAR])
    after = extended.loc[pre, "direction"].isin([BULL, BEAR])
    market = extended.loc[pre, "is_market"]
    added = extended.loc[pre & (extended["direction_source"] == SOURCE), "direction"].value_counts()
    coverage = pd.DataFrame([
        {"posts": "all pre-test", "known_before": before.mean(), "known_after": after.mean(), "count": int(pre.sum())},
        {"posts": "market pre-test", "known_before": before[market].mean(), "known_after": after[market].mean(),
         "count": int(market.sum())},
    ]).assign(threshold=threshold, added_bull=int(added.get(BULL, 0)), added_bear=int(added.get(BEAR, 0)))
    coverage.to_csv(results / "text_model_coverage.csv", index=False)
    log(coverage.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    log(f"Threshold {threshold}. Wrote {out}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Exploratory: extend direction labels with a text model trained on screenshot labels.")
    p.add_argument("--posts", default="data/interim/posts_labeled.parquet")
    p.add_argument("--out", default="data/processed/robustness/posts_text_model.parquet")
    p.add_argument("--results", default="results/direction")
    p.add_argument("--end", default="2025-11-01", help="exclusive; may not reach into the test year")
    p.add_argument("--seed", type=int, default=5800)
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
