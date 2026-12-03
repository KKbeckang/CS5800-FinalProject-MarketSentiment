#!/usr/bin/env python3
"""How often the direction the index counts is right, from the author's short hand check.

The check (make_gold_sample.py --check-per-class 25) draws as many posts the rules
called bullish as bearish, and the author labels them without seeing the rules'
answer. This measures precision only: how often a decided direction is right, not
how many posts the rules leave unknown (that share is known from the labeling run).

Reading, written down before any post was labeled:

- Main: the share right among posts the author could judge. "Unclear" (for example,
  a screenshot that no longer loads) is left out, because it says nothing either way.
  "Mixed" and "not a position" count as wrong: the index should not have counted them.
- Strict: "unclear" counted as wrong, as a lower bound.
- Overall: the two classes weighted by how common each is among decided posts before
  the test year, since the check over-represents bearish posts.
- Intervals: Jeffreys for each class; for the weighted overall, draws from each
  class's Beta posterior.

It also measures how often text and screenshot agree where both decide a post. That
needs no hand labels. If both sources erred independently and equally often, their
agreement would imply each one's accuracy; shared errors make that number optimistic.

Example
-------
    python src/score_label_check.py

Output
------
    results/direction/label_check.csv            precision per class and weighted overall
    results/direction/label_check_by_source.csv  right and wrong by where the direction came from
    results/direction/cross_source.csv           text and screenshot agreement
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

DECIDED = ("bull", "bear")
UNCLEAR = "unclear"


def log(msg: str) -> None:
    print(msg, flush=True)


def jeffreys(right: int, n: int, level: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    tail = (1 - level) / 2
    low = 0.0 if right == 0 else float(beta.ppf(tail, right + 0.5, n - right + 0.5))
    high = 1.0 if right == n else float(beta.ppf(1 - tail, right + 0.5, n - right + 0.5))
    return low, high


def weighted_interval(counts: dict[str, tuple[int, int]], weights: dict[str, float], draws: int = 100_000,
                      seed: int = 5800, level: float = 0.95) -> tuple[float, float]:
    """Interval for a weighted sum of proportions, from each class's Jeffreys posterior."""
    rng = np.random.default_rng(seed)
    total = np.zeros(draws)
    for name, (right, n) in counts.items():
        total += weights[name] * rng.beta(right + 0.5, n - right + 0.5, draws)
    tail = (1 - level) / 2
    return float(np.quantile(total, tail)), float(np.quantile(total, 1 - tail))


def precision_table(check: pd.DataFrame, weights: dict[str, float], seed: int = 5800) -> pd.DataFrame:
    """One row per class and a weighted overall row; `check` holds the rules' direction and the hand label."""
    rows, main, strict = [], {}, {}
    for name in DECIDED:
        group = check[check["direction"] == name]
        judged = group[group["label"] != UNCLEAR]
        right = int((judged["label"] == name).sum())
        main[name], strict[name] = (right, len(judged)), (right, len(group))
        rows.append({"class": name, "weight": weights[name], "labeled": len(group), "judged": len(judged),
                     "right": right, "precision": right / len(judged) if len(judged) else np.nan,
                     "low": jeffreys(right, len(judged))[0], "high": jeffreys(right, len(judged))[1],
                     "strict_precision": right / len(group) if len(group) else np.nan,
                     "strict_low": jeffreys(right, len(group))[0], "strict_high": jeffreys(right, len(group))[1]})
    table = pd.DataFrame(rows)
    low, high = weighted_interval(main, weights, seed=seed)
    strict_low, strict_high = weighted_interval(strict, weights, seed=seed)
    overall = {"class": "weighted", "weight": 1.0, "labeled": int(table["labeled"].sum()),
               "judged": int(table["judged"].sum()), "right": int(table["right"].sum()),
               "precision": float((table["weight"] * table["precision"]).sum()), "low": low, "high": high,
               "strict_precision": float((table["weight"] * table["strict_precision"]).sum()),
               "strict_low": strict_low, "strict_high": strict_high}
    return pd.concat([table, pd.DataFrame([overall])], ignore_index=True)


def cross_source(posts: pd.DataFrame) -> dict:
    """Agreement where both the text and the screenshot decide a direction."""
    both = posts[posts["text_direction"].isin(DECIDED) & posts["screenshot_direction"].isin(DECIDED)]
    agree = float((both["text_direction"] == both["screenshot_direction"]).mean()) if len(both) else np.nan
    # agreement = a^2 + (1 - a)^2 when both are right with probability a, independently
    implied = (1 + np.sqrt(max(2 * agree - 1, 0))) / 2 if len(both) else np.nan
    return {"posts_with_both": len(both), "agree": agree, "implied_accuracy_if_independent": implied}


def run(args: argparse.Namespace) -> int:
    posts = pd.read_parquet(args.posts, columns=["id", "trade_date", "direction", "text_direction", "screenshot_direction"])
    posts = posts[posts["trade_date"] < pd.Timestamp(args.end)]
    decided = posts["direction"].value_counts().reindex(DECIDED, fill_value=0)
    weights = (decided / decided.sum()).to_dict()

    labels = pd.read_csv(args.labels, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    sample = pd.read_csv(args.sample, dtype={"id": str})
    check = sample.merge(labels[["id", "label"]], on="id")
    if len(check) < len(sample):
        log(f"{len(sample) - len(check)} of {len(sample)} posts in the check are not labeled yet.")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table = precision_table(check, weights, args.seed)
    table.to_csv(out / "label_check.csv", index=False)
    by_source = (check.assign(right=check["label"] == check["direction"], unclear=check["label"] == UNCLEAR)
                 .groupby(["direction", "direction_source"])
                 .agg(labeled=("id", "size"), right=("right", "sum"), unclear=("unclear", "sum")).reset_index())
    by_source.to_csv(out / "label_check_by_source.csv", index=False)
    agreement = pd.DataFrame([cross_source(posts)])
    agreement.to_csv(out / "cross_source.csv", index=False)

    log(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    log("\nBy where the direction came from:\n" + by_source.to_string(index=False))
    log("\nHand labels on the check:\n" + check["label"].value_counts().to_string())
    log("\nText against screenshot:\n" + agreement.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    log(f"\nWrote {out}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Score the rules' direction against the author's short hand check.")
    p.add_argument("--labels", default="data/interim/gold_check_labels.csv", help="exported from gold_check.html")
    p.add_argument("--sample", default="data/interim/gold_check_sample.csv", help="written by make_gold_sample.py")
    p.add_argument("--posts", default="data/interim/posts_labeled.parquet")
    p.add_argument("--end", default="2025-11-01", help="class weights come from decided posts before this date")
    p.add_argument("--out", default="results/direction")
    p.add_argument("--seed", type=int, default=5800)
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
