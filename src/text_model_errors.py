#!/usr/bin/env python3
"""Exploratory: why the text model of extend_direction.py reaches only ROC-AUC 0.68.

The model learns the direction of a post from its title and body, with labels read from
its screenshot, on posts whose text holds no rule keyword. This script asks what it
learned instead, using the same posts, folds and seed:

- out-of-fold ROC-AUC within subgroups (flair, title only or with a body, ticker found,
  market or single stock, short or long title);
- one-variable baselines: is the post about the market index, and is it a Loss post;
- a model that also reads the flair, by pairing every word with the outcome, since the
  same word ("crash") can come from a winning bear or a losing bull;
- how often posts that describe a falling or a rising market hold a bearish position,
  split by flair;
- the strongest features of the model fit on all training posts.

Only days before the test year are used. Outputs go to results/direction/text_model_*.csv;
the features table holds single words and word pairs, never whole titles.

Example
-------
    python src/text_model_errors.py
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extend_direction as ed  # noqa: E402
from label_direction import BEAR  # noqa: E402
from text_sentiment import REMOVED_BODIES, post_text  # noqa: E402
from train_direction import make_classifiers  # noqa: E402

# Words that describe the market moving, not the trader's position; fixed before the run.
FALLING = re.compile(r"\b(crash\w*|drill\w*|red|recession|dump\w*|tank\w*|bleed\w*|plunge\w*|collapse\w*|fall\w*|drop\w*)\b", re.I)
RISING = re.compile(r"\b(moon\w*|rocket\w*|rally\w*|green|squeeze\w*|rip\w*|ath|soar\w*|pump\w*|run\w*)\b|\U0001F680", re.I)
SHORT_TITLE = 6  # words; the median title length


def log(msg: str) -> None:
    print(msg, flush=True)


def subgroup_scores(bear: np.ndarray, score: np.ndarray, groups: dict[str, np.ndarray]) -> pd.DataFrame:
    """Size, bearish share and ROC-AUC of `score` within each subgroup."""
    rows = []
    for name, mask in groups.items():
        mask = np.asarray(mask, dtype=bool)
        both = mask.any() and 0 < bear[mask].mean() < 1
        rows.append({"kind": "subgroup", "name": name, "n": int(mask.sum()), "bear_share": float(bear[mask].mean()),
                     "roc_auc": float(roc_auc_score(bear[mask], score[mask])) if both else np.nan})
    return pd.DataFrame(rows)


def word_groups(texts: list[str], bear: np.ndarray, flair: np.ndarray) -> pd.DataFrame:
    """Bearish share of posts that describe a falling or a rising market, by flair."""
    rows = []
    for name, pattern in [("falling market", FALLING), ("rising market", RISING)]:
        hit = np.array([bool(pattern.search(t)) for t in texts])
        for outcome in ["all", "gain", "loss"]:
            mask = hit if outcome == "all" else hit & (flair == outcome)
            rows.append({"words": name, "flair": outcome, "n": int(mask.sum()),
                         "bear_share": float(bear[mask].mean()) if mask.any() else np.nan})
    return pd.DataFrame(rows)


def with_flair(texts: list[str], flair: np.ndarray) -> list[str]:
    """Each text plus a flair token and a copy of every word tagged with the flair."""
    return [f"__{f}__ {t} " + " ".join(f"{f}_{w}" for w in re.findall(r"\w+", t.lower())) for t, f in zip(texts, flair)]


def top_features(fitted, k: int = 15) -> pd.DataFrame:
    """The k words or word pairs that push hardest toward each class."""
    vectorizer, logit = fitted.steps[0][1], fitted.steps[-1][1]
    names = np.asarray(vectorizer.get_feature_names_out())
    toward_bear = logit.coef_[0] if logit.classes_[1] == BEAR else -logit.coef_[0]
    order = np.argsort(toward_bear)
    rows = [{"toward": BEAR, "rank": i + 1, "feature": names[j], "coef": float(toward_bear[j])} for i, j in enumerate(order[::-1][:k])]
    rows += [{"toward": "bull", "rank": i + 1, "feature": names[j], "coef": float(toward_bear[j])} for i, j in enumerate(order[:k])]
    return pd.DataFrame(rows)


def run(args: argparse.Namespace) -> int:
    end = pd.Timestamp(args.end)
    if end > ed.TEST_START:
        raise SystemExit(f"--end {args.end} reaches into the test year; this exploratory script stops at {ed.TEST_START.date()}.")
    posts = pd.read_parquet(args.posts)
    train = ed.training_posts(posts, end).reset_index(drop=True)
    texts = [post_text(t, b) for t, b in zip(train["title"], train["selftext"])]
    labels = train["screenshot_direction"].to_numpy(dtype=object)
    bear = labels == BEAR
    flair = train["flair"].str.lower().to_numpy()
    market = train["is_market"].to_numpy(dtype=bool)
    body = np.array([bool(b) and b not in REMOVED_BODIES for b in train["selftext"]])
    ticker = train["tickers"].apply(lambda x: x is not None and len(x) > 0).to_numpy()
    short = (train["title"].str.split().str.len() <= SHORT_TITLE).to_numpy()
    log(f"Training posts: {len(train):,}, bearish {bear.mean():.1%}, title only {(~body).mean():.1%}, ticker found {ticker.mean():.1%}.")

    model = make_classifiers()["logit"]
    score = ed.cross_validated_probabilities(model, texts, labels, args.seed)[BEAR].to_numpy()
    flair_score = ed.cross_validated_probabilities(model, with_flair(texts, flair), labels, args.seed)[BEAR].to_numpy()
    table = pd.concat([
        subgroup_scores(bear, score, {
            "all": np.ones(len(train), bool), "gain flair": flair == "gain", "loss flair": flair == "loss",
            "title only": ~body, "with body": body, "ticker found": ticker, "no ticker": ~ticker,
            "market index": market, "single stock": ~market,
            f"title <= {SHORT_TITLE} words": short, f"title > {SHORT_TITLE} words": ~short}),
        pd.DataFrame([
            {"kind": "baseline", "name": "is market index", "n": len(train), "bear_share": bear.mean(),
             "roc_auc": roc_auc_score(bear, market.astype(float))},
            {"kind": "baseline", "name": "is loss flair", "n": len(train), "bear_share": bear.mean(),
             "roc_auc": roc_auc_score(bear, (flair == "loss").astype(float))},
            {"kind": "variant", "name": "text with flair x word", "n": len(train), "bear_share": bear.mean(),
             "roc_auc": roc_auc_score(bear, flair_score)},
        ]),
    ], ignore_index=True)
    words = word_groups(texts, bear, flair)
    features = top_features(clone(model).fit(texts, labels))

    out = Path(args.results)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "text_model_errors.csv", index=False)
    words.to_csv(out / "text_model_words.csv", index=False)
    features.to_csv(out / "text_model_features.csv", index=False)
    log(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    log(words.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    log(f"Wrote {out / 'text_model_errors.csv'}, text_model_words.csv and text_model_features.csv.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Exploratory: where the screenshot-trained text model fails.")
    p.add_argument("--posts", default="data/interim/posts_labeled.parquet")
    p.add_argument("--results", default="results/direction")
    p.add_argument("--end", default="2025-11-01", help="exclusive; may not reach into the test year")
    p.add_argument("--seed", type=int, default=5800)
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
