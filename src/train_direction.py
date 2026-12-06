#!/usr/bin/env python3
"""Learn position direction from the hand labels, to decide posts the rules could not.

This is the third labeling layer. A TF-IDF logistic regression and a linear SVM read
each post's title, body, and screenshot text. The rules and screenshots stay first;
the model only fills in posts they left unknown, and only when it is confident.

Scores come from cross-validation and count only the purely random half of the gold
set, because the other half was chosen to over-represent rare posts. The final model
then trains on all the gold posts, none of which come from the test year.

The hand labels also give the ticker accuracy the project requires (at least 90%).

Example
-------
    python src/train_direction.py --ocr data/interim/ocr_text.jsonl

Output
------
    data/interim/posts_final.parquet     labeled posts with the model's decisions added (local only)
    results/direction/gold_scores.csv    precision, recall, and F1 for each layer and class
    results/direction/ticker_scores.csv  ticker accuracy against the hand labels
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from label_direction import BEAR, BULL, UNKNOWN, load_ocr
from text_sentiment import post_text

OTHER = "other"
DECIDED = [BULL, BEAR]
CLASSES = DECIDED + [OTHER]
FOLDS = 5


def log(msg: str) -> None:
    print(msg, flush=True)


def model_text(title: str, body: str, ocr_text: str) -> str:
    return f"{post_text(title, body)}\n{ocr_text}" if ocr_text else post_text(title, body)


def gold_target(label: str) -> str:
    """Mixed, unclear, and not-a-position posts all mean the index should not count a direction."""
    return label if label in DECIDED else OTHER


def make_classifiers() -> dict:
    words = dict(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\$?\b\w+\b")
    return {
        "logit": make_pipeline(TfidfVectorizer(**words), LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000)),
        "svm": make_pipeline(TfidfVectorizer(**words), LinearSVC(C=0.5, class_weight="balanced")),
    }


def cross_validated(model, texts: list[str], targets: np.ndarray, seed: int) -> np.ndarray:
    """A prediction for every gold post, each from a model that did not see it."""
    predictions = np.empty(len(texts), dtype=object)
    folds = min(FOLDS, int(pd.Series(targets).value_counts().min()))
    for train, test in StratifiedKFold(folds, shuffle=True, random_state=seed).split(texts, targets):
        fitted = clone(model).fit([texts[i] for i in train], targets[train])
        predictions[test] = fitted.predict([texts[i] for i in test])
    return predictions


def layer_scores(name: str, truth: pd.Series, predicted: pd.Series) -> list[dict]:
    """Precision, recall, and F1 for bullish and bearish, as if the layer's direction were final."""
    guess = predicted.where(predicted.isin(DECIDED), OTHER).astype(str)
    precision, recall, f1, support = precision_recall_fscore_support(truth, guess, labels=DECIDED, zero_division=0)
    rows = [{"layer": name, "class": c, "precision": p, "recall": r, "f1": f, "n_true": int(s)}
            for c, p, r, f, s in zip(DECIDED, precision, recall, f1, support)]
    rows.append({"layer": name, "class": "share decided", "precision": np.nan, "recall": np.nan,
                 "f1": np.nan, "n_true": int(guess.isin(DECIDED).sum())})
    return rows


def ticker_scores(gold_tickers: pd.Series, found_tickers: pd.Series) -> dict:
    """Agreement with hand-written tickers. Posts where neither side names one say nothing, so they are left out."""
    exact, true_positive, n_found, n_true, compared = 0, 0, 0, 0, 0
    for gold, found in zip(gold_tickers, found_tickers):
        truth, seen = set(str(gold).split()), set(found)
        if not truth and not seen:
            continue
        compared += 1
        exact += truth == seen
        true_positive += len(truth & seen)
        n_found += len(seen)
        n_true += len(truth)
    return {"posts_compared": compared, "exactly_right": exact / max(compared, 1),
            "precision": true_positive / max(n_found, 1), "recall": true_positive / max(n_true, 1)}


def fill_unknown(posts: pd.DataFrame, model, texts: list[str], min_probability: float) -> pd.DataFrame:
    """Let the model decide only posts the earlier layers left unknown."""
    table = posts.copy()
    unknown = (table["direction"] == UNKNOWN).to_numpy()
    if not unknown.any():
        return table
    chosen = [text for text, flag in zip(texts, unknown) if flag]
    probabilities = model.predict_proba(chosen)
    classes = np.asarray(model.classes_)
    best = classes[probabilities.argmax(axis=1)]
    sure = probabilities.max(axis=1) >= min_probability
    decided = np.array([label in DECIDED for label in best]) & sure
    directions, sources = table["direction"].to_numpy(dtype=object), table["direction_source"].to_numpy(dtype=object)
    where = np.flatnonzero(unknown)[decided]
    directions[where], sources[where] = best[decided], "model"
    table["direction"], table["direction_source"] = directions, sources
    return table


def load_gold(args: argparse.Namespace, posts: pd.DataFrame) -> pd.DataFrame:
    labels = pd.read_csv(args.gold, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    parts = pd.read_csv(args.sample, dtype=str)[["id", "part"]]
    gold = labels.merge(parts, on="id").merge(posts, on="id")
    gold = gold[gold["trade_date"] < pd.Timestamp(args.end)].reset_index(drop=True)
    gold["target"] = gold["label"].map(gold_target)
    return gold


def run(args: argparse.Namespace) -> int:
    posts = pd.read_parquet(args.posts)
    ocr = load_ocr(args.ocr)[["id", "ocr_text"]] if args.ocr else pd.DataFrame({"id": [], "ocr_text": []})
    texts_by_id = dict(zip(ocr["id"], ocr["ocr_text"]))
    posts["model_text"] = [model_text(t, b, texts_by_id.get(i, "")) for i, t, b in zip(posts["id"], posts["title"], posts["selftext"])]

    gold = load_gold(args, posts)
    log(f"{len(gold)} hand labels: " + ", ".join(f"{k} {v}" for k, v in gold["label"].value_counts().items()))
    texts, targets = gold["model_text"].tolist(), gold["target"].to_numpy(dtype=object)
    honest = gold["part"] == "random"

    rows = layer_scores("rules and screenshots", gold.loc[honest, "target"], gold.loc[honest, "direction"])
    classifiers = make_classifiers()
    for name, model in classifiers.items():
        predicted = pd.Series(cross_validated(model, texts, targets, args.seed), index=gold.index)
        rows += layer_scores(f"{name} alone", gold.loc[honest, "target"], predicted[honest])
        combined = gold["direction"].where(gold["direction"].isin(DECIDED), predicted)
        rows += layer_scores(f"rules, screenshots, then {name}", gold.loc[honest, "target"], combined[honest])
    scores = pd.DataFrame(rows)

    results = Path(args.results)
    results.mkdir(parents=True, exist_ok=True)
    scores.to_csv(results / "gold_scores.csv", index=False)
    log(scores.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    has_position = honest & (gold["label"] != "none")
    tickers = ticker_scores(gold.loc[has_position, "tickers_x"], gold.loc[has_position, "tickers_y"])
    pd.DataFrame([tickers]).to_csv(results / "ticker_scores.csv", index=False)
    log("Tickers on the random part: " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in tickers.items()))

    final_model = clone(classifiers["logit"]).fit(texts, targets)
    table = fill_unknown(posts, final_model, posts["model_text"].tolist(), args.min_probability).drop(columns="model_text")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    log(f"Decided: {table['direction'].isin(DECIDED).mean():.1%} of posts; by source "
        + ", ".join(f"{k} {v:,}" for k, v in table["direction_source"].value_counts().items() if k != "none") + f". Wrote {out}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Learn position direction from the hand labels.")
    p.add_argument("--posts", default="data/interim/posts_labeled.parquet")
    p.add_argument("--ocr", help="text read by ocr_posts.py")
    p.add_argument("--gold", default="data/interim/gold_labels.csv", help="exported from the labeling page")
    p.add_argument("--sample", default="data/interim/gold_sample.csv", help="written by make_gold_sample.py")
    p.add_argument("--out", default="data/interim/posts_final.parquet")
    p.add_argument("--results", default="results/direction")
    p.add_argument("--min-probability", type=float, default=0.7, help="how sure the model must be to decide a post")
    p.add_argument("--end", default="2025-11-01", help="gold posts from this date on are ignored")
    p.add_argument("--seed", type=int, default=5800)
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
