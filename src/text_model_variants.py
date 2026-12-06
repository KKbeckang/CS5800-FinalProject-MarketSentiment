#!/usr/bin/env python3
"""Exploratory: does a stronger text representation beat the TF-IDF model of extend_direction.py?

The TF-IDF model reaches a cross-validated ROC-AUC of 0.68 for bearish against bullish,
and its error analysis (text_model_errors.py) suggests the position is not in the text.
This script checks that reading against stronger representations, fixed before the run:

    tfidf_words        the original model (words and word pairs), for reference
    tfidf_words_chars  plus character 2-5-grams, which can read slang and misspellings
    finbert_mean       frozen FinBERT, mean of the last hidden layer, then a logistic regression
    qwen_mean          frozen Qwen2.5-0.5B-Instruct, a general language model trained on web text,
                       mean of the last hidden layer, then a logistic regression
    ensemble           average of the three new models' probabilities

Everything else is the same as extend_direction.py: the 21,624 pre-test posts whose
screenshot gave the direction while the text rules could not, five stratified folds with
the same seed (so the same splits), class-balanced logistic regressions, and the same rule:
the model would decide posts only if a threshold of 0.6, 0.7, 0.8 or 0.9 reached 80%
precision for both classes. Fine-tuning a transformer was not tried; on a CPU it would
take hours, and a frozen encoder with a linear read-out is the usual first check.

Both encoders are read from the local Hugging Face cache only (no download). Embeddings are
cached under data/interim/, which is not committed, because they are derived from post text.

Example
-------
    python src/text_model_variants.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extend_direction as ed  # noqa: E402
from label_direction import BEAR, BULL  # noqa: E402
from text_sentiment import FINBERT_MODEL, post_text  # noqa: E402
from train_direction import make_classifiers  # noqa: E402

QWEN_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ENCODERS = {"finbert_mean": FINBERT_MODEL, "qwen_mean": QWEN_MODEL}
MAX_TOKENS = 128
CLASSES = np.array([BEAR, BULL])


def log(msg: str) -> None:
    print(msg, flush=True)


def words_and_chars():
    """The original word model plus character n-grams, which can read 'poots' as well as 'puts'."""
    words = dict(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\$?\b\w+\b")
    chars = dict(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=200_000)
    return make_pipeline(make_union(TfidfVectorizer(**words), TfidfVectorizer(**chars)),
                         LogisticRegression(C=4.0, class_weight="balanced", max_iter=3000))


def embedding_reader():
    """A linear read-out of frozen embeddings."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))


def mean_pool(hidden: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Average of the token vectors, ignoring padding."""
    weights = mask[..., None].astype(hidden.dtype)
    return (hidden * weights).sum(axis=1) / np.maximum(weights.sum(axis=1), 1.0)


def embed(texts: list[str], model_name: str, batch_size: int = 32, max_tokens: int = MAX_TOKENS) -> np.ndarray:
    """Mean-pooled last hidden layer of a frozen encoder, read from the local cache only."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModel.from_pretrained(model_name, local_files_only=True).eval()
    order = np.argsort([len(t) for t in texts])  # similar lengths in a batch pad less
    out = None
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            chosen = order[start:start + batch_size]
            batch = tokenizer([texts[i] for i in chosen], padding=True, truncation=True, max_length=max_tokens, return_tensors="pt")
            hidden = model(**batch).last_hidden_state.float().numpy()
            pooled = mean_pool(hidden, batch["attention_mask"].numpy())
            if out is None:
                out = np.zeros((len(texts), pooled.shape[1]), dtype=np.float32)
            out[chosen] = pooled
            if (start // batch_size) % 100 == 0:
                log(f"  {model_name}: {start + len(chosen):,} of {len(texts):,}")
    return out


def cached_embeddings(ids: np.ndarray, texts: list[str], name: str, folder: Path,
                      embedder: Callable[[list[str], str], np.ndarray], model_name: str) -> np.ndarray:
    """Embeddings from the cache when it holds exactly these posts in this order, otherwise computed and saved."""
    path = folder / f"text_embeddings_{name}.npz"
    if path.exists():
        saved = np.load(path, allow_pickle=False)
        if np.array_equal(saved["ids"], ids.astype(str)):
            return saved["matrix"]
    matrix = embedder(texts, model_name)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(path, ids=ids.astype(str), matrix=matrix)
    return matrix


def oof_probabilities(model, features, labels: np.ndarray, seed: int, folds: int = 5) -> pd.DataFrame:
    """Out-of-fold probability of each class; the folds depend only on the labels and the seed,
    so they are the same as in extend_direction.cross_validated_probabilities."""
    out = np.zeros((len(labels), len(CLASSES)))
    index = np.arange(len(labels))
    take = (lambda rows: [features[i] for i in rows]) if isinstance(features, list) else (lambda rows: features[rows])
    for train, held in StratifiedKFold(folds, shuffle=True, random_state=seed).split(index, labels):
        fitted = clone(model).fit(take(train), labels[train])
        columns = [list(fitted.classes_).index(c) for c in CLASSES]
        out[held] = fitted.predict_proba(take(held))[:, columns]
    return pd.DataFrame(out, columns=CLASSES)


def paired_auc_difference(truth: np.ndarray, new: np.ndarray, old: np.ndarray, draws: int = 1000, seed: int = 0) -> dict:
    """AUC(new) - AUC(old) on the same posts, with a 95% interval from resampling posts."""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(draws):
        rows = rng.integers(0, len(truth), len(truth))
        if truth[rows].all() or not truth[rows].any():
            continue
        diffs.append(roc_auc_score(truth[rows], new[rows]) - roc_auc_score(truth[rows], old[rows]))
    return {"diff": roc_auc_score(truth, new) - roc_auc_score(truth, old),
            "low": float(np.quantile(diffs, 0.025)), "high": float(np.quantile(diffs, 0.975))}


def summarize(name: str, probabilities: pd.DataFrame, labels: np.ndarray, market: np.ndarray,
              reference: np.ndarray) -> tuple[dict, pd.DataFrame]:
    bear = labels == BEAR
    score = probabilities[BEAR].to_numpy()
    thresholds = ed.precision_by_threshold(probabilities, labels)
    passing = ed.choose_threshold(thresholds)
    top = thresholds.iloc[-1]
    row = {"variant": name, "roc_auc": roc_auc_score(bear, score),
           **{f"vs_tfidf_{k}": v for k, v in paired_auc_difference(bear, score, reference).items()},
           "auc_market_index": roc_auc_score(bear[market], score[market]),
           "auc_single_stock": roc_auc_score(bear[~market], score[~market]),
           "bear_precision_at_0.9": top["bear_precision"], "bear_called_at_0.9": int(top["bear_called"]),
           "passing_threshold": passing}
    return row, thresholds.assign(variant=name)


def run(args: argparse.Namespace) -> int:
    end = pd.Timestamp(args.end)
    if end > ed.TEST_START:
        raise SystemExit(f"--end {args.end} reaches into the test year; this exploratory script stops at {ed.TEST_START.date()}.")
    posts = pd.read_parquet(args.posts)
    train = ed.training_posts(posts, end).reset_index(drop=True)
    texts = [post_text(t, b) for t, b in zip(train["title"], train["selftext"])]
    labels = train["screenshot_direction"].to_numpy(dtype=object)
    market = train["is_market"].to_numpy(dtype=bool)
    ids = train["id"].to_numpy()
    log(f"Training posts: {len(train):,}.")

    probabilities = {}
    log("TF-IDF models ...")
    probabilities["tfidf_words"] = oof_probabilities(make_classifiers()["logit"], texts, labels, args.seed)
    probabilities["tfidf_words_chars"] = oof_probabilities(words_and_chars(), texts, labels, args.seed)
    for name, model_name in ENCODERS.items():
        log(f"{name}: embedding with {model_name} ...")
        matrix = cached_embeddings(ids, texts, name, Path(args.cache), embed, model_name)
        probabilities[name] = oof_probabilities(embedding_reader(), matrix, labels, args.seed)
    new = ["tfidf_words_chars", *ENCODERS]
    probabilities["ensemble"] = sum(probabilities[n] for n in new) / len(new)

    reference = probabilities["tfidf_words"][BEAR].to_numpy()
    rows, tables = zip(*(summarize(n, p, labels, market, reference) for n, p in probabilities.items()))
    summary, thresholds = pd.DataFrame(rows), pd.concat(tables, ignore_index=True)
    out = Path(args.results)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "text_model_variants.csv", index=False)
    thresholds.to_csv(out / "text_model_variants_thresholds.csv", index=False)
    log(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    log(thresholds.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Exploratory: stronger text representations for the direction of a post.")
    p.add_argument("--posts", default="data/interim/posts_labeled.parquet")
    p.add_argument("--results", default="results/direction")
    p.add_argument("--cache", default="data/interim")
    p.add_argument("--end", default="2025-11-01", help="exclusive; may not reach into the test year")
    p.add_argument("--seed", type=int, default=5800)
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
