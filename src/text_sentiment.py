#!/usr/bin/env python3
"""Score each post with generic text sentiment, as a baseline for the direction-aware index.

These scores read the tone of the words and know nothing about the position, which
is the difference the project tests: "SPY puts printed" sounds happy and is a bearish
bet. Screenshot text is left out because it is mostly numbers.

VADER is a word list. FinBERT is a BERT model tuned on financial news, so it is the
harder baseline; its score is P(positive) - P(negative). It was not trained on WSB
slang, so the share of posts it reads as neutral is reported as well.

Example
-------
    python src/text_sentiment.py --finbert

Output
------
    data/interim/post_sentiment.parquet   post id and one column per score (local only)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

REMOVED_BODIES = ("[removed]", "[deleted]")
FINBERT_MODEL = "ProsusAI/finbert"


def log(msg: str) -> None:
    print(msg, flush=True)


def post_text(title: str, body: str) -> str:
    return title if body in REMOVED_BODIES or not body else f"{title}\n{body}"


def vader_scores(texts: list[str]) -> list[float]:
    analyzer = SentimentIntensityAnalyzer()
    return [analyzer.polarity_scores(text)["compound"] for text in texts]


def finbert_probabilities(texts: list[str], model_name: str = FINBERT_MODEL, batch_size: int = 32) -> pd.DataFrame:
    """Probability of each sentiment for each text, in the order given. Long texts are cut at 512 tokens."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
    labels = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]
    probabilities = np.zeros((len(texts), len(labels)))
    order = np.argsort([len(text) for text in texts])  # similar lengths in one batch means less padding
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            chosen = order[start:start + batch_size]
            batch = tokenizer([texts[i] for i in chosen], padding=True, truncation=True, max_length=512, return_tensors="pt")
            probabilities[chosen] = torch.softmax(model(**batch).logits, dim=-1).numpy()
    return pd.DataFrame(probabilities, columns=labels)


def finbert_score(probabilities: pd.DataFrame) -> pd.Series:
    return probabilities["positive"] - probabilities["negative"]


def run(args: argparse.Namespace) -> int:
    posts = pd.read_parquet(args.posts, columns=["id", "title", "selftext", "trade_date"])
    posts = posts[(posts["trade_date"] >= pd.Timestamp(args.start)) & (posts["trade_date"] < pd.Timestamp(args.end))]
    texts = [post_text(t, b) for t, b in zip(posts["title"], posts["selftext"])]
    scores = pd.DataFrame({"id": posts["id"], "vader": vader_scores(texts)})
    log(f"VADER: {(scores['vader'] == 0).mean():.1%} of {len(scores):,} posts score exactly neutral.")
    if args.finbert:
        probabilities = finbert_probabilities(texts, batch_size=args.batch_size)
        scores["finbert"] = finbert_score(probabilities).to_numpy()
        log(f"FinBERT: {(probabilities.idxmax(axis=1) == 'neutral').mean():.1%} of posts read as neutral.")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(out, index=False)
    log(f"Wrote {out}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Score posts with generic text sentiment.")
    p.add_argument("--posts", default="data/interim/posts_labeled.parquet")
    p.add_argument("--out", default="data/interim/post_sentiment.parquet")
    p.add_argument("--finbert", action="store_true", help="also run FinBERT (needs torch and transformers)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--start", default="2019-10-01", help="first trade date")
    p.add_argument("--end", default="2027-01-01", help="last trade date, exclusive")
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
