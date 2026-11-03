"""Tests for src/train_direction.py on synthetic posts with a known direction.

Run from the repository root:
    python -m pytest -q tests
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import train_direction as td  # noqa: E402

N = 300


def _posts() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    kinds = rng.choice(["bull", "bear", "unclear"], size=N)
    # Slang the rules do not know, so that only a trained model can tell these apart.
    words = {"bull": "moon rocket tendies diamond hands", "bear": "crash drill rope doom collapse", "unclear": "wow nice today wife boyfriend"}
    titles = [f"{' '.join(rng.permutation(words[k].split())[:3])} post {i}" for i, k in enumerate(kinds)]
    return pd.DataFrame({
        "id": [f"p{i}" for i in range(N)], "title": titles, "selftext": [""] * N, "truth": kinds,
        "direction": ["unknown"] * N, "direction_source": ["none"] * N, "tickers": [["TSLA"]] * N,
        "trade_date": pd.Timestamp("2024-01-02"),
    })


def _gold(posts: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"id": posts["id"], "label": posts["truth"], "tickers": ["TSLA"] * N,
                         "part": ["random" if i % 2 else "spread" for i in range(N)]})


def _cli(tmp_path: Path, posts: pd.DataFrame, gold: pd.DataFrame, **options):
    posts_path, gold_path, sample_path = tmp_path / "posts.parquet", tmp_path / "gold.csv", tmp_path / "sample.csv"
    posts.drop(columns="truth").to_parquet(posts_path, index=False)
    gold[["id", "label", "tickers"]].assign(note="").to_csv(gold_path, index=False)
    gold[["id", "part"]].to_csv(sample_path, index=False)
    return td.build_parser().parse_args([
        "--posts", str(posts_path), "--gold", str(gold_path), "--sample", str(sample_path),
        "--out", str(tmp_path / "final.parquet"), "--results", str(tmp_path / "results"),
        *[str(item) for pair in options.items() for item in pair],
    ])


def test_gold_labels_map_to_three_targets():
    assert [td.gold_target(x) for x in ["bull", "bear", "mixed", "unclear", "none"]] == ["bull", "bear", "other", "other", "other"]


def test_classifier_learns_slang_and_scores_are_cross_validated():
    posts = _posts()
    targets = posts["truth"].map(td.gold_target).to_numpy(dtype=object)
    for name, model in td.make_classifiers().items():
        predicted = td.cross_validated(model, posts["title"].tolist(), targets, seed=1)
        assert (predicted == targets).mean() > 0.9, name


def test_scores_count_undecided_guesses_as_other():
    truth = pd.Series(["bull", "bull", "bear", "other"])
    guess = pd.Series(["bull", "unknown", "bull", "unknown"])
    rows = {r["class"]: r for r in td.layer_scores("x", truth, guess)}
    assert rows["bull"]["precision"] == 0.5 and rows["bull"]["recall"] == 0.5
    assert rows["bear"]["recall"] == 0.0 and rows["share decided"]["n_true"] == 2


def test_ticker_scores():
    gold = pd.Series(["TSLA", "SPY QQQ", "", "NVDA"])
    found = pd.Series([["TSLA"], ["SPY"], [], ["AMD"]])
    scores = td.ticker_scores(gold, found)
    assert scores["posts_compared"] == 3  # the post where neither side names a ticker is left out
    assert abs(scores["exactly_right"] - 1 / 3) < 1e-9
    assert abs(scores["precision"] - 2 / 3) < 1e-9 and abs(scores["recall"] - 2 / 4) < 1e-9


def test_model_only_fills_unknown_posts_and_only_when_sure():
    class Fake:
        classes_ = np.array(["bear", "bull", "other"])

        def predict_proba(self, texts):
            table = {"sure bull": [0.1, 0.8, 0.1], "unsure bull": [0.3, 0.4, 0.3], "sure other": [0.1, 0.1, 0.8]}
            return np.array([table[t] for t in texts])

    posts = pd.DataFrame({"id": list("abcd"), "direction": ["bear", "unknown", "unknown", "unknown"],
                          "direction_source": ["ocr", "none", "none", "none"]})
    table = td.fill_unknown(posts, Fake(), ["ignored", "sure bull", "unsure bull", "sure other"], 0.7).set_index("id")
    assert table.loc["a", "direction"] == "bear" and table.loc["a", "direction_source"] == "ocr"
    assert table.loc["b", "direction"] == "bull" and table.loc["b", "direction_source"] == "model"
    assert table.loc["c", "direction"] == "unknown" and table.loc["d", "direction"] == "unknown"


def test_end_to_end_reports_on_the_random_part_and_ignores_test_year(tmp_path):
    posts, gold = _posts(), None
    posts.loc[posts.index[:20], "trade_date"] = pd.Timestamp("2026-01-05")  # the test year
    gold = _gold(posts)
    args = _cli(tmp_path, posts, gold)
    assert td.run(args) == 0

    scores = pd.read_csv(tmp_path / "results" / "gold_scores.csv")
    logit = scores[(scores["layer"] == "logit alone") & scores["class"].isin(["bull", "bear"])]
    assert (logit["f1"] > 0.85).all()
    rules = scores[(scores["layer"] == "rules and screenshots") & (scores["class"] == "bull")].iloc[0]
    assert rules["f1"] == 0  # all posts were unknown to the rules
    assert logit["n_true"].sum() < N / 2  # only the random half is scored

    tickers = pd.read_csv(tmp_path / "results" / "ticker_scores.csv").iloc[0]
    assert tickers["exactly_right"] == 1.0

    final = pd.read_parquet(tmp_path / "final.parquet")
    assert "model_text" not in final.columns and (final["direction_source"] == "model").any()
    assert not (final["direction"] == final["direction"].iloc[0]).all()
