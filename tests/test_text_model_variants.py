"""Tests for the stronger-text-model comparison (made-up posts; no encoder is loaded)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import extend_direction as ed  # noqa: E402
import text_model_variants as tmv  # noqa: E402
from train_direction import make_classifiers  # noqa: E402


def _posts(n: int = 60, seed: int = 0) -> tuple[list[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = np.where(rng.random(n) < 0.3, "bear", "bull").astype(object)
    words = {"bear": ["drill", "rip", "red"], "bull": ["moon", "green", "hold"]}
    texts = [f"{rng.choice(words[y])} {rng.choice(['spy', 'tsla', 'gme'])} day {i}" for i, y in enumerate(labels)]
    return texts, labels


def test_mean_pool_ignores_padding():
    hidden = np.array([[[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]]])
    mask = np.array([[1, 1, 0]])
    np.testing.assert_allclose(tmv.mean_pool(hidden, mask), [[2.0, 3.0]])


def test_folds_and_scores_match_the_original_text_model():
    texts, labels = _posts()
    model = make_classifiers()["logit"]
    new = tmv.oof_probabilities(model, texts, labels, seed=5800)
    old = ed.cross_validated_probabilities(model, texts, labels, seed=5800)
    np.testing.assert_allclose(new[["bear", "bull"]].to_numpy(), old[["bear", "bull"]].to_numpy())


def test_out_of_fold_probabilities_work_on_dense_features():
    texts, labels = _posts()
    features = np.c_[labels == "bear", np.random.default_rng(1).normal(size=len(labels))].astype(float)
    probabilities = tmv.oof_probabilities(tmv.embedding_reader(), features, labels, seed=0)
    assert probabilities.shape == (len(labels), 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert (probabilities["bear"].to_numpy()[labels == "bear"] > 0.5).all()


def test_paired_auc_difference_is_zero_for_the_same_scores_and_positive_for_better_ones():
    rng = np.random.default_rng(2)
    truth = rng.random(400) < 0.3
    noisy = truth + rng.normal(scale=2.0, size=400)
    same = tmv.paired_auc_difference(truth, noisy, noisy, draws=50)
    assert same["diff"] == 0 and same["low"] == 0 and same["high"] == 0
    better = tmv.paired_auc_difference(truth, truth + rng.normal(scale=0.3, size=400), noisy, draws=200)
    assert better["low"] > 0


def test_embeddings_are_cached_for_the_same_posts_only(tmp_path):
    calls = []

    def fake(texts, model_name):
        calls.append(len(texts))
        return np.ones((len(texts), 3), dtype=np.float32) * len(calls)

    ids = np.array(["a", "b"])
    first = tmv.cached_embeddings(ids, ["x", "y"], "fake", tmp_path, fake, "m")
    again = tmv.cached_embeddings(ids, ["x", "y"], "fake", tmp_path, fake, "m")
    other = tmv.cached_embeddings(np.array(["a", "c"]), ["x", "z"], "fake", tmp_path, fake, "m")
    assert calls == [2, 2]
    np.testing.assert_array_equal(first, again)
    assert other[0, 0] == 2


def test_the_script_refuses_the_test_year(tmp_path):
    args = tmv.build_parser().parse_args(["--end", "2026-11-01", "--results", str(tmp_path)])
    with pytest.raises(SystemExit):
        tmv.run(args)
