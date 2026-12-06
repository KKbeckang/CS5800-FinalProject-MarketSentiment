"""Tests for the text-model error analysis (made-up posts, no files)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import text_model_errors as tme  # noqa: E402


def test_subgroup_scores_are_computed_within_each_group():
    bear = np.array([True, False, True, False, True, True])
    score = np.array([0.9, 0.1, 0.2, 0.8, 0.7, 0.6])
    table = tme.subgroup_scores(bear, score, {"first": np.array([1, 1, 0, 0, 0, 0], bool),
                                              "middle": np.array([0, 0, 1, 1, 0, 0], bool),
                                              "only bears": np.array([0, 0, 0, 0, 1, 1], bool)}).set_index("name")
    assert table.loc["first", "roc_auc"] == 1.0 and table.loc["middle", "roc_auc"] == 0.0
    assert np.isnan(table.loc["only bears", "roc_auc"]) and table.loc["only bears", "bear_share"] == 1.0


def test_word_groups_split_by_flair():
    texts = ["SPY crashing hard", "market drilling", "TSLA to the moon", "green day"]
    bear = np.array([True, False, False, False])
    flair = np.array(["gain", "loss", "gain", "loss"])
    table = tme.word_groups(texts, bear, flair).set_index(["words", "flair"])
    assert table.loc[("falling market", "all"), "n"] == 2
    assert table.loc[("falling market", "gain"), "bear_share"] == 1.0
    assert table.loc[("falling market", "loss"), "bear_share"] == 0.0
    assert table.loc[("rising market", "all"), "n"] == 2


def test_with_flair_tags_every_word():
    out = tme.with_flair(["SPY puts"], np.array(["loss"]))[0]
    assert out.startswith("__loss__ SPY puts") and "loss_spy" in out and "loss_puts" in out


def test_the_script_refuses_the_test_year(tmp_path):
    args = tme.build_parser().parse_args(["--end", "2026-11-01", "--results", str(tmp_path)])
    with pytest.raises(SystemExit):
        tme.run(args)
