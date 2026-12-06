"""Tests for the exploratory LASSO path script (simulated data, no files)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import lasso_path as lp  # noqa: E402


def test_one_se_rule_takes_the_strongest_penalty_within_one_standard_error():
    cv = pd.DataFrame({"C": [0.01, 0.1, 1.0, 10.0], "loss": [0.70, 0.62, 0.60, 0.61], "se": [0.01, 0.03, 0.03, 0.03]})
    best, chosen = lp.one_se_choice(cv)
    assert best == 2  # lowest mean loss
    assert chosen == 1  # 0.62 <= 0.60 + 0.03, and 0.70 is not


def test_one_se_rule_never_picks_a_weaker_penalty_than_the_best():
    cv = pd.DataFrame({"C": [0.01, 0.1, 1.0], "loss": [0.50, 0.55, 0.51], "se": [0.05, 0.05, 0.05]})
    best, chosen = lp.one_se_choice(cv)
    assert best == 0 and chosen == 0


def _simulated(n: int = 900, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4))
    y = (rng.random(n) < 1 / (1 + np.exp(-(-1.0 + 2.0 * x[:, 0])))).astype(float)
    return x, y, ["ret_20", "greed_z", "fear_z", "log_posts_z"]


def test_the_real_signal_enters_first_and_noise_enters_late_or_never():
    x, y, columns = _simulated()
    path = lp.coefficient_path(x, y, np.logspace(-3, 1, 12), columns)
    order = lp.entry_order(path)
    assert order.iloc[0]["input"] == "ret_20"
    assert order.set_index("input").loc["greed_z", "block"] == "direction"
    weakest = path[path["C"] == path["C"].min()]
    assert (weakest["coef"].abs() < lp.ZERO).all()  # the strongest penalty keeps only the intercept


def test_cross_validation_keeps_the_signal_and_drops_the_noise():
    x, y, columns = _simulated(seed=1)
    dates = pd.bdate_range("2021-01-04", periods=len(y)).to_numpy()
    grid = np.logspace(-3, 1, 8)
    cv, losses, coefs = lp.cv_curve(x, y, dates, grid, min_train=300, val_size=100, embargo=20)
    best, chosen = lp.one_se_choice(cv)
    assert losses.shape == (cv.loc[0, "folds"], len(grid))
    summary = lp.summarize(lp.coefficient_path(x, y, grid, columns), cv, coefs, columns, best, chosen).set_index("input")
    assert summary.loc["ret_20", "kept_folds_one_se"] == 1.0
    assert summary.loc[["greed_z", "fear_z", "log_posts_z"], "kept_folds_one_se"].max() < 0.5


def test_the_script_refuses_the_test_year(tmp_path):
    args = lp.build_parser().parse_args(["--end", "2026-11-01", "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        lp.run(args)
