#!/usr/bin/env python3
"""Exploratory: which inputs does a LASSO keep, and in what order do they enter?

The main models used fixed penalties. This script picks the L1 penalty of a logistic
model the way the course does (Lectures 2 to 4): cross-validation with the one-standard-
error rule, where the folds are the same walk-forward blocks as train_models.py (expanding
windows, a 20-day embargo). The loss is the binary cross-entropy on each validation
block, so every block counts even when it holds no events.

The inputs are the price features and every Reddit block of the ablation: tone
(FinBERT, VADER), attention (post volume), the naive Gain share, and direction (greed,
fear, coverage). Three readings:

    cv        mean validation loss and its standard error for each penalty
    path      coefficients on all pre-test days as the penalty is relaxed: which inputs
              enter first, and does any Reddit input come in before price?
    summary   per input: where it enters, its coefficient at the chosen penalties, and the
              share of walk-forward folds in which the LASSO keeps it

The intercept is not penalized (saga solver), so the strongest penalty is the base rate
alone. If the one-SE rule lands there, no input beats the base rate out of sample.

Added on Dec 5, after the main results, to use the course's model-selection method. It
is exploratory and reads only days before the test year.

Example
-------
    python src/lasso_path.py

Output
------
    results/lasso/MARKET_<target>_cv.csv        validation loss, its standard error and out-of-fold AUC per penalty
    results/lasso/MARKET_<target>_path.csv      coefficient of every input at every penalty, fit on all pre-test days
    results/lasso/MARKET_<target>_summary.csv   entry order, coefficients at the two chosen penalties, share of folds kept
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_models as tm  # noqa: E402
from ablation import BLOCKS, ablation_sets  # noqa: E402

TEST_START = pd.Timestamp("2025-11-01")
ZERO = 1e-8


def log(msg: str) -> None:
    print(msg, flush=True)


def block_of(column: str) -> str:
    return next((name for name, columns in BLOCKS.items() if column in columns), "price")


def lasso(c: float, seed: int = 5800):
    """L1 logistic regression on standardized inputs; saga leaves the intercept unpenalized."""
    model = LogisticRegression(C=c, l1_ratio=1.0, solver="saga", max_iter=5000, tol=1e-4, random_state=seed)
    return make_pipeline(StandardScaler(), model)


def fit(c: float, x: np.ndarray, y: np.ndarray, seed: int = 5800):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return lasso(c, seed).fit(x, y)


def cv_curve(x: np.ndarray, y: np.ndarray, dates: np.ndarray, grid: np.ndarray, min_train: int, val_size: int,
             embargo: int, seed: int = 5800) -> tuple[pd.DataFrame, np.ndarray, list[np.ndarray]]:
    """Validation loss per fold and penalty, pooled out-of-fold scores, and the coefficients of every fold."""
    folds = [(train, val) for train, val in tm.date_splits(dates, min_train, val_size, embargo)
             if np.unique(y[train]).size == 2]
    losses = np.full((len(folds), len(grid)), np.nan)
    scores = np.full((len(grid), len(y)), np.nan)
    coefs = [np.zeros((len(folds), x.shape[1])) for _ in grid]
    for f, (train, val) in enumerate(folds):
        for g, c in enumerate(grid):
            model = fit(c, x[train], y[train], seed)
            p = model.predict_proba(x[val])[:, 1]
            losses[f, g] = log_loss(y[val], p, labels=[0, 1])
            scores[g, val] = p
            coefs[g][f] = model[-1].coef_[0]
    rows = []
    for g, c in enumerate(grid):
        seen = np.isfinite(scores[g])
        auc = roc_auc_score(y[seen], scores[g, seen]) if np.unique(y[seen]).size == 2 else np.nan
        rows.append({"C": c, "loss": losses[:, g].mean(), "se": losses[:, g].std(ddof=1) / np.sqrt(len(folds)),
                     "folds": len(folds), "oof_auc": auc, "mean_inputs": float((np.abs(coefs[g]) > ZERO).sum(1).mean())})
    return pd.DataFrame(rows), losses, coefs


def one_se_choice(cv: pd.DataFrame) -> tuple[int, int]:
    """Rows of the lowest mean loss and of the strongest penalty within one standard error of it."""
    best = int(cv["loss"].idxmin())
    limit = cv.loc[best, "loss"] + cv.loc[best, "se"]
    within = cv.index[(cv["loss"] <= limit) & (cv["C"] <= cv.loc[best, "C"])]
    return best, int(within.min())


def coefficient_path(x: np.ndarray, y: np.ndarray, grid: np.ndarray, columns: list[str], seed: int = 5800) -> pd.DataFrame:
    """Coefficients on standardized inputs, fit on all rows, for each penalty."""
    rows = []
    for c in grid:
        coef = fit(c, x, y, seed)[-1].coef_[0]
        rows.extend({"C": c, "input": name, "block": block_of(name), "coef": value} for name, value in zip(columns, coef))
    return pd.DataFrame(rows)


def entry_order(path: pd.DataFrame) -> pd.DataFrame:
    """For each input, the smallest C at which it is nonzero; inputs that never enter get NaN."""
    nonzero = path[path["coef"].abs() > ZERO]
    first = nonzero.groupby("input")["C"].min()
    table = path[["input", "block"]].drop_duplicates().set_index("input")
    table["entry_C"] = first.reindex(table.index)
    table = table.sort_values("entry_C", na_position="last")
    table["entry_rank"] = table["entry_C"].rank(method="min")
    return table.reset_index()


def summarize(path: pd.DataFrame, cv: pd.DataFrame, coefs: list[np.ndarray], columns: list[str], best: int,
              chosen: int) -> pd.DataFrame:
    table = entry_order(path)
    at = path.pivot(index="input", columns="C", values="coef")
    table["coef_one_se"] = table["input"].map(at[cv.loc[chosen, "C"]])
    table["coef_min_loss"] = table["input"].map(at[cv.loc[best, "C"]])
    kept = lambda g: pd.Series((np.abs(coefs[g]) > ZERO).mean(0), index=columns)  # noqa: E731
    table["kept_folds_one_se"] = table["input"].map(kept(chosen))
    table["kept_folds_min_loss"] = table["input"].map(kept(best))
    return table


def run(args: argparse.Namespace) -> int:
    if pd.Timestamp(args.end) > TEST_START or args.test_start:
        raise SystemExit(f"This exploratory script uses pre-test days only: leave --end at {TEST_START.date()} or earlier.")
    table, groups = tm.load_design(args)
    index_columns = {c for c in table.columns if c.endswith("_z") and c != "volume_z"}
    columns = ablation_sets(groups["price"], index_columns)["price_reddit"]
    label = "PANEL" if args.pool else args.scope
    grid = np.logspace(np.log10(args.c_min), np.log10(args.c_max), args.grid)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log(f"{label}: {table.index.nunique()} days; {len(columns)} inputs: {', '.join(columns)}.")
    for kind in tm.TARGETS:
        frame = table[table[f"target_{kind}"].notna()]
        x, y = frame[columns].to_numpy(dtype=float), frame[f"target_{kind}"].to_numpy()
        dates = frame.index.to_numpy()
        cv, _, coefs = cv_curve(x, y, dates, grid, args.min_train, args.val_size, args.horizon, args.seed)
        best, chosen = one_se_choice(cv)
        path = coefficient_path(x, y, grid, columns, args.seed)
        summary = summarize(path, cv, coefs, columns, best, chosen)
        cv.to_csv(out / f"{label}_{kind}_cv.csv", index=False)
        path.to_csv(out / f"{label}_{kind}_path.csv", index=False)
        summary.to_csv(out / f"{label}_{kind}_summary.csv", index=False)
        log(f"\n--- {kind}: {int(y.sum())} event days of {len(y)}; base rate {y.mean():.3f}")
        log(cv.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        log(f"lowest loss at C = {cv.loc[best, 'C']:.4g} ({cv.loc[best, 'mean_inputs']:.1f} inputs on average); "
            f"one-SE rule picks C = {cv.loc[chosen, 'C']:.4g} ({cv.loc[chosen, 'mean_inputs']:.1f} inputs)")
        log(summary.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    log(f"\nWrote {out}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = tm.build_parser()
    p.description = "Exploratory: LASSO path and one-SE penalty choice, on pre-test days only."
    p.add_argument("--grid", type=int, default=25, help="number of penalties, evenly spaced in log C")
    p.add_argument("--c-min", type=float, default=1e-3)
    p.add_argument("--c-max", type=float, default=10.0)
    p.set_defaults(out="results/lasso")
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
