#!/usr/bin/env python3
"""Compare feature groups at predicting large drawdowns and rebounds, walking forward in time.

Every model is trained on the past and scored on the block of days that follows.
The outcome looks 20 trading days ahead, so the days right before a validation block
have outcomes that overlap it. An embargo of that length is left out of training.

All groups are scored on the same days, because a group that loses rows to missing
values would otherwise be compared on an easier or harder sample. Differences come
with confidence intervals from a block bootstrap, which respects autocorrelation.

The main contrast is nested: does direction add to price, tone, and the naive gain
share? Other contrasts are secondary, including whether splitting fear into its two
parts changes the answer. The default end date leaves out the test year.

With --pool, all stocks in the index table are stacked into one panel. Time is then
split by date, so one day never ends up on both sides of a split, and the bootstrap
resamples whole days. An RBF SVM slows sharply with rows, so its training set is capped.

Example
-------
    python src/train_models.py --scope MARKET --price-ticker SPY --threshold 0.05
    python src/train_models.py --pool --threshold 0.15

The test year is scored once, by models fit on every earlier day less the embargo:

    python src/train_models.py --end 2026-11-01 --test-start 2025-11-01 --out results/models_test

Robustness checks, on pre-test days only. --exclude START END drops the rows dated in
that window. --vol-threshold C replaces the fixed threshold with C times the past
20-day volatility of daily returns, scaled to the horizon (C x vol x sqrt(20)), so an
event means a move that is large for its own time; under a random walk, C = 1.25
gives an event rate near 21%, close to the fixed 5% target's:

    python src/train_models.py --exclude 2021-01-01 2021-03-01 --out results/robustness/no_gme/models
    python src/train_models.py --vol-threshold 1.25 --out results/robustness/vol_threshold/models

Output
------
    results/models/<scope>_<target>_scores.csv        ROC-AUC, PR-AUC, and Brier score per group and model
    results/models/<scope>_<target>_contrasts.csv     differences in ROC-AUC, with confidence intervals
    results/models/<scope>_<target>_calibration.csv   predicted against observed rates, for probability models
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from build_index import rolling_z
from lead_lag import FEAR_PARTS, VOLATILITY_WINDOW, future_extremes, outside

TARGETS = {"drawdown": ("max_drawdown", -1), "rebound": ("max_runup", 1)}
PRICE_FEATURES = ["ret_1", "ret_5", "ret_20", "ret_60", "vol", "volume_z", "rsi", "macd"]
HEAT = ["log_posts_z"]
NAIVE = ["gain_share_z"] + HEAT
DIRECTION = ["greed_z", "fear_z", "coverage_z"] + HEAT
SPLIT_FEAR = ["greed_z"] + FEAR_PARTS + ["coverage_z"] + HEAT


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Features and outcomes
# ---------------------------------------------------------------------------

def price_features(prices: pd.DataFrame, vix: pd.Series | None = None) -> pd.DataFrame:
    """Price-only features, each known at the close of its own day."""
    close = prices["adj_close"]
    returns = np.log(close).diff()
    features = {f"ret_{w}": returns.rolling(w).sum() for w in (1, 5, 20, 60)}
    features["vol"] = returns.rolling(VOLATILITY_WINDOW).std()
    features["volume_z"] = rolling_z(np.log(prices["volume"].replace(0, np.nan)))
    change = close.diff()
    gain, loss = change.clip(lower=0).rolling(14).mean(), (-change.clip(upper=0)).rolling(14).mean()
    features["rsi"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    features["macd"] = (close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()) / close
    table = pd.DataFrame(features)
    if vix is not None:
        table["log_vix"] = np.log(vix).reindex(table.index)
    return table


def make_target(adj_close: pd.Series, kind: str, threshold: float | pd.Series, horizon: int) -> pd.Series:
    """1 if the move over the next `horizon` days passes the threshold; missing if unfinished.

    The threshold is one number, or a series by date (known at each day's close)."""
    column, sign = TARGETS[kind]
    move = future_extremes(adj_close, horizon)[column]
    return (sign * move >= threshold).astype(float).where(move.notna())


def event_threshold(vol: pd.Series, args: argparse.Namespace) -> float | pd.Series:
    """The fixed threshold, or with --vol-threshold C, C times past volatility scaled to the horizon."""
    scale = getattr(args, "vol_threshold", None)
    return args.threshold if scale is None else scale * vol * np.sqrt(args.horizon)


def feature_groups(available: set[str], price_columns: list[str]) -> dict[str, list[str]]:
    """The groups that can be built from the columns at hand; FinBERT is the tone score if present."""
    tone = next((c for c in ("finbert_z", "vader_z") if c in available), None)
    groups = {"price": [], "price_gain": NAIVE, "price_direction": DIRECTION}
    for column in ("vader_z", "finbert_z"):
        if column in available:
            groups[f"price_{column[:-2]}"] = [column]
    if tone:
        groups["tone_gain"] = [tone] + NAIVE
        groups["tone_gain_direction"] = [tone] + NAIVE + [c for c in DIRECTION if c not in NAIVE]
        groups["tone_gain_split_fear"] = [tone] + NAIVE + [c for c in SPLIT_FEAR if c not in NAIVE]
    return {name: price_columns + extra for name, extra in groups.items()
            if all(column in available for column in extra)}


CONTRASTS = [("tone_gain_direction", "tone_gain"), ("price_direction", "price_gain"),
             ("price_direction", "price"), ("price_direction", "price_vader"), ("price_direction", "price_finbert"),
             ("tone_gain_split_fear", "tone_gain"), ("tone_gain_split_fear", "tone_gain_direction")]
SVM = "svm_rbf"


def make_models(seed: int) -> dict:
    return {
        "logit_l2": LogisticRegression(C=1.0, max_iter=2000),
        "logit_l1": LogisticRegression(C=0.5, l1_ratio=1.0, solver="liblinear", max_iter=2000, random_state=seed),
        SVM: SVC(C=1.0, gamma="scale"),
        "mlp": MLPClassifier(hidden_layer_sizes=(16,), alpha=0.01, max_iter=1000, random_state=seed),
    }


# ---------------------------------------------------------------------------
# Walk-forward validation
# ---------------------------------------------------------------------------

def walk_forward_splits(n: int, min_train: int, val_size: int, embargo: int):
    """Expanding training windows; `embargo` rows between train and validation are left out."""
    start = min_train + embargo
    while start < n:
        stop = min(start + val_size, n)
        yield np.arange(0, start - embargo), np.arange(start, stop)
        start = stop


def date_splits(dates: np.ndarray, min_train: int, val_size: int, embargo: int):
    """Walk-forward splits in days. Every stock's row for a date lands on the same side."""
    days, day_of_row = np.unique(dates, return_inverse=True)
    for train_days, val_days in walk_forward_splits(len(days), min_train, val_size, embargo):
        yield np.flatnonzero(day_of_row <= train_days.max()), np.flatnonzero(np.isin(day_of_row, val_days))


def holdout_split(dates: np.ndarray, test_start, embargo: int):
    """One split for the test year: fit once on days that end `embargo` days before it, score only the test year."""
    days, day_of_row = np.unique(dates, return_inverse=True)
    first = int(np.searchsorted(days, test_start))
    yield np.flatnonzero(day_of_row < first - embargo), np.flatnonzero(day_of_row >= first)


def out_of_fold_scores(x: np.ndarray, y: np.ndarray, model, min_train: int, val_size: int, embargo: int,
                       dates: np.ndarray | None = None, max_train_rows: int | None = None, seed: int = 0,
                       test_start=None) -> np.ndarray:
    """Score each validation block with a model fit only on earlier data; NaN where a fold cannot train.

    With test_start, there is a single fold instead: the test year, scored by a model fit on everything before it.
    """
    scores = np.full(len(y), np.nan)
    dates = np.arange(len(y)) if dates is None else dates
    rng = np.random.default_rng(seed)
    splits = (holdout_split(dates, test_start, embargo) if test_start is not None
              else date_splits(dates, min_train, val_size, embargo))
    for train, val in splits:
        if max_train_rows and len(train) > max_train_rows:
            train = rng.choice(train, max_train_rows, replace=False)
        if np.unique(y[train]).size < 2:
            continue
        pipeline = make_pipeline(StandardScaler(), clone(model))
        pipeline.fit(x[train], y[train])
        if hasattr(model, "predict_proba"):
            scores[val] = pipeline.predict_proba(x[val])[:, 1]
        else:
            scores[val] = pipeline.decision_function(x[val])
    return scores


def calibration_table(y: np.ndarray, predictions: dict[tuple[str, str], np.ndarray], bins: int = 10) -> pd.DataFrame:
    """Mean predicted probability against the observed rate, in bins of equal width."""
    rows = []
    for (group, model), scores in predictions.items():
        seen = np.isfinite(scores)
        if model == SVM or not seen.any():  # the SVM's margin is not a probability
            continue
        binned = np.minimum((scores[seen] * bins).astype(int), bins - 1)
        table = pd.DataFrame({"bin": binned, "predicted": scores[seen], "observed": y[seen]})
        summary = table.groupby("bin").agg(predicted=("predicted", "mean"), observed=("observed", "mean"), n=("observed", "size"))
        rows.append(summary.reset_index().assign(group=group, model=model))
    columns = ["group", "model", "bin", "predicted", "observed", "n"]
    return pd.concat(rows)[columns] if rows else pd.DataFrame(columns=columns)


def score_table(y: np.ndarray, predictions: dict[tuple[str, str], np.ndarray]) -> pd.DataFrame:
    rows = []
    for (group, model), scores in predictions.items():
        seen = np.isfinite(scores)
        row = {"group": group, "model": model, "n": int(seen.sum()), "events": int(y[seen].sum())}
        if np.unique(y[seen]).size == 2:
            row["roc_auc"] = roc_auc_score(y[seen], scores[seen])
            row["pr_auc"] = average_precision_score(y[seen], scores[seen])
            row["base_rate"] = y[seen].mean()
            if model != SVM:  # the SVM's margin is not a probability
                row["brier"] = brier_score_loss(y[seen], scores[seen])
        rows.append(row)
    return pd.DataFrame(rows)


def block_bootstrap_diff(y: np.ndarray, a: np.ndarray, b: np.ndarray, block: int = 20, n_boot: int = 1000,
                         seed: int = 5800, dates: np.ndarray | None = None) -> dict:
    """ROC-AUC of a minus b, with a 95% interval from resampling blocks of consecutive days."""
    keep = np.isfinite(a) & np.isfinite(b)
    y, a, b = y[keep], a[keep], b[keep]
    dates = np.arange(len(keep))[keep] if dates is None else dates[keep]
    days, day_of_row = np.unique(dates, return_inverse=True)
    if len(days) < block or np.unique(y).size < 2:
        return {"diff": float("nan"), "low": float("nan"), "high": float("nan"), "n": int(len(y))}
    order = np.argsort(day_of_row, kind="stable")
    rows_of_day = np.split(order, np.flatnonzero(np.diff(day_of_row[order])) + 1)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(len(days) / block))
    diffs = []
    for _ in range(n_boot):
        starts = rng.integers(0, len(days), size=n_blocks)
        chosen = (starts[:, None] + np.arange(block)).ravel()[: len(days)] % len(days)
        index = np.concatenate([rows_of_day[d] for d in chosen])
        if np.unique(y[index]).size == 2:
            diffs.append(roc_auc_score(y[index], a[index]) - roc_auc_score(y[index], b[index]))
    if not diffs:
        return {"diff": float("nan"), "low": float("nan"), "high": float("nan"), "n": int(len(y))}
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"diff": roc_auc_score(y, a) - roc_auc_score(y, b), "low": float(low), "high": float(high), "n": int(len(y))}


def contrast_table(y: np.ndarray, predictions: dict[tuple[str, str], np.ndarray], models: list[str],
                   dates: np.ndarray | None = None) -> pd.DataFrame:
    rows = []
    for better, base in CONTRASTS:
        for model in models:
            if (better, model) in predictions and (base, model) in predictions:
                result = block_bootstrap_diff(y, predictions[(better, model)], predictions[(base, model)], dates=dates)
                rows.append({"group": better, "versus": base, "model": model, **result})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def scope_design(index: pd.DataFrame, scope: str, price_ticker: str, folder: Path, vix: pd.Series | None,
                 args: argparse.Namespace) -> pd.DataFrame:
    """One scope's features and outcomes, keeping only days every group can use."""
    prices = pd.read_csv(folder / f"{price_ticker}.csv", parse_dates=["date"], index_col="date")
    features = price_features(prices, vix)
    chosen = index[index["scope"] == scope].set_index("trade_date")
    table = features.join(chosen[[c for c in chosen.columns if c.endswith("_z")]], how="inner")
    table = table[(table.index >= pd.Timestamp(args.start)) & (table.index < pd.Timestamp(args.end))].dropna()
    table = table[outside(table.index, getattr(args, "exclude", None))]
    threshold = event_threshold(features["vol"], args)
    for kind in TARGETS:
        table[f"target_{kind}"] = make_target(prices["adj_close"], kind, threshold, args.horizon).reindex(table.index)
    return table.assign(ticker=scope)


def load_design(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    folder = Path(args.prices)
    vix_path = folder / "^VIX.csv"
    vix = pd.read_csv(vix_path, parse_dates=["date"], index_col="date")["close"] if vix_path.exists() else None
    index = pd.read_parquet(args.index)
    if args.pool:
        scopes = [s for s in index["scope"].unique() if s != "MARKET" and (folder / f"{s}.csv").exists()]
        table = pd.concat([scope_design(index, s, s, folder, vix, args) for s in scopes]).sort_index(kind="stable")
    else:
        table = scope_design(index, args.scope, args.price_ticker or args.scope, folder, vix, args)
    index_columns = [c for c in table.columns if c.endswith("_z") and c != "volume_z"]
    price_columns = [c for c in table.columns if c not in index_columns and c != "ticker" and not c.startswith("target_")]
    return table, feature_groups(set(index_columns), price_columns)


def evaluate_target(table: pd.DataFrame, groups: dict[str, list[str]], kind: str,
                    args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    finished = table[f"target_{kind}"].notna()
    frame, y = table[finished], table.loc[finished, f"target_{kind}"].to_numpy()
    dates = frame.index.to_numpy()
    test_start = np.datetime64(args.test_start) if args.test_start else None
    models = make_models(args.seed)
    predictions = {}
    for group, columns in groups.items():
        x = frame[columns].to_numpy(dtype=float)
        for name, model in models.items():
            cap = args.max_svm_rows if name == SVM else None
            predictions[(group, name)] = out_of_fold_scores(x, y, model, args.min_train, args.val_size, args.horizon,
                                                            dates=dates, max_train_rows=cap, seed=args.seed,
                                                            test_start=test_start)
    return score_table(y, predictions), contrast_table(y, predictions, list(models), dates), calibration_table(y, predictions)


def run(args: argparse.Namespace) -> int:
    table, groups = load_design(args)
    label = "PANEL" if args.pool else args.scope
    log(f"{label}: {len(table)} rows, {table.index.nunique()} days from {table.index.min():%Y-%m-%d} to "
        f"{table.index.max():%Y-%m-%d}; groups: {', '.join(groups)}.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for kind in TARGETS:
        scores, contrasts, calibration = evaluate_target(table, groups, kind, args)
        scores.to_csv(out / f"{label}_{kind}_scores.csv", index=False)
        contrasts.to_csv(out / f"{label}_{kind}_contrasts.csv", index=False)
        calibration.to_csv(out / f"{label}_{kind}_calibration.csv", index=False)
        size = (f"{args.vol_threshold} x past volatility x sqrt({args.horizon})" if getattr(args, "vol_threshold", None)
                else f"{args.threshold:.0%}")
        events = int(table[f"target_{kind}"].sum())
        log(f"\n--- {kind} (threshold {size}, next {args.horizon} days; {events} event days)")
        log(scores.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        if len(contrasts):
            log(contrasts.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    log(f"\nWrote {out}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compare feature groups with walk-forward validation.")
    p.add_argument("--index", default="data/processed/index_daily.parquet")
    p.add_argument("--scope", default="MARKET")
    p.add_argument("--price-ticker", default="SPY", help="price file for this scope")
    p.add_argument("--pool", action="store_true", help="stack every stock in the index table into one panel")
    p.add_argument("--max-svm-rows", type=int, default=10_000, help="cap on the RBF SVM's training rows")
    p.add_argument("--prices", default="data/raw/prices")
    p.add_argument("--threshold", type=float, default=0.05, help="size of move that counts as an event")
    p.add_argument("--vol-threshold", type=float, metavar="C",
                   help="instead of --threshold: C times the past 20-day volatility times sqrt(horizon) (robustness check)")
    p.add_argument("--exclude", nargs=2, metavar=("START", "END"),
                   help="drop rows dated from START up to END, exclusive (robustness checks)")
    p.add_argument("--horizon", type=int, default=20, help="days ahead, also used as the embargo")
    p.add_argument("--min-train", type=int, default=252, help="days in the first training window")
    p.add_argument("--val-size", type=int, default=63, help="days in each validation block")
    p.add_argument("--start", default="2019-10-01")
    p.add_argument("--end", default="2025-11-01", help="exclusive; the default leaves out the test year")
    p.add_argument("--test-start", help="score only days from this date, with one model fit on the days before it "
                                        "(less the embargo); for the single run on the test year, with --end 2026-11-01")
    p.add_argument("--out", default="results/models")
    p.add_argument("--seed", type=int, default=5800)
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
