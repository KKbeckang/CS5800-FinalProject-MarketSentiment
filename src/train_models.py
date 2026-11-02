#!/usr/bin/env python3
"""Compare feature groups at predicting large drawdowns and rebounds, walking forward in time.

Every model is trained on the past and scored on the block of days that follows.
The outcome looks 20 trading days ahead, so the days right before a validation block
have outcomes that overlap it. An embargo of that length is left out of training.

All groups are scored on the same days, because a group that loses rows to missing
values would otherwise be compared on an easier or harder sample. Differences come
with confidence intervals from a block bootstrap, which respects autocorrelation.

The main contrast is nested: does direction add to price, tone, and the naive gain
share? Other contrasts are secondary. The default end date leaves out the test year.

Example
-------
    python src/train_models.py --scope MARKET --price-ticker SPY --threshold 0.05

Output
------
    results/models/<scope>_<target>_scores.csv      ROC-AUC, PR-AUC, and Brier score per group and model
    results/models/<scope>_<target>_contrasts.csv   differences in ROC-AUC, with confidence intervals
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
from lead_lag import VOLATILITY_WINDOW, future_extremes

TARGETS = {"drawdown": ("max_drawdown", -1), "rebound": ("max_runup", 1)}
PRICE_FEATURES = ["ret_1", "ret_5", "ret_20", "ret_60", "vol", "volume_z", "rsi", "macd"]
HEAT = ["log_posts_z"]
NAIVE = ["gain_share_z"] + HEAT
DIRECTION = ["greed_z", "fear_z", "coverage_z"] + HEAT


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


def make_target(adj_close: pd.Series, kind: str, threshold: float, horizon: int) -> pd.Series:
    """1 if the move over the next `horizon` days passes the threshold; missing if unfinished."""
    column, sign = TARGETS[kind]
    move = future_extremes(adj_close, horizon)[column]
    return (sign * move >= threshold).astype(float).where(move.notna())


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
    return {name: price_columns + extra for name, extra in groups.items()
            if all(column in available for column in extra)}


CONTRASTS = [("tone_gain_direction", "tone_gain"), ("price_direction", "price_gain"),
             ("price_direction", "price"), ("price_direction", "price_vader"), ("price_direction", "price_finbert")]


def make_models(seed: int) -> dict:
    return {
        "logit_l2": LogisticRegression(C=1.0, max_iter=2000),
        "logit_l1": LogisticRegression(C=0.5, l1_ratio=1.0, solver="liblinear", max_iter=2000),
        "svm_rbf": SVC(C=1.0, gamma="scale"),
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


def out_of_fold_scores(x: np.ndarray, y: np.ndarray, model, min_train: int, val_size: int, embargo: int) -> np.ndarray:
    """Score each validation block with a model fit only on earlier data; NaN where a fold cannot train."""
    scores = np.full(len(y), np.nan)
    for train, val in walk_forward_splits(len(y), min_train, val_size, embargo):
        if np.unique(y[train]).size < 2:
            continue
        pipeline = make_pipeline(StandardScaler(), clone(model))
        pipeline.fit(x[train], y[train])
        if hasattr(model, "predict_proba"):
            scores[val] = pipeline.predict_proba(x[val])[:, 1]
        else:
            scores[val] = pipeline.decision_function(x[val])
    return scores


def score_table(y: np.ndarray, predictions: dict[tuple[str, str], np.ndarray]) -> pd.DataFrame:
    rows = []
    for (group, model), scores in predictions.items():
        seen = np.isfinite(scores)
        row = {"group": group, "model": model, "n": int(seen.sum()), "events": int(y[seen].sum())}
        if np.unique(y[seen]).size == 2:
            row["roc_auc"] = roc_auc_score(y[seen], scores[seen])
            row["pr_auc"] = average_precision_score(y[seen], scores[seen])
            row["base_rate"] = y[seen].mean()
            if model != "svm_rbf":  # the SVM's margin is not a probability
                row["brier"] = brier_score_loss(y[seen], scores[seen])
        rows.append(row)
    return pd.DataFrame(rows)


def block_bootstrap_diff(y: np.ndarray, a: np.ndarray, b: np.ndarray, block: int = 20, n_boot: int = 1000,
                         seed: int = 5800) -> dict:
    """ROC-AUC of a minus b, with a 95% interval from resampling blocks of consecutive days."""
    keep = np.isfinite(a) & np.isfinite(b)
    y, a, b = y[keep], a[keep], b[keep]
    if len(y) < block or np.unique(y).size < 2:
        return {"diff": float("nan"), "low": float("nan"), "high": float("nan"), "n": int(len(y))}
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(len(y) / block))
    diffs = []
    for _ in range(n_boot):
        starts = rng.integers(0, len(y), size=n_blocks)
        index = (starts[:, None] + np.arange(block)).ravel()[: len(y)] % len(y)
        if np.unique(y[index]).size == 2:
            diffs.append(roc_auc_score(y[index], a[index]) - roc_auc_score(y[index], b[index]))
    if not diffs:
        return {"diff": float("nan"), "low": float("nan"), "high": float("nan"), "n": int(len(y))}
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"diff": roc_auc_score(y, a) - roc_auc_score(y, b), "low": float(low), "high": float(high), "n": int(len(y))}


def contrast_table(y: np.ndarray, predictions: dict[tuple[str, str], np.ndarray], models: list[str]) -> pd.DataFrame:
    rows = []
    for better, base in CONTRASTS:
        for model in models:
            if (better, model) in predictions and (base, model) in predictions:
                result = block_bootstrap_diff(y, predictions[(better, model)], predictions[(base, model)])
                rows.append({"group": better, "versus": base, "model": model, **result})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def load_design(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.Series, dict[str, list[str]]]:
    """Features and prices on a shared calendar, keeping only days every group can use."""
    folder = Path(args.prices)
    prices = pd.read_csv(folder / f"{args.price_ticker or args.scope}.csv", parse_dates=["date"], index_col="date")
    vix_path = folder / "^VIX.csv"
    vix = pd.read_csv(vix_path, parse_dates=["date"], index_col="date")["close"] if vix_path.exists() else None
    prices_table = price_features(prices, vix)

    index = pd.read_parquet(args.index)
    index = index[index["scope"] == args.scope].set_index("trade_date")
    index_columns = [c for c in index.columns if c.endswith("_z")]
    table = prices_table.join(index[index_columns], how="inner")
    table = table[(table.index >= pd.Timestamp(args.start)) & (table.index < pd.Timestamp(args.end))].dropna()

    groups = feature_groups(set(index_columns), list(prices_table.columns))
    return table, prices["adj_close"], groups


def evaluate_target(table: pd.DataFrame, adj_close: pd.Series, groups: dict[str, list[str]], kind: str,
                    args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    target = make_target(adj_close, kind, args.threshold, args.horizon).reindex(table.index)
    finished = target.notna()
    frame, y = table[finished], target[finished].to_numpy()
    models = make_models(args.seed)
    predictions = {}
    for group, columns in groups.items():
        x = frame[columns].to_numpy(dtype=float)
        for name, model in models.items():
            predictions[(group, name)] = out_of_fold_scores(x, y, model, args.min_train, args.val_size, args.horizon)
    return score_table(y, predictions), contrast_table(y, predictions, list(models))


def run(args: argparse.Namespace) -> int:
    table, adj_close, groups = load_design(args)
    log(f"{args.scope}: {len(table)} days from {table.index[0]:%Y-%m-%d} to {table.index[-1]:%Y-%m-%d}; "
        f"groups: {', '.join(groups)}.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for kind in TARGETS:
        scores, contrasts = evaluate_target(table, adj_close, groups, kind, args)
        scores.to_csv(out / f"{args.scope}_{kind}_scores.csv", index=False)
        contrasts.to_csv(out / f"{args.scope}_{kind}_contrasts.csv", index=False)
        log(f"\n--- {kind} (threshold {args.threshold:.0%}, next {args.horizon} days)")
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
    p.add_argument("--prices", default="data/raw/prices")
    p.add_argument("--threshold", type=float, default=0.05, help="size of move that counts as an event")
    p.add_argument("--horizon", type=int, default=20, help="days ahead, also used as the embargo")
    p.add_argument("--min-train", type=int, default=252, help="days in the first training window")
    p.add_argument("--val-size", type=int, default=63, help="days in each validation block")
    p.add_argument("--start", default="2019-10-01")
    p.add_argument("--end", default="2025-11-01", help="exclusive; the default leaves out the test year")
    p.add_argument("--out", default="results/models")
    p.add_argument("--seed", type=int, default=5800)
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
