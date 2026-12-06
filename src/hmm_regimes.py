#!/usr/bin/env python3
"""Exploratory: market regimes from a hidden Markov model, and where the index sits around them.

A Gaussian HMM (Lecture 12) is fit to two daily observations of the market, SPY's log
return and the log of the VIX close. With two states, one is calm and one is stressed
(the state with the larger return variance). The fit is Baum-Welch (EM), written here in
numpy because hmmlearn has no build for this Python; the state probabilities come from
the forward algorithm alone. That is filtering, P(state on t | data up to t): smoothing
or a Viterbi path would use later days, which a forecast cannot.

Three questions, on days before the test year:

    regimes      Is the index different in stressed days than in calm ones?
    event study  Around the first day of each stress spell (after at least 20 calm days),
                 does greed or fear move before the onset (a lead) or only after it (an echo)?
                 p-values come from circular shifts of the index, Holm-corrected within
                 each window.
    prediction   On calm days, will a stress spell start within the next 20 trading days?
                 Price features and the current stress probability, with and without the
                 Reddit inputs; walk-forward L2 logistic with a 20-day embargo, and the
                 HMM itself refit on past days only before each validation block.

The regimes and the event study use one HMM fit on all pre-test days (its parameters see
the whole period, but each day's state uses only data up to that day and nothing from
Reddit). The prediction refits the HMM walking forward, so nothing in it sees the future.
The number of states is set to two in advance; BIC for 1 to 4 states is reported as a check.

Added on Dec 5, after the main results, to use the course's HMM. It is exploratory and
reads only days before the test year.

Example
-------
    python src/hmm_regimes.py

Output (daily rows hold only dates and probabilities, no prices)
------
    results/hmm/model_selection.csv   log-likelihood and BIC for 1 to 4 states
    results/hmm/states.csv            each state's return, volatility, VIX, share of days and mean duration
    results/hmm/stress_prob.csv       filtered stress probability per day: full fit and walk-forward
    results/hmm/onsets.csv            first days of stress spells
    results/hmm/regime_means.csv      mean of each index column in calm and stressed days
    results/hmm/event_study.csv       mean of each index column by day relative to an onset
    results/hmm/event_tests.csv       before and after windows, with circular-shift p-values
    results/hmm/onset_prediction.csv  walk-forward ROC-AUC with and without Reddit, and the difference
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_models as tm  # noqa: E402
from ablation import BLOCKS  # noqa: E402
from lead_lag import MIN_SHIFT, distinct_shifts  # noqa: E402

TEST_START = pd.Timestamp("2025-11-01")
COLUMNS = ["greed_z", "fear_z", "gain_share_z", "log_posts_z"]
WINDOWS = {"before": (-10, -1), "after": (0, 9)}


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Gaussian HMM: forward filter, Baum-Welch
# ---------------------------------------------------------------------------

@dataclass
class GaussianHMM:
    startprob: np.ndarray  # (K,)
    transmat: np.ndarray  # (K, K), rows sum to 1
    means: np.ndarray  # (K, d)
    covars: np.ndarray  # (K, d, d)
    loglik: float = float("nan")

    @property
    def n_states(self) -> int:
        return len(self.startprob)

    def n_parameters(self) -> int:
        k, d = self.means.shape
        return (k - 1) + k * (k - 1) + k * d + k * d * (d + 1) // 2


def emission_logpdf(x: np.ndarray, means: np.ndarray, covars: np.ndarray) -> np.ndarray:
    return np.column_stack([multivariate_normal(m, c).logpdf(x).reshape(len(x)) for m, c in zip(means, covars)])


def forward(log_b: np.ndarray, startprob: np.ndarray, transmat: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Filtered state probabilities P(s_t | x_1..t), the scaling factors, and the log-likelihood."""
    shift = log_b.max(axis=1, keepdims=True)
    b = np.exp(log_b - shift)
    alpha = np.empty_like(b)
    scale = np.empty(len(b))
    a = startprob * b[0]
    for t in range(len(b)):
        if t:
            a = (alpha[t - 1] @ transmat) * b[t]
        scale[t] = a.sum()
        alpha[t] = a / scale[t]
    return alpha, scale, float(np.log(scale).sum() + shift.sum())


def backward(log_b: np.ndarray, transmat: np.ndarray, scale: np.ndarray) -> np.ndarray:
    b = np.exp(log_b - log_b.max(axis=1, keepdims=True))
    beta = np.ones_like(b)
    for t in range(len(b) - 2, -1, -1):
        beta[t] = transmat @ (b[t + 1] * beta[t + 1]) / scale[t + 1]
    return beta


def filtered(model: GaussianHMM, x: np.ndarray) -> np.ndarray:
    return forward(emission_logpdf(x, model.means, model.covars), model.startprob, model.transmat)[0]


def smoothed(model: GaussianHMM, x: np.ndarray) -> np.ndarray:
    """P(s_t | all of x); only for tests and description, never for a forecast."""
    log_b = emission_logpdf(x, model.means, model.covars)
    alpha, scale, _ = forward(log_b, model.startprob, model.transmat)
    gamma = alpha * backward(log_b, model.transmat, scale)
    return gamma / gamma.sum(axis=1, keepdims=True)


def em_step(model: GaussianHMM, x: np.ndarray, reg: float = 1e-6) -> GaussianHMM:
    log_b = emission_logpdf(x, model.means, model.covars)
    alpha, scale, loglik = forward(log_b, model.startprob, model.transmat)
    beta = backward(log_b, model.transmat, scale)
    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True)
    b = np.exp(log_b - log_b.max(axis=1, keepdims=True))
    xi = np.einsum("ti,tj->ij", alpha[:-1], b[1:] * beta[1:] / scale[1:, None]) * model.transmat
    weight = gamma.sum(axis=0)
    means = gamma.T @ x / weight[:, None]
    covars = np.stack([((x - m).T * g) @ (x - m) / w + reg * np.eye(x.shape[1])
                       for m, g, w in zip(means, gamma.T, weight)])
    return GaussianHMM(gamma[0], xi / xi.sum(axis=1, keepdims=True), means, covars, loglik)


def order_states(model: GaussianHMM) -> GaussianHMM:
    """Sort states by the variance of the first observation, so the last state is the most volatile."""
    order = np.argsort(model.covars[:, 0, 0])
    return GaussianHMM(model.startprob[order], model.transmat[np.ix_(order, order)], model.means[order],
                       model.covars[order], model.loglik)


def fit_hmm(x: np.ndarray, n_states: int = 2, n_init: int = 4, max_iter: int = 300, tol: float = 1e-6,
            seed: int = 5800, init: GaussianHMM | None = None) -> GaussianHMM:
    """Baum-Welch from several starts (and `init`, if given); keeps the best log-likelihood."""
    rng = np.random.default_rng(seed)
    cov = np.cov(x.T).reshape(x.shape[1], x.shape[1])
    starts = [init] if init is not None else []
    for _ in range(n_init):
        means = x[rng.choice(len(x), n_states, replace=False)]
        transmat = np.full((n_states, n_states), 0.05 / max(n_states - 1, 1))
        np.fill_diagonal(transmat, 0.95 if n_states > 1 else 1.0)
        starts.append(GaussianHMM(np.full(n_states, 1 / n_states), transmat, means, np.stack([cov] * n_states)))
    best = None
    for model in starts:
        previous = -np.inf
        for _ in range(max_iter):
            model = em_step(model, x)
            if model.loglik - previous < tol * len(x):
                break
            previous = model.loglik
        final = forward(emission_logpdf(x, model.means, model.covars), model.startprob, model.transmat)[2]
        model = GaussianHMM(model.startprob, model.transmat, model.means, model.covars, final)
        if best is None or model.loglik > best.loglik:
            best = model
    return order_states(best)


def bic(model: GaussianHMM, n: int) -> float:
    return -2 * model.loglik + model.n_parameters() * np.log(n)


def walk_forward_stress(x: np.ndarray, min_train: int, refit_every: int, n_states: int = 2, seed: int = 5800) -> np.ndarray:
    """Stress probability where each block's HMM is fit only on the days before the block."""
    probs = np.full(len(x), np.nan)
    previous = None
    for start in range(min_train, len(x), refit_every):
        stop = min(start + refit_every, len(x))
        center, spread = x[:start].mean(axis=0), x[:start].std(axis=0)
        model = fit_hmm((x[:start] - center) / spread, n_states, seed=seed, init=previous)
        probs[start:stop] = filtered(model, (x[:stop] - center) / spread)[start:stop, -1]
        previous = model
    return probs


# ---------------------------------------------------------------------------
# Regimes, onsets, event study
# ---------------------------------------------------------------------------

def onsets(prob: pd.Series, threshold: float = 0.5, calm_days: int = 20) -> pd.DatetimeIndex:
    """First stressed day after at least `calm_days` known calm days."""
    stress = prob > threshold
    calm = (prob <= threshold).astype(float).where(prob.notna())
    calm_before = calm.shift(1).rolling(calm_days).sum() == calm_days
    return prob.index[stress & calm_before]


def event_matrix(values: np.ndarray, positions: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """values[position + offset] for each onset (rows) and offset (columns); NaN off the ends."""
    index = positions[:, None] + offsets[None, :]
    inside = (index >= 0) & (index < len(values))
    out = np.full(index.shape, np.nan)
    out[inside] = values[index[inside]]
    return out


def window_mean(values: np.ndarray, positions: np.ndarray, window: tuple[int, int]) -> float:
    return float(np.nanmean(event_matrix(values, positions, np.arange(window[0], window[1] + 1))))


def shift_test(values: np.ndarray, positions: np.ndarray, window: tuple[int, int], n_shifts: int = 1000,
               min_shift: int = MIN_SHIFT, seed: int = 5800) -> dict:
    """Mean over the window around the onsets; two-sided p from moving the index by circular shifts."""
    observed = window_mean(values, positions, window)
    null = np.array([window_mean(np.roll(values, s), positions, window)
                     for s in distinct_shifts(len(values), n_shifts, min_shift, seed)])
    centre = np.nanmean(null)
    p = (1 + np.sum(np.abs(null - centre) >= abs(observed - centre))) / (1 + len(null))
    return {"mean": observed, "null_mean": float(centre), "p": float(p)}


def regime_test(values: np.ndarray, stress: np.ndarray, n_shifts: int = 1000, min_shift: int = MIN_SHIFT,
                seed: int = 5800) -> dict:
    """Mean in stressed days minus mean in calm days; two-sided p from circular shifts of the index."""
    def diff(v):
        return np.nanmean(v[stress]) - np.nanmean(v[~stress])
    observed = diff(values)
    null = np.array([diff(np.roll(values, s)) for s in distinct_shifts(len(values), n_shifts, min_shift, seed)])
    p = (1 + np.sum(np.abs(null) >= abs(observed))) / (1 + len(null))
    return {"calm": float(np.nanmean(values[~stress])), "stress": float(np.nanmean(values[stress])),
            "diff": float(observed), "p": float(p)}


def onset_target(prob: pd.Series, horizon: int, threshold: float = 0.5, calm_days: int = 20) -> pd.Series:
    """1 if a stress spell starts within the next `horizon` days; missing where that is not yet known."""
    starts = pd.Series(0.0, index=prob.index)
    starts[onsets(prob, threshold, calm_days)] = 1.0
    ahead = starts[::-1].rolling(horizon, min_periods=horizon).max()[::-1].shift(-1)
    known = prob.notna().astype(float)[::-1].rolling(horizon, min_periods=horizon).min()[::-1].shift(-1) == 1
    return ahead.where(known)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def load(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    folder = Path(args.prices)
    end = pd.Timestamp(args.end)
    spy = pd.read_csv(folder / "SPY.csv", parse_dates=["date"], index_col="date")
    vix = pd.read_csv(folder / "^VIX.csv", parse_dates=["date"], index_col="date")["close"]
    spy, vix = spy[spy.index < end], vix[vix.index < end]
    obs = pd.DataFrame({"ret": np.log(spy["adj_close"]).diff(), "log_vix": np.log(vix)}).dropna()
    obs = obs[obs.index >= pd.Timestamp(args.start)]
    index = pd.read_parquet(args.index)
    index = index[index["scope"] == "MARKET"].set_index("trade_date").reindex(obs.index)
    features = tm.price_features(spy, vix).reindex(obs.index)
    return obs, index, features


def run(args: argparse.Namespace) -> int:
    if pd.Timestamp(args.end) > TEST_START:
        raise SystemExit(f"This exploratory script uses pre-test days only: leave --end at {TEST_START.date()} or earlier.")
    obs, index, features = load(args)
    x = obs.to_numpy()
    center, spread = x.mean(axis=0), x.std(axis=0)
    z = (x - center) / spread
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log(f"{len(obs)} days, {obs.index.min():%Y-%m-%d} to {obs.index.max():%Y-%m-%d}.")

    # Model selection (check only) and the full-period fit.
    fits = {k: fit_hmm(z, k, seed=args.seed) for k in range(1, 5)}
    selection = pd.DataFrame([{"states": k, "loglik": m.loglik, "parameters": m.n_parameters(), "bic": bic(m, len(z))}
                              for k, m in fits.items()])
    selection.to_csv(out / "model_selection.csv", index=False)
    log(selection.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    model = fits[args.states]
    prob = pd.Series(filtered(model, z)[:, -1], index=obs.index, name="stress_prob")
    state = (prob > 0.5).to_numpy()
    most_likely = filtered(model, z).argmax(axis=1)
    means = model.means * spread + center
    vols = np.sqrt(model.covars[:, 0, 0]) * spread[0]
    states = pd.DataFrame({"state": ["calm", "stress"] if args.states == 2 else [f"s{k}" for k in range(args.states)],
                           "annual_return": means[:, 0] * 252, "annual_vol": vols * np.sqrt(252),
                           "vix": np.exp(means[:, 1]), "stay_prob": np.diag(model.transmat),
                           "mean_days": 1 / (1 - np.diag(model.transmat)),
                           "share_filtered": [np.mean(most_likely == k) for k in range(args.states)]})
    states.to_csv(out / "states.csv", index=False)
    log(states.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # Regimes: is the index different in stressed days?
    has_index = index[COLUMNS].notna().all(axis=1).to_numpy()
    rows = [{"column": c, **regime_test(index[c].to_numpy()[has_index], state[has_index], args.shifts, seed=args.seed)}
            for c in COLUMNS]
    regimes = pd.DataFrame(rows)
    regimes["p_holm"] = multipletests(regimes["p"], method="holm")[1]
    regimes.to_csv(out / "regime_means.csv", index=False)
    log(regimes.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # Event study around stress onsets, on days with the index.
    first = onsets(prob, calm_days=args.calm_days)
    covered = index[COLUMNS].notna().all(axis=1)
    days = obs.index[covered]
    onset_days = first[first.isin(days)]
    positions = days.get_indexer(onset_days)
    pd.DataFrame({"onset": onset_days}).to_csv(out / "onsets.csv", index=False)
    log(f"{len(first)} stress onsets; {len(onset_days)} on days with the index: "
        f"{', '.join(f'{d:%Y-%m-%d}' for d in onset_days)}")
    offsets = np.arange(-20, 21)
    study = pd.DataFrame({"offset": offsets})
    tests = []
    for c in COLUMNS:
        values = index.loc[days, c].to_numpy()
        study[c] = np.nanmean(event_matrix(values, positions, offsets), axis=0)
        for name, window in WINDOWS.items():
            tests.append({"column": c, "window": name, "days": f"{window[0]}..{window[1]}",
                          **shift_test(values, positions, window, args.shifts, seed=args.seed)})
    study.to_csv(out / "event_study.csv", index=False)
    tests = pd.DataFrame(tests)
    tests["p_holm"] = tests.groupby("window")["p"].transform(lambda p: multipletests(p, method="holm")[1])
    tests.to_csv(out / "event_tests.csv", index=False)
    log(tests.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # Prediction of the next onset, walking forward.
    walk = pd.Series(walk_forward_stress(x, args.min_train, args.val_size, args.states, args.seed), index=obs.index)
    pd.DataFrame({"stress_prob_full_fit": prob, "stress_prob_walk_forward": walk}).to_csv(out / "stress_prob.csv",
                                                                                         index_label="date")
    target = onset_target(walk, args.horizon, calm_days=args.calm_days)
    reddit = [c for block in BLOCKS.values() for c in block if c in index.columns]
    price = tm.PRICE_FEATURES + ["log_vix"]
    table = features[price].assign(stress_prob=walk).join(index[reddit]).assign(target=target)
    table = table[(walk <= 0.5) & table.notna().all(axis=1)]
    y, dates = table["target"].to_numpy(), table.index.to_numpy()
    groups = {"price": price + ["stress_prob"], "price_reddit": price + ["stress_prob"] + reddit,
              "price_direction": price + ["stress_prob"] + BLOCKS["direction"] + BLOCKS["attention"]}
    scores = {}
    for name, columns in groups.items():
        scores[name] = tm.out_of_fold_scores(table[columns].to_numpy(), y, LogisticRegression(C=1.0, max_iter=2000),
                                             args.min_train, args.val_size, args.horizon, dates=dates)
    rows = []
    for name in groups:
        seen = np.isfinite(scores[name])
        row = {"group": name, "days": int(seen.sum()), "events": int(y[seen].sum())}
        row.update(tm.block_bootstrap_diff(y, scores[name], scores["price"], dates=dates) if name != "price" else {})
        row["roc_auc"] = roc_auc_score(y[seen], scores[name][seen]) if np.unique(y[seen]).size == 2 else np.nan
        rows.append(row)
    prediction = pd.DataFrame(rows)
    prediction.to_csv(out / "onset_prediction.csv", index=False)
    log(f"\nWalk-forward onsets: {len(onsets(walk, calm_days=args.calm_days))}; calm days used: {len(table)}")
    log(prediction.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    log(f"\nWrote {out}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Exploratory: HMM market regimes and the index, on pre-test days only.")
    p.add_argument("--index", default="data/processed/index_daily.parquet")
    p.add_argument("--prices", default="data/raw/prices")
    p.add_argument("--start", default="2019-10-01")
    p.add_argument("--end", default="2025-11-01", help="exclusive; may not reach into the test year")
    p.add_argument("--states", type=int, default=2)
    p.add_argument("--calm-days", type=int, default=20, help="calm days required before an onset")
    p.add_argument("--horizon", type=int, default=20, help="days ahead for the onset target, also the embargo")
    p.add_argument("--min-train", type=int, default=252)
    p.add_argument("--val-size", type=int, default=63)
    p.add_argument("--shifts", type=int, default=1000)
    p.add_argument("--out", default="results/hmm")
    p.add_argument("--seed", type=int, default=5800)
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
