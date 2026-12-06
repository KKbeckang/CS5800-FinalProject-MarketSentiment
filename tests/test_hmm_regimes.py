"""Tests for the exploratory HMM regime script (simulated data, no files)."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import multivariate_normal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import hmm_regimes as hr  # noqa: E402


def _model() -> hr.GaussianHMM:
    return hr.GaussianHMM(startprob=np.array([0.7, 0.3]), transmat=np.array([[0.95, 0.05], [0.1, 0.9]]),
                          means=np.array([[0.0, -0.5], [-0.5, 1.5]]),
                          covars=np.array([np.eye(2) * 0.5, np.array([[3.0, 0.5], [0.5, 1.0]])]))


def _simulate(model: hr.GaussianHMM, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    states = np.empty(n, dtype=int)
    states[0] = rng.choice(2, p=model.startprob)
    for t in range(1, n):
        states[t] = rng.choice(2, p=model.transmat[states[t - 1]])
    x = np.array([rng.multivariate_normal(model.means[s], model.covars[s]) for s in states])
    return x, states


def test_forward_likelihood_matches_the_sum_over_every_hidden_path():
    model = _model()
    x, _ = _simulate(model, 5, seed=1)
    _, _, loglik = hr.forward(hr.emission_logpdf(x, model.means, model.covars), model.startprob, model.transmat)
    dens = [[multivariate_normal(model.means[k], model.covars[k]).pdf(row) for k in range(2)] for row in x]
    total = 0.0
    for path in itertools.product(range(2), repeat=len(x)):
        p = model.startprob[path[0]] * dens[0][path[0]]
        for t in range(1, len(x)):
            p *= model.transmat[path[t - 1], path[t]] * dens[t][path[t]]
        total += p
    assert loglik == pytest.approx(np.log(total))


def test_filtering_uses_only_the_past_and_agrees_with_smoothing_on_the_last_day():
    model = _model()
    x, _ = _simulate(model, 200, seed=2)
    before = hr.filtered(model, x)
    changed = x.copy()
    changed[150:] += 5.0
    after = hr.filtered(model, changed)
    np.testing.assert_allclose(before[:150], after[:150])
    np.testing.assert_allclose(before[-1], hr.smoothed(model, x)[-1])


def test_baum_welch_recovers_the_states_and_puts_the_volatile_one_last():
    truth = _model()
    x, states = _simulate(truth, 3000, seed=3)
    fit = hr.fit_hmm(x, 2, n_init=3, seed=0)
    np.testing.assert_allclose(fit.means, truth.means, atol=0.2)
    np.testing.assert_allclose(np.diag(fit.transmat), np.diag(truth.transmat), atol=0.03)
    assert fit.covars[1, 0, 0] > fit.covars[0, 0, 0]
    assert np.mean(hr.filtered(fit, x).argmax(axis=1) == states) > 0.9
    one = hr.fit_hmm(x, 1, n_init=1)
    assert hr.bic(fit, len(x)) < hr.bic(one, len(x))


def test_onsets_need_a_calm_spell_before_them():
    prob = pd.Series([np.nan] * 3 + [0.1] * 5 + [0.9, 0.9, 0.2, 0.8] + [0.1] * 5 + [0.7],
                     index=pd.bdate_range("2021-01-04", periods=18))
    first = hr.onsets(prob, calm_days=5)
    assert list(first) == [prob.index[8], prob.index[17]]  # day 11 follows only one calm day


def test_onset_target_looks_ahead_only_within_the_horizon():
    prob = pd.Series([0.1] * 10 + [0.9] + [0.1] * 9, index=pd.bdate_range("2021-01-04", periods=20))
    target = hr.onset_target(prob, horizon=3, calm_days=5)
    assert target.iloc[7] == 1 and target.iloc[9] == 1  # the onset on day 10 is 1 to 3 days ahead
    assert target.iloc[6] == 0 and target.iloc[10] == 0
    assert target.iloc[-3:].isna().all()  # the next 3 days are not all known yet


def test_event_matrix_is_missing_off_the_ends():
    values = np.arange(10.0)
    matrix = hr.event_matrix(values, np.array([1, 8]), np.arange(-2, 3))
    assert np.isnan(matrix[0, 0]) and matrix[0, 1] == 0 and np.isnan(matrix[1, -1])


def test_a_lead_before_onsets_is_found_and_noise_is_rarely_flagged():
    positions = np.arange(100, 1400, 100)
    lead = np.random.default_rng(4).normal(size=1500)
    for p in positions:
        lead[p - 10:p] += 1.5
    assert hr.shift_test(lead, positions, (-10, -1), n_shifts=200)["p"] <= 0.01
    flagged = [hr.shift_test(np.random.default_rng(seed).normal(size=1500), positions, (-10, -1), n_shifts=200)["p"] <= 0.05
               for seed in range(40)]
    assert np.mean(flagged) <= 0.125  # about 5% expected


def test_the_script_refuses_the_test_year(tmp_path):
    args = hr.build_parser().parse_args(["--end", "2026-11-01", "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        hr.run(args)
