from itertools import combinations

import numpy as np
import pytest
from scipy.optimize import minimize

pytest.importorskip("clarabel")
from .loss import ramp_loss
from .spo import fit, fit_candidate, loss, negative_only, terminal_direction


def explicit_spo(predicted_reward, labels, k):
    """Definition 3, minimizing costs, summed over every optimal true decision."""
    c, c_hat = -labels, -predicted_reward
    decisions = np.array(list(combinations(range(len(c)), k)))
    cost = c[decisions].sum(axis=1)
    optimum = decisions[cost == cost.min()]
    support = (c - 2 * c_hat)[decisions].sum(axis=1).max()
    return (support + 2 * c_hat[optimum].sum(axis=1) - cost.min()) / k


def test_full_oracle_identity_and_margins():
    y = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    rng = np.random.default_rng(38120)
    for k in (1, 2, 3):
        for s in [np.zeros(len(y)), y, *rng.normal(size=(25, len(y)))]:
            every_tie = explicit_spo(s / 2, y, k)
            np.testing.assert_allclose(ramp_loss(s, y, k), every_tie.min(), atol=1e-14)
            np.testing.assert_allclose(loss(s, y, k), every_tie.mean(), atol=1e-14)
    s = np.array([4.0, 3.0, -1.0, 1.0, 0.0, 0.0])
    assert ramp_loss(s, y, 2) == 0
    assert loss(s, y, 2) == 1.5


def test_solver_against_all_shortlist_constraints():
    x = np.random.default_rng(428163).normal(size=(9, 3))
    y = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    k, penalty = 2, 0.3
    sets = np.array(list(combinations(range(len(y)), k)))
    rows = x[sets].mean(axis=1) - x[y > 0].mean(axis=0)
    offset = 1 - y[sets].mean(axis=1)
    independent = minimize(
        lambda a: a[-1] + penalty * a[:-1] @ a[:-1] / 2,
        np.zeros(x.shape[1] + 1),
        method="SLSQP",
        constraints=[{"type": "ineq", "fun": lambda a: a[-1] - rows @ a[:-1] - offset}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    assert independent.success
    w, gap, _ = fit(x, y, k, penalty)
    np.testing.assert_allclose(w, independent.x[:-1], atol=8e-5)
    assert gap < 8e-6


def test_certified_constant_score_is_exact():
    x = np.array([[0.0], [0.0], [-1.0], [1.0]])
    y = np.array([1.0, 1.0, 0.0, 0.0])
    w, _, zero = fit(x, y, 1, 0.1)
    assert zero
    np.testing.assert_array_equal(w, [0.0])


def test_large_penalty_preserves_ranking_on_negative_only_face():
    x = np.array([[1.0], [1.2], [2.0], [0.0], [-0.3], [-1.0], [-2.0]])
    y = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    first = fit(x, y, 2, 10)[0]
    second = fit(x, y, 2, 100)[0]
    assert negative_only(x @ first, y, 2)
    assert negative_only(x @ second, y, 2)
    np.testing.assert_allclose(first, second * 10, atol=1e-7)
    terminal = terminal_direction(x, y, 2)
    scaled = fit_candidate(x, y, 2, 100, terminal)[0]
    np.testing.assert_allclose(scaled, second, atol=1e-8)
