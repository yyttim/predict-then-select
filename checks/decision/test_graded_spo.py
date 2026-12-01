from itertools import combinations

import numpy as np
from scipy.optimize import minimize

from checks.decision.graded_spo import fit, loss, oracle, terminal_fit
from checks.decision.spo import loss as binary_loss


def test_graded_spo_averages_ties_at_the_true_top_k_cutoff():
    reward = np.array([0.0, 1.0, 2.0, 2.0, 3.0])
    k = 2
    groups = np.asarray(list(combinations(range(len(reward)), k)))
    values = reward[groups].mean(1)
    ties = groups[values == values.max()]
    expected = np.bincount(ties.reshape(-1), minlength=len(reward)) / (len(ties) * k)
    np.testing.assert_allclose(oracle(reward, k), expected)
    score = np.array([0.8, -0.6, 0.1, 1.2, 2.4])
    explicit = (
        (score[groups] - reward[groups]).mean(1).max()
        - score[ties].mean()
        + values.max()
    )
    np.testing.assert_allclose(loss(score, reward, k), explicit)
    np.testing.assert_allclose(loss(2 * reward, reward, k), 0, atol=1e-12)
    binary = (reward >= 2).astype(float)
    np.testing.assert_allclose(loss(score, binary, k), binary_loss(score, binary, k))


def test_scaled_regularization_matches_all_shortlist_constraints():
    x = np.random.default_rng(721).normal(size=(10, 3))
    reward = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.4, 0.4, 1.2, 1.2, 3.0])
    k = 2
    lists = np.asarray(list(combinations(range(len(x)), k)))
    true = oracle(reward, k)
    direction = x[lists].mean(1) - true @ x
    offset = true @ reward - reward[lists].mean(1)
    for alpha in (0.1, 1000.0):
        opt = minimize(
            lambda v, alpha=alpha: v[-1] + alpha * (v[:-1] @ v[:-1]) / 2,
            np.zeros(4),
            jac=lambda v, alpha=alpha: np.r_[alpha * v[:-1], 1.0],
            constraints=[
                {"type": "ineq", "fun": lambda v: v[-1] - direction @ v[:-1] - offset}
            ],
            method="SLSQP",
            options={"ftol": 1e-12, "maxiter": 800},
        )
        assert opt.success
        w, gap = fit(x, reward, k, alpha)
        assert gap < 8e-6
        np.testing.assert_allclose(w, opt.x[:-1], atol=3e-5)
    direction, threshold, _ = terminal_fit(x, reward, k)
    penalty = max(1000.0, threshold + 1.0)
    w, _ = fit(x, reward, k, penalty)
    np.testing.assert_allclose(w * penalty, direction, atol=2e-4)
