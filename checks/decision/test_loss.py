from itertools import combinations

import numpy as np
import pytest

pytest.importorskip("clarabel")
from .loss import capacity, fit_ramp, initializer, ramp_loss


def test_ramp_is_loss_augmented_optimum_minus_best_relevant_list():
    rng = np.random.default_rng(42381)
    y = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    k = 2
    sets = np.array(list(combinations(range(len(y)), k)))
    for _ in range(30):
        s = rng.normal(size=len(y))
        oracle = s[sets].mean(axis=1)[y[sets].min(axis=1) == 1].max()
        augmented = (s + 1.0 - y)[sets].mean(axis=1).max()
        loss = ramp_loss(s, y, k)
        np.testing.assert_allclose(loss, augmented - oracle)
        assert loss >= 1.0 - y[np.argsort(-s)[:k]].mean() - 1e-12


def test_regularized_surrogate_descent():
    x = np.random.default_rng(21439).normal(size=(32, 5))
    y = (x[:, 0] + 0.1 * x[:, 3] > 0.25).astype(float)
    k, penalty = 3, 0.1
    start = initializer(x, y)
    fitted, _, gap = fit_ramp(x, y, k, penalty, start)

    def criterion(w):
        return ramp_loss(x @ w, y, k) + penalty * (w @ w) / 2

    assert criterion(fitted) < criterion(start)
    assert gap < 8e-6
    assert capacity(350, 28000) == 1
    assert capacity(500, 6500) == 7
