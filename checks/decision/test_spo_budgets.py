from itertools import combinations

import numpy as np
import pytest

pytest.importorskip("clarabel")

from .spo import fit, loss
from .spo_budgets import constant_yield, solve_path, zero_certificate


def test_capped_hull_decides_when_zero_is_optimal():
    x = np.array([[0.1], [0.4], [0.0], [1.0], [2.0]])
    high = np.array([True, True, False, False, False])
    # The positive mean .25 is a mixture of negatives, but any combination
    # allocating at most half the mass per negative has mean at least .5.
    assert zero_certificate(x, high, 1) < 1e-12
    assert zero_certificate(x, high, 2) is None
    for k, expected in [(1, True), (2, False)]:
        weights, zero, _, gap = solve_path(x, high.astype(float), k, (10.0, 0.1))
        assert zero is expected
        assert gap < 8e-6
        for i, penalty in enumerate((10.0, 0.1)):
            ref, _, _ = fit(x, high.astype(float), k, penalty)
            np.testing.assert_allclose(weights[:, i], ref, atol=1e-5)


def test_small_nonzero_slope_stays_a_ranking():
    x = np.array([[1.001], [1.001], [-1.0], [1.0]])
    y = np.array([1.0, 1.0, 0.0, 0.0])
    w, zero, _, _ = solve_path(x, y, 1, (1000.0,))
    assert not zero
    assert 0 < np.linalg.norm(w) < 1e-4
    assert loss(x @ w[:, 0], y, 1) <= 1


def test_uniform_tie_yield_uses_each_resampled_pool_size():
    sizes, k = (10, 12, 15), 3
    exact = []
    for n in sizes:
        high = set(range((n + 9) // 10))
        exact.append(
            np.mean([len(high.intersection(s)) for s in combinations(range(n), k)])
        )
    np.testing.assert_allclose(constant_yield(sizes, k), exact)
    assert exact[0] != len({0}.intersection(range(k)))
