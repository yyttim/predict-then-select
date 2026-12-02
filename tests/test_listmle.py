from itertools import permutations

import numpy as np
import pytest
from scipy.optimize import approx_fprime
from scipy.special import logsumexp

from checks.listmle import ListLikelihood, list_loss


@pytest.mark.parametrize("prefix", [1, 3, 4])
def test_partial_likelihood_sums_all_tail_orders(prefix):
    scores = np.array([0.2, -0.8, 0.45, 1.1, -0.35])
    value, gradient = list_loss(scores, prefix)
    probability = 0.0
    for tail in permutations(range(prefix, len(scores))):
        order = list(range(prefix)) + list(tail)
        logp = sum(
            scores[j] - logsumexp(scores[order[i:]]) for i, j in enumerate(order)
        )
        probability += np.exp(logp)
    np.testing.assert_allclose(np.exp(-prefix * value), probability)
    numerical = approx_fprime(scores, lambda s: list_loss(s, prefix)[0], 1e-7)
    np.testing.assert_allclose(gradient, numerical, atol=1e-7)
    shifted, shifted_gradient = list_loss(scores + 800, prefix)
    np.testing.assert_allclose(shifted, value)
    np.testing.assert_allclose(shifted_gradient, gradient, atol=1e-11)


def test_tied_floor_is_unordered():
    y = np.array([10, 7, 4, 4, 4, 4])
    assert ListLikelihood(y, upper=False).count == 2
    assert ListLikelihood(y, upper=True).count == 2
    value, gradient = ListLikelihood(np.ones(6), upper=False)(np.arange(6.0))
    assert value == 0
    np.testing.assert_array_equal(gradient, np.zeros(6))
