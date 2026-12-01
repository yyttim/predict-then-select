from itertools import combinations, permutations
from math import comb, factorial, floor
from types import SimpleNamespace

import numpy as np

from checks.channels.partial_pairing import LEVELS, partial_assignments


def test_expected_labels_and_index_retention_under_fractional_reservation():
    grades = np.array([0.0, 0.5, 1.0, 2.5])
    h = len(grades)
    for rho in LEVELS:
        target = rho * (h - 1)
        lower = floor(target)
        fraction = target - lower
        mean = np.zeros(h)
        matches = mass = 0.0
        for m, weight, coin in [
            (lower, 1 - fraction, (1 + fraction) / 2),
            (lower + 1, fraction, fraction / 2),
        ]:
            if weight == 0:
                continue
            prob = weight / (comb(h, m) * factorial(h - m))
            for fixed in combinations(range(h), m):
                free = tuple(i for i in range(h) if i not in fixed)
                for reassigned in permutations(free):
                    orders = iter((np.array(fixed + free), np.array(reassigned)))
                    rng = SimpleNamespace(
                        random=lambda coin=coin: coin,
                        permutation=lambda _, orders=orders: next(orders),
                    )
                    values = partial_assignments(grades, rho, 1, rng)[:, 0]
                    np.testing.assert_array_equal(np.sort(values), grades)
                    mean += prob * values
                    matches += prob * np.mean(values == grades)
                    mass += prob
        np.testing.assert_allclose(mass, 1)
        np.testing.assert_allclose(mean, 1 + rho * (grades - 1), atol=1e-14)
        np.testing.assert_allclose(matches, (1 + target) / h)
