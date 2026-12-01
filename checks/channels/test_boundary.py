from itertools import permutations

import numpy as np

from checks.channels.boundary import tally


def test_margin_variance_and_bound_against_every_reassignment():
    grade = np.array([0.2, 0.8, 2.0])
    coefficient = np.array(
        [[2.0, 1.0, 0.5], [1.0, 1.0, 1.0], [1.7, 0.0, 1.0], [0.2, 0.6, 0.1]]
    )
    scores = coefficient @ np.array(list(permutations(grade))).T
    binary = coefficient.sum(axis=1)
    result = tally(
        binary,
        coefficient - coefficient.mean(axis=1, keepdims=True),
        grade.var(ddof=1),
        scores,
        2,
    )
    expected = np.zeros_like(result)
    for i in (0, 1):
        for j in (2, 3):
            gaps = scores[i] - scores[j]
            margin, variance = gaps.mean(), gaps.var()
            np.testing.assert_allclose(margin, binary[i] - binary[j])
            ratio = margin / np.sqrt(variance)
            band = int(ratio >= 1) + int(ratio >= 2)
            reversed_fraction = np.mean(gaps < 0)
            bound = variance / (variance + margin**2)
            assert reversed_fraction <= bound
            expected[band] += [1, reversed_fraction, bound, variance, variance]
    np.testing.assert_allclose(result, expected, atol=1e-12)
