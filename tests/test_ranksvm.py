import numpy as np

from checks.ranksvm import PairSquaredHinge


def test_pair_hinge_matches_ordered_pairs_with_ties():
    rng = np.random.default_rng(310)
    labels = np.r_[np.zeros(5), rng.integers(0, 5, 35)]
    i, j = np.nonzero(labels[:, None] > labels[None, :])
    loss = PairSquaredHinge(labels)
    for scores in (
        np.zeros(len(labels)),
        np.arange(len(labels)) % 4,
        rng.normal(size=len(labels)),
    ):
        scores = scores.astype(float)
        active = np.maximum(1 - scores[i] + scores[j], 0)
        value, grad = loss(scores)
        expected = np.bincount(
            j, weights=2 * active, minlength=len(labels)
        ) - np.bincount(i, weights=2 * active, minlength=len(labels))
        np.testing.assert_allclose(value, np.mean(active**2), atol=1e-12)
        np.testing.assert_allclose(grad, expected / len(i), atol=1e-12)
    flat = PairSquaredHinge(np.ones(4))
    assert flat.count == 0
    value, gradient = flat(np.arange(4.0))
    assert value == 0
    np.testing.assert_array_equal(gradient, 0)
