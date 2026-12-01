import numpy as np

from checks.capacity import FRACTIONS, pool_cutoffs, ranked_precision


def test_ranked_precision_matches_explicitly_duplicated_pool():
    rng = np.random.default_rng(367)
    n = 183
    gold = rng.permutation(n)
    orders = np.stack([gold, gold[::-1], rng.permutation(n)])
    block = np.arange(n) % 6
    draws = np.array([[1, 1, 1, 1, 1, 1], [3, 0, 2, 1, 0, 0], [0, 0, 0, 0, 0, 6]])
    quotas, boundary, remaining = pool_cutoffs(gold, block, draws)
    observed = ranked_precision(
        block[orders], np.argsort(gold)[orders], draws, quotas, boundary, remaining
    )
    for d, mult in enumerate(draws):
        copies = mult[block]
        repeated_truth = np.repeat(gold, copies[gold])
        n_copies = len(repeated_truth)
        high = repeated_truth[: (n_copies + 9) // 10]
        high_counts = np.bincount(high, minlength=n)
        for m, order in enumerate(orders):
            ranked = np.repeat(order, copies[order])
            for k, percent in enumerate(FRACTIONS):
                quota = (n_copies * percent + 99) // 100
                selected = np.bincount(ranked[:quota], minlength=n)
                hits = np.minimum(selected, high_counts).sum()
                np.testing.assert_allclose(observed[d, m, k], 100 * hits / quota)
