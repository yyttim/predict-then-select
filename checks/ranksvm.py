"""All-pairs squared-hinge RankSVM for a linear scoring rule."""

import numpy as np
from numba import njit

from checks.ranknet import PENALTIES, gate, train_path, upper_labels


@njit(cache=True)
def _value_gradient(scores, ranks, n_levels, n_pairs):
    # For each higher-label item, sum violated lower-label margins in a
    # score sweep. The Fenwick trees store counts, sums and squared sums.
    n = len(scores)
    order = np.argsort(scores)
    gradient = np.zeros(n)
    loss = 0.0
    counts = np.zeros(n_levels + 1, dtype=np.int64)
    sums = np.zeros(n_levels + 1)
    squares = np.zeros(n_levels + 1)
    pointer = n - 1
    for pos in range(n - 1, -1, -1):
        i = order[pos]
        intercept = 1.0 - scores[i]
        while pointer >= 0 and scores[order[pointer]] > -intercept:
            j = order[pointer]
            score = scores[j]
            k = ranks[j] + 1
            while k <= n_levels:
                counts[k] += 1
                sums[k] += score
                squares[k] += score * score
                k += k & -k
            pointer -= 1
        k = ranks[i]
        count = 0
        total = squared_sum = 0.0
        while k > 0:
            count += counts[k]
            total += sums[k]
            squared_sum += squares[k]
            k -= k & -k
        loss += count * intercept**2 + 2 * intercept * total + squared_sum
        gradient[i] = -2 * (count * intercept + total)

    # Reverse the sweep to obtain gradients for the lower-label items.
    counts[:] = 0
    sums[:] = 0
    pointer = 0
    for pos in range(n):
        i = order[pos]
        intercept = 1.0 + scores[i]
        while pointer < n and scores[order[pointer]] < intercept:
            j = order[pointer]
            k = n_levels - ranks[j]
            while k <= n_levels:
                counts[k] += 1
                sums[k] += scores[j]
                k += k & -k
            pointer += 1
        count = 0
        total = 0.0
        k = n_levels - 1 - ranks[i]
        while k > 0:
            count += counts[k]
            total += sums[k]
            k -= k & -k
        gradient[i] += 2 * (count * intercept - total)
    return loss / n_pairs, gradient / n_pairs


class PairSquaredHinge:
    def __init__(self, y):
        _, self.ranks, counts = np.unique(y, return_inverse=True, return_counts=True)
        self.levels = len(counts)
        self.count = int(counts @ np.r_[0, np.cumsum(counts)[:-1]])

    def __call__(self, scores):
        if not self.count:
            return 0.0, np.zeros_like(scores)
        return _value_gradient(scores, self.ranks, self.levels, self.count)


def fit_ranksvm(x, y, folds, upper=False):
    """Select the ridge penalty by source-fold pair loss, then fit the full acquired sample."""
    errors = np.zeros(len(PENALTIES))
    for fold in np.unique(folds):
        train = folds != fold
        labels = upper_labels(y, gate(y[train])) if upper else y
        validation = PairSquaredHinge(labels[~train])
        if validation.count:
            fits = train_path(x[train], PairSquaredHinge(labels[train]))
            scores = x[~train] @ fits
            errors += len(scores) * np.array([validation(v)[0] for v in scores.T])
    penalty = PENALTIES[errors.argmin()]
    labels = upper_labels(y, gate(y)) if upper else y
    return train_path(x, PairSquaredHinge(labels), [penalty])[:, 0], penalty
