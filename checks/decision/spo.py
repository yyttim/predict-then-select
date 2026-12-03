"""Binary SPO+ with uniform tie-breaking among true-optimal shortlists."""

import numpy as np
from scipy.optimize import linprog

from .loss import largest, solve_majorant


def loss(scores, labels, k):
    """Average SPO+ at s = 2 * predicted reward, per list position."""
    high = labels > 0
    if not high.any():
        return 1.0  # Same uninformative validation convention as the ramp.
    k = min(k, high.sum())
    augmented = scores + 1 - labels
    return augmented[largest(augmented, k)].mean() - scores[high].mean()


def capped_hull_contains(rows, anchor, k):
    """Can weights bounded by 1/k combine these features into the oracle anchor?"""
    if len(rows) < k:
        return False
    equality = np.vstack([rows.T, np.ones(len(rows))])
    target = np.r_[anchor, 1.0]
    fit = linprog(
        np.zeros(len(rows)),
        A_eq=equality,
        b_eq=target,
        bounds=(0, 1 / k),
        method="highs",
    )
    if not fit.success:
        return False
    return (
        np.abs(equality @ fit.x - target).max() < 2e-7
        and fit.x.min() >= -2e-7
        and fit.x.max() <= 1 / k + 2e-7
    )


def certify_zero(x, high, k):
    """Check zero's subgradient for the uniform binary oracle."""
    return capped_hull_contains(x[~high], x[high].mean(axis=0), k)


def fit(x, labels, k, penalty):
    high = labels > 0
    if not high.any() or high.all():
        return np.zeros(x.shape[1]), 0.0, True
    k = min(k, high.sum())
    # All positives enter the fixed linear anchor. The remaining term is
    # identical to the ramp's QP. The last argument only seeds its row search.
    w, primal, gap = solve_majorant(
        x, labels, np.flatnonzero(high), k, penalty, np.zeros(len(x))
    )
    zero = False
    if np.linalg.norm(w) < 1e-4 and certify_zero(x, high, k):
        w.fill(0)
        zero = True
    objective = loss(x @ w, labels, k) + penalty * (w @ w) / 2
    np.testing.assert_allclose(objective, primal, atol=1e-7)
    return w, gap, zero
