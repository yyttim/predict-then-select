"""Binary SPO+ with uniform tie-breaking among true-optimal shortlists."""

import numpy as np
from scipy.optimize import linprog

from .loss import ALPHAS, capacity, largest, solve_majorant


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


def negative_only(scores, labels, k):
    """All k loss-augmented slots are available among negatives."""
    high = labels > 0
    k = min(k, high.sum())
    return bool(
        k > 0
        and (~high).sum() >= k
        and np.max(scores[high]) < np.partition(scores[~high], -k)[-k] + 1
    )


def terminal_direction(x, labels, k):
    """Solve once in unit-scale slope coordinates for large regularizers."""
    high = labels > 0
    k = min(k, high.sum())
    if not k or (~high).sum() < k:
        return None
    centered = x[~high] - x[high].mean(0)
    # For the negative-only support function, its regularized unit-penalty
    # minimizer v is minus a convex combination of centered negative features.
    # Hence ||v|| <= max ||x_i||. The dummy row supplies the zero anchor for
    # the shared QP and lies strictly below every negative at the optimum.
    dummy = 2 + np.square(centered).sum(axis=1).max()
    n = len(centered)
    rows = np.vstack([centered, np.zeros(x.shape[1])])
    offsets = np.r_[np.zeros(n), dummy]
    v, _, gap = solve_majorant(rows, offsets, [n], k, 1.0, np.zeros(n + 1))
    zero = False
    if np.linalg.norm(v) < 1e-4 and certify_zero(x, high, k):
        v.fill(0)
        zero = True
    assert (centered @ v + 1).min() > 1 - dummy
    return v, gap, zero


def fit_candidate(x, labels, k, penalty, terminal):
    if terminal is not None and penalty > max(ALPHAS):
        v, gap, zero = terminal
        w = v / penalty
        if negative_only(x @ w, labels, k):
            return w, gap / penalty, zero
    return fit(x, labels, k, penalty)


def choose(x, labels, ids, folds, target, penalties=ALPHAS):
    """Primary native validation loss, with held-list precision as sensitivity."""
    native = np.zeros(len(penalties))
    hits = np.zeros(len(penalties), dtype=int)
    gap = 0.0
    widest_plateau = True
    wide = max(penalties) > max(ALPHAS)
    for fold in range(3):
        train, valid = folds != fold, folds == fold
        k_tr = capacity(train.sum(), target)
        k_va = capacity(valid.sum(), target)
        terminal = terminal_direction(x[train], labels[train], k_tr) if wide else None
        for i, penalty in enumerate(penalties):
            w, err, _ = fit_candidate(x[train], labels[train], k_tr, penalty, terminal)
            score = x[valid] @ w
            native[i] += valid.sum() * loss(score, labels[valid], k_va)
            top = np.lexsort((ids[valid], -score))[:k_va]
            hits[i] += int(labels[valid][top].sum())
            gap = max(gap, err)
            if i == 0:
                widest_plateau &= negative_only(x[train] @ w, labels[train], k_tr)
                widest_plateau &= negative_only(score, labels[valid], k_va)
    primary = int(native.argmin())
    precision = int(np.lexsort((np.arange(len(penalties)), native, -hits))[0])
    k = capacity(len(labels), target)
    fitted = {}
    terminal = terminal_direction(x, labels, k) if wide else None
    for i in {0, primary, precision}:
        fitted[i] = fit_candidate(x, labels, k, penalties[i], terminal)
        gap = max(gap, fitted[i][1])
    weights = np.column_stack([fitted[i][0] for i in (primary, precision)])
    return weights, (
        penalties[primary],
        penalties[precision],
        gap,
        fitted[primary][2],
        fitted[precision][2],
        np.linalg.norm(fitted[primary][0]),
        widest_plateau and negative_only(x @ fitted[0][0], labels, k),
    )
