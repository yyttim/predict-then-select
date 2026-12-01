"""Direct regularized precision-at-k ramp surrogate (Kar et al., ICML 2015, Eq. 4)."""

import clarabel
import numpy as np
from scipy import sparse
from scipy.linalg import solve

ALPHAS = (1.0, 0.1, 0.01)


def capacity(n, target_pool):
    return max(1, int(np.floor(n * 96 / target_pool + 0.5)))


def largest(values, k):
    """Indices sorted by descending value; stable order resolves exact ties."""
    return np.argsort(-values, kind="stable")[:k]


def ramp_loss(score, labels, k):
    high = np.flatnonzero(labels)
    if not len(high):
        return 1.0
    k = min(k, len(high))
    augmented = score + 1.0 - labels
    return (
        augmented[largest(augmented, k)].mean()
        - score[high[largest(score[high], k)]].mean()
    )


def solve_majorant(x, labels, pos, k, penalty, warm, *, anchor=None):
    """Solve a convex top-k majorant and check omitted rows against the dual bound."""
    n, d = x.shape
    score = warm + 1.0 - labels
    pool = np.union1d(pos, largest(score, min(n, max(k * 2, 80))))
    if anchor is None:
        anchor = x[pos].mean(axis=0)
    opts = clarabel.DefaultSettings()
    opts.max_threads = 1
    opts.verbose = False
    opts.tol_gap_abs = opts.tol_gap_rel = opts.tol_feas = 2e-8
    for iteration in range(40):
        m = len(pool)
        eye = sparse.eye(m)
        row = sparse.csc_matrix(x[pool])
        a = sparse.vstack(
            [
                sparse.hstack((row, -np.ones((m, 1)), -eye)),
                sparse.hstack((sparse.csc_matrix((m, d + 1)), -eye)),
            ],
            format="csc",
        )
        h = np.r_[labels[pool] - 1.0, np.zeros(m)]
        quad = sparse.diags(np.r_[np.full(d, penalty), np.zeros(m + 1)]).tocsc()
        linear = np.r_[-anchor, 1.0, np.full(m, 1 / k)]
        fit = clarabel.DefaultSolver(
            quad, linear, a, h, [clarabel.NonnegativeConeT(2 * m)], opts
        ).solve()
        if str(fit.status) not in ("Solved", "AlmostSolved"):
            raise RuntimeError(f"Convex subproblem failed: {fit.status}")
        theta = np.asarray(fit.x)
        w = theta[:d]
        score = x @ w + 1.0 - labels
        primal = (
            np.partition(score, -k)[-k:].mean() - anchor @ w + 0.5 * penalty * (w @ w)
        )
        gap = max(0.0, primal - fit.obj_val_dual)
        if gap < 8e-6:
            return w, primal, gap
        outside = np.ones(n, bool)
        outside[pool] = False
        violated = np.flatnonzero(outside & (score > theta[d] + 1e-8))
        if not len(violated):
            raise RuntimeError(f"Global QP gap {gap:.3g}")
        order = largest(score[violated], min(len(violated), max(k, 80)))
        pool = np.union1d(pool, violated[order])
    raise RuntimeError("Constraint generation did not converge")


def fit_ramp(x, labels, k, penalty, initial):
    if not labels.any() or labels.all():
        return np.zeros(x.shape[1]), 0, 0.0
    high = np.flatnonzero(labels)
    k = min(k, len(high))
    w = initial.copy()
    prev = ramp_loss(x @ w, labels, k) + 0.5 * penalty * (w @ w)
    visited = set()
    worst_gap = 0.0
    for iteration in range(48):
        score = x @ w
        pos = np.sort(high[largest(score[high], k)])
        key = tuple(pos)
        if key in visited:
            return w, iteration, worst_gap
        visited.add(key)
        nw, _, gap = solve_majorant(x, labels, pos, k, penalty, score)
        curr = ramp_loss(x @ nw, labels, k) + 0.5 * penalty * (nw @ nw)
        if curr > prev + 3e-5:
            raise AssertionError((prev, curr))
        worst_gap = max(worst_gap, gap)
        w = nw
        if prev - curr < 2e-6:
            return w, iteration + 1, worst_gap
        prev = curr
    return w, 48, worst_gap


def initializer(x, labels):
    """Fixed ridge warm start; deterministic and fitted only on these training rows."""
    z = x - x.mean(axis=0)
    h = z.T @ z
    h.flat[:: len(h) + 1] += len(z) * 0.05
    return solve(h, z.T @ (labels - labels.mean()), assume_a="pos")


def choose(x, labels, folds, target_pool):
    losses = np.zeros(len(ALPHAS))
    errs = []
    for f in (0, 1, 2):
        tr, va = folds != f, folds == f
        a, t = x[tr], labels[tr]
        warm = initializer(a, t)
        k = capacity(len(a), target_pool)
        for j, alpha in enumerate(ALPHAS):
            w, it, gap = fit_ramp(a, t, k, alpha, warm)
            losses[j] += (
                ramp_loss(x[va] @ w, labels[va], capacity(va.sum(), target_pool))
                * va.sum()
            )
            errs.append((it, gap))
    alpha = ALPHAS[losses.argmin()]
    k = capacity(len(x), target_pool)
    w, it, gap = fit_ramp(x, labels, k, alpha, initializer(x, labels))
    errs.append((it, gap))
    return w, alpha, k, np.max(errs, axis=0)
