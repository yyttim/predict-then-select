"""Precision-at-k and tie-averaged SPO+ on separate orientation lists with shared coefficients."""

import clarabel
import numpy as np
from scipy import sparse
from scipy.linalg import solve
from scipy.optimize import linprog

from checks.objective_families import targets

from .loss import ALPHAS, capacity, largest, ramp_loss
from .spo import loss as spo_loss


def top_indices(y, k):
    return np.argpartition(y, -k)[-k:]


def top_mean(y, k):
    return np.partition(y, -k)[-k:].mean()


def binary_labels(y, reference):
    _, high = targets(y, reference)
    return high.astype(float)


def ridge_start(views, b):
    """Binary ridge initialization fitted to the expanded views."""
    n, dim = views[0].shape
    mean = sum(views) / len(views)
    center = mean.mean(0)
    g = sum((x - center).T @ (x - center) for x in views) / (len(views) * n)
    rhs = (mean - center).T @ (b - b.mean()) / n
    return solve(g + 0.05 * np.eye(dim), rhs, assume_a="pos")


class FourViewMajorant:
    """Epigraph of the average of the four top-r means, minus a fixed linear anchor."""

    def __init__(self, views, b, k):
        self.x = [np.ascontiguousarray(v - v.mean(0)) for v in views]
        self.b = b
        self.offset = 1 - b
        self.k = min(k, int(b.sum()))
        self.groups = len(views)
        self.n, self.dim = views[0].shape
        # Reuse the active rows within this source split and regularization path.
        self.pool = [np.array([], int) for _ in views]

    def solve(self, anchor, lam, warm):
        """Generate violated rows until the full primal/dual gap meets tolerance."""
        k, n, d, G = self.k, self.n, self.dim, self.groups
        opts = clarabel.DefaultSettings()
        opts.max_threads = 1
        opts.verbose = False
        opts.tol_gap_abs = opts.tol_gap_rel = opts.tol_feas = 2e-8
        z0 = [v @ warm + self.offset for v in self.x]
        for g in range(G):
            extra = top_indices(z0[g], min(n, max(10, k + 5)))
            self.pool[g] = np.union1d(self.pool[g], extra)
        force_primal = False
        for it in range(100):
            sizes = list(map(len, self.pool))
            m = sum(sizes)
            x = np.vstack([v[ii] for v, ii in zip(self.x, self.pool)])
            off = np.concatenate([self.offset[ii] for ii in self.pool])
            group = np.repeat(np.arange(G), sizes)
            pool_primal = force_primal or m > 290
            if pool_primal:
                groupcol = sparse.csc_matrix(
                    (-np.ones(m), (np.arange(m), group)), shape=(m, G)
                )
                row = sparse.hstack((sparse.csc_matrix(x), groupcol))
                if k == 1:
                    a = row.tocsc()
                    h = -off
                    c = np.r_[-anchor, np.ones(G) / G]
                else:
                    eye = sparse.eye(m)
                    a = sparse.vstack(
                        (
                            sparse.hstack((row, -eye)),
                            sparse.hstack((sparse.csc_matrix((m, d + G)), -eye)),
                        ),
                        format="csc",
                    )
                    h = np.r_[-off, np.zeros(m)]
                    c = np.r_[-anchor, np.ones(G) / G, np.full(m, 1 / (G * k))]
                q = sparse.diags(np.r_[np.full(d, lam), np.zeros(len(c) - d)]).tocsc()
                sol = clarabel.DefaultSolver(
                    q, c, a, h, [clarabel.NonnegativeConeT(len(h))], opts
                ).solve()
                if str(sol.status) not in ("Solved", "AlmostSolved"):
                    raise RuntimeError(("primal", str(sol.status), m, n, k))
                w = np.asarray(sol.x[:d])
                dual = sol.obj_val_dual
            else:
                # The constrained dual puts mass 1/G on each view, no more than 1/(G*k) per cell.
                gram = np.ascontiguousarray(x @ x.T / lam)
                q = sparse.csc_matrix(np.triu(gram))
                c = -(off + x @ anchor / lam)
                groupmat = sparse.csc_matrix(
                    (np.ones(m), (group, np.arange(m))), shape=(G, m)
                )
                eye = sparse.eye(m)
                a = sparse.vstack((groupmat, -eye, eye), format="csc")
                h = np.r_[np.full(G, 1 / G), np.zeros(m), np.full(m, 1 / (G * k))]
                sol = clarabel.DefaultSolver(
                    q,
                    c,
                    a,
                    h,
                    [clarabel.ZeroConeT(G), clarabel.NonnegativeConeT(2 * m)],
                    opts,
                ).solve()
                if str(sol.status) not in ("Solved", "AlmostSolved"):
                    raise RuntimeError(("dual", str(sol.status), m, n, k))
                p = np.clip(np.array(sol.x), 0, 1 / (G * k))
                for g in range(G):
                    sel = group == g
                    mass = p[sel].sum()
                    res = 1 / G - mass
                    if res > 1e-15:
                        capacity = 1 / (G * k) - p[sel]
                        p[sel] += res * capacity / capacity.sum()
                    elif res < 0:
                        p[sel] *= (1 / G) / mass
                w = (anchor - x.T @ p) / lam
                dual = off @ p - 0.5 * lam * (w @ w)
            augmented = [v @ w + self.offset for v in self.x]
            prim = (
                sum(top_mean(s, k) for s in augmented) / G
                - anchor @ w
                + 0.5 * lam * (w @ w)
            )
            gap = max(0.0, prim - dual)
            if gap < 8e-6:
                return w, prim, gap
            added = False
            for g, s in enumerate(augmented):
                pool = self.pool[g]
                th = np.partition(s[pool], -k)[-k]
                outside = np.flatnonzero(s > th + 1e-10)
                outside = np.setdiff1d(outside, pool, assume_unique=False)
                if len(outside):
                    take = outside[
                        top_indices(s[outside], min(len(outside), max(12, k)))
                    ]
                    self.pool[g] = np.union1d(pool, take)
                    added = True
            if not added:
                if not force_primal:
                    # The primal epigraph avoids loss of precision in a nearly singular restricted dual.
                    force_primal = True
                    opts.tol_gap_abs = opts.tol_gap_rel = opts.tol_feas = 2e-10
                    continue
                raise RuntimeError(("unresolved restricted gap", gap, lam, n, k, m))
        raise RuntimeError(("constraint generation exceeded limit", n, k))

    def spo_anchor(self):
        return sum(x[self.b.astype(bool)].mean(0) for x in self.x) / len(self.x)

    def can_certify_zero(self, anchor):
        """Check for a zero subgradient using view-specific capped negative mixtures."""
        if (self.b == 0).sum() < self.k:
            return False
        # Every view may use a different capped convex combination of negative cells.
        neg = [v[self.b == 0] for v in self.x]
        n = len(neg[0])
        g = self.groups
        take = np.random.default_rng(4190).permutation(n)
        sizes = np.unique(
            np.clip(
                [max(self.k, 250), max(self.k, 1200), max(self.k, 3600), n], self.k, n
            )
        )
        for s in sizes:
            ix = take[:s]
            row = np.vstack([v[ix] for v in neg])
            m = s * g
            subs = np.repeat(np.arange(g), s)
            sums = sparse.csc_matrix((np.ones(m), (subs, np.arange(m))), shape=(g, m))
            a = sparse.vstack([sparse.csc_matrix(row.T), sums], format="csc")
            b = np.r_[anchor, np.full(g, 1 / g)]
            res = linprog(
                np.zeros(m),
                A_eq=a,
                b_eq=b,
                bounds=(0, 1 / (self.k * g)),
                method="highs-ipm",
            )
            if (
                res.success
                and np.abs(a @ res.x - b).max() < 2e-7
                and res.x.min() >= -2e-7
                and res.x.max() <= 1 / (self.k * g) + 2e-7
            ):
                return True
        return False

    def ramp(self, lam, initial):
        k = self.k
        pos = np.flatnonzero(self.b)
        w = initial.copy()
        gap = 0.0
        prev = np.mean([ramp_loss(x @ w, self.b, k) for x in self.x]) + 0.5 * lam * (
            w @ w
        )
        visited = set()
        for i in range(48):
            ix = [pos[largest(x[pos] @ w, k)] for x in self.x]
            label = tuple(tuple(sorted(v)) for v in ix)
            if label in visited:
                break
            visited.add(label)
            anchor = sum(x[q].mean(0) for x, q in zip(self.x, ix)) / len(ix)
            w, _, err = self.solve(anchor, lam, w)
            gap = max(gap, err)
            cur = np.mean([ramp_loss(x @ w, self.b, k) for x in self.x]) + 0.5 * lam * (
                w @ w
            )
            if cur > prev + 3e-5:
                raise RuntimeError(("ramp increase", cur - prev))
            if prev - cur < 2e-6:
                break
            prev = cur
        return w, gap, len(visited)


def fit_decision_readouts(views, mean, y, folds, pool_size):
    """Choose each loss's penalty by its native validation risk on mean cell scores."""
    err = np.zeros((2, len(ALPHAS)))
    maxgap = np.zeros(2)
    maxiter = 0
    for f in [0, 1, 2, None]:
        tr = np.ones(len(y), bool) if f is None else folds != f
        b = binary_labels(y, y[tr])
        train = b[tr]
        v = [x[tr] for x in views]
        k = capacity(tr.sum(), pool_size)
        val = mean[~tr]
        init = ridge_start(v, train)
        model = FourViewMajorant(v, train, k)
        if train.sum() == 0 or train.sum() == len(train):
            if f is None:
                return np.zeros((len(init), 2)), ALPHAS[0], ALPHAS[0], True, 0, 0, 0
            err += 1.0
            continue
        anchor = model.spo_anchor()
        # For a large pool the inexpensive positive certificate avoids a numerical near-zero solution.
        zero = model.can_certify_zero(anchor) if len(train) > 2500 else False
        sp_w = np.zeros_like(init)
        chosen = err.argmin(axis=1)
        picked = {}
        for j, lam in enumerate(ALPHAS):
            if f is not None or j == chosen[1]:
                if not zero:
                    sp_w, _, gap = model.solve(anchor, lam, sp_w)
                    maxgap[1] = max(maxgap[1], gap)
                    if np.linalg.norm(sp_w) < 3e-4 and model.can_certify_zero(anchor):
                        zero = True
                        sp_w[:] = 0
                if f is None:
                    picked[1] = sp_w.copy()
                else:
                    err[1, j] += len(val) * spo_loss(
                        val @ sp_w, b[~tr], capacity(len(val), pool_size)
                    )
            if f is not None or j == chosen[0]:
                w, gap, niter = model.ramp(lam, init)
                maxgap[0] = max(maxgap[0], gap)
                maxiter = max(maxiter, niter)
                if f is None:
                    picked[0] = w.copy()
                else:
                    err[0, j] += len(val) * ramp_loss(
                        val @ w, b[~tr], capacity(len(val), pool_size)
                    )
        if f is None:
            return (
                np.column_stack([picked[0], picked[1]]),
                ALPHAS[chosen[0]],
                ALPHAS[chosen[1]],
                zero,
                maxgap[0],
                maxgap[1],
                maxiter,
            )
    raise RuntimeError("unreachable")
