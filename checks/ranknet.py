"""Numerically evaluate the unweighted all-informative-pairs RankNet objective."""

from functools import lru_cache

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.special import expit

LOG2 = np.log(2.0)
PENALTIES = np.array([5.0, 0.5, 0.05, 0.005, 0.0005])


@lru_cache(maxsize=120)
def kernels(length, step):
    size = next_fast_len(3 * length - 2)
    t = np.arange(1 - length, length, dtype=float) * step
    soft = np.logaddexp(0.0, t) - t / 2
    grad = expit(t) - 0.5
    return size, rfft(np.stack([soft, grad]), size)


def symmetric(scores, step):
    """Half the ordered-pair sum of log(2cosh(delta/2)) and its score gradient."""
    # Cubic interpolation places each score on four grid points. A convolution
    # then sums the same smooth function of every pair of scores.
    u = (scores - scores.min()) / step
    base = u.astype(np.int64)
    t = u - base
    tm1 = t - 1.0
    tm2 = t - 2.0
    tp = t + 1.0
    weights = [
        -t * tm1 * tm2 / 6,
        tp * tm1 * tm2 / 2,
        -tp * t * tm2 / 2,
        tp * t * tm1 / 6,
    ]
    size = base.max() + 4
    mass = sum(
        np.bincount(base + i, weights=w, minlength=size) for i, w in enumerate(weights)
    )
    fft_size, kernel = kernels(int(size), step)
    pot, deriv = irfft(kernel * rfft(mass, fft_size), fft_size)[
        :, size - 1 : 2 * size - 1
    ]
    grad = sum(w * deriv[base + i] for i, w in enumerate(weights))
    return 0.5 * (pot @ mass), grad


class PairLogistic:
    """Pair loss for strictly ordered labels, averaged over informative pairs.

    softplus(-d) = log(2 cosh(d/2)) - d/2. The first term is symmetric
    in the two scores; the second is a linear function of label midranks.
    """

    def __init__(self, y, step=0.08):
        self.step = step
        n = len(y)
        _, groups, sizes = np.unique(y, return_inverse=True, return_counts=True)
        lower = np.r_[0, np.cumsum(sizes)[:-1]]
        self.count = int(sizes @ lower)
        self.linear = (2 * lower[groups] + sizes[groups] - n) / (2 * max(self.count, 1))
        self.n = n
        order = np.argsort(groups, kind="stable")
        tie_left = []
        tie_right = []
        self.large_ties = []
        for size in np.unique(sizes[sizes > 1]):
            offsets = lower[sizes == size]
            if size > 32:
                self.large_ties.extend(order[k : k + size] for k in offsets)
            else:
                i, j = np.triu_indices(size, 1)
                tie_left.append(order[offsets[:, None] + i].ravel())
                tie_right.append(order[offsets[:, None] + j].ravel())
        self.tie_left = np.concatenate(tie_left) if tie_left else np.empty(0, dtype=int)
        self.tie_right = (
            np.concatenate(tie_right) if tie_right else np.empty(0, dtype=int)
        )
        self.large_n = sum(map(len, self.large_ties))

    def __call__(self, s):
        if not self.count:
            return 0.0, np.zeros_like(s)
        h, d = symmetric(s, self.step)
        h -= (self.n - self.large_n) * 0.5 * LOG2
        for ids in self.large_ties:
            value, g = symmetric(s[ids], self.step)
            h -= value
            d[ids] -= g
        if self.tie_left.size:
            gap = s[self.tie_left] - s[self.tie_right]
            h -= np.sum(np.logaddexp(0.0, gap) - gap / 2)
            v = expit(gap) - 0.5
            d -= np.bincount(self.tie_left, weights=v, minlength=self.n)
            d += np.bincount(self.tie_right, weights=v, minlength=self.n)
        return h / self.count - np.dot(self.linear, s), d / self.count - self.linear


def train_path(x, ranker, penalties=PENALTIES):
    """Separate pair-logistic ridge solutions warm-started from strongest penalty."""
    if not ranker.count:
        return np.zeros((x.shape[1], len(penalties)))
    x = x - x.mean(axis=0)
    eig, basis = eigh(x.T @ x / len(x), check_finite=False)
    z = np.ascontiguousarray(x @ basis)
    orig = np.zeros(x.shape[1])
    fits = []
    for p in penalties:
        scale = np.sqrt(np.maximum(eig, 0) * 0.5 + p)

        def loss(theta, scale, p):
            w = theta / scale
            value, grad = ranker(z @ w)
            return value + 0.5 * p * (w @ w), (z.T @ grad + p * w) / scale

        opt = minimize(
            loss,
            orig * scale,
            args=(scale, p),
            method="L-BFGS-B",
            jac=True,
            options={"gtol": 5e-7, "ftol": 5e-12, "maxiter": 250, "maxls": 36},
        )
        if opt.nit >= 250 and np.max(np.abs(opt.jac)) > 1e-4:
            opt = minimize(
                loss,
                opt.x,
                args=(scale, p),
                method="L-BFGS-B",
                jac=True,
                options={"gtol": 5e-7, "ftol": 5e-12, "maxiter": 1000, "maxls": 36},
            )
        if not np.isfinite(opt.fun) or np.max(np.abs(opt.jac)) > 1e-4:
            raise RuntimeError(
                f"Pairwise optimizer: {opt.message}; gradient={max(abs(opt.jac))}"
            )
        orig = opt.x / scale
        fits.append(basis @ orig)
    return np.column_stack(fits)


def upper_labels(y, cut):
    return np.maximum(y - cut, 0.0)


def gate(y):
    index = max(0, len(y) - max(2, (len(y) * 20 + 99) // 100))
    return np.partition(y, index)[index]


def fit_ranknet(x, y, folds, upper=False, step=0.08):
    """Tune by held-source pair loss (size-weighted mean over held spatial folds)."""
    errors = np.zeros(len(PENALTIES))
    for f in np.unique(folds):
        tr, va = folds != f, folds == f
        yy = upper_labels(y, gate(y[tr])) if upper else y
        val = PairLogistic(yy[va], step)
        if not val.count:
            continue
        slopes = train_path(x[tr], PairLogistic(yy[tr], step))
        pred = x[va] @ slopes
        errors += va.sum() * np.array([val(v)[0] for v in pred.T])
    p = PENALTIES[errors.argmin()]
    yy = upper_labels(y, gate(y)) if upper else y
    return train_path(x, PairLogistic(yy, step), [p])[:, 0], p
