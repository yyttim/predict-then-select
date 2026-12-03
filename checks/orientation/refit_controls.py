"""Four-orientation classifiers and top-one ListNet readouts."""

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax

from checks.listnet import loss as top_one_loss
from checks.listnet import relevance_levels
from checks.objective_families import targets
from checks.ranknet import gate
from checks.targets import LOGIT_GRID
from reproduce import PENALTIES


def binary_loss(theta, x, y, penalty):
    w, bias = theta[:-1], theta[-1]
    score = x @ w + bias
    residual = expit(score) - y
    value = (np.logaddexp(0, score) - y * score).mean() + (penalty * w * w).sum() / 2
    return value, np.r_[x.T @ residual / len(x) + penalty * w, residual.mean()]


def category_path(
    rotated, eigen, basis, outcomes, loss, penalties, indices, prevalence, bias
):
    """Warm-start each successive penalty in the eigenbasis of the four-view design."""
    binary = loss is binary_loss
    factor = prevalence * (1 - prevalence) if binary else 1.0
    w = np.zeros(rotated.shape[1])
    for i in indices:
        if not binary or 0 < prevalence < 1:
            penalty = penalties[i]
            scale = np.sqrt(np.maximum(0, eigen) * factor + penalty)
            design = np.ascontiguousarray(rotated / scale)
            start = np.r_[w * scale, bias] if binary else w * scale
            solution = minimize(
                loss,
                start,
                args=(design, outcomes, penalty / scale**2),
                jac=True,
                method="L-BFGS-B",
                options={
                    "maxiter": 850,
                    "gtol": 1e-7 if binary else 5e-7,
                    "ftol": 1e-13,
                    "maxls": 50,
                },
            )
            if not solution.success or not np.isfinite(solution.fun):
                raise RuntimeError(
                    f"Four-view fit failed at penalty {penalty}: {solution.message}"
                )
            if binary:
                w, bias = solution.x[:-1] / scale, solution.x[-1]
            else:
                w = solution.x / scale
        yield i, basis @ w, bias


def fit_logistic(views, mean, y, folds):
    """Fit the logistic loss on the four views, selecting its penalty on cell-level scores."""
    errors = np.zeros(len(LOGIT_GRID))
    for split in (*np.unique(folds), None):
        train = folds != split if split is not None else np.ones(len(y), dtype=bool)
        _, high = targets(y, y[train])
        labels = np.tile(high[train].astype(float), len(views))
        design = np.concatenate([x[train] for x in views])
        center = design.mean(axis=0)
        centered = design - center
        eig, basis = eigh(centered.T @ centered / len(design), check_finite=False)
        rotated = centered @ basis
        prevalence = labels.mean()
        n_high = high[train].sum()
        if 0 < prevalence < 1:
            bias = np.log(prevalence / (1 - prevalence))
        else:
            bias = np.log((n_high + 0.5) / (train.sum() - n_high + 0.5))
        grid = [errors.argmin()] if split is None else range(len(LOGIT_GRID))
        for i, slope, intercept in category_path(
            rotated, eig, basis, labels, binary_loss, LOGIT_GRID, grid, prevalence, bias
        ):
            if split is None:
                return slope
            score = (mean[~train] - center) @ slope + intercept
            errors[i] += (np.logaddexp(0, score) - high[~train] * score).sum()
    raise ValueError("A source sample with spatial folds is required")


def bounded_excess(y, reference):
    """Calibrate log excess by its mean above the training cutoff."""
    cutoff = gate(reference)
    log_cut = np.log(max(cutoff, 0.001))
    positive = np.log(np.maximum(reference[reference > cutoff], 0.001)) - log_cut
    positive = positive[positive > 0]
    if not len(positive):
        return np.zeros(len(y))
    magnitude = np.maximum(0, np.log(np.maximum(y, 0.001)) - log_cut)
    return -np.expm1(-magnitude / positive.mean())


def fit_listnet(views, mean, y, folds):
    """Fit identical four-view models to four grades or bounded log excess."""
    errors = np.zeros((2, len(PENALTIES)))
    for fold in (*np.unique(folds), None):
        train = folds != fold if fold is not None else np.ones(len(y), dtype=bool)
        reference = y[train]
        labels = (relevance_levels(y, reference), 3 * bounded_excess(y, reference))
        design = np.vstack([v[train] for v in views])
        center = design.mean(axis=0)
        x = np.ascontiguousarray(design - center)
        eigen, basis = eigh(x.T @ x / len(x), check_finite=False)
        rotated = x @ basis
        weights = []
        for i, label in enumerate(labels):
            targets = softmax(np.tile(label[train], len(views)))
            path = [errors[i].argmin()] if fold is None else np.argsort(-PENALTIES)
            for j, w, _ in category_path(
                rotated, eigen, basis, targets, top_one_loss, PENALTIES, path, 1.0, 0.0
            ):
                if fold is None:
                    weights.append(w)
                else:
                    scores = (mean[~train] - center) @ w
                    errors[i, j] += logsumexp(scores) - softmax(label[~train]) @ scores
        if fold is None:
            return np.column_stack(weights)
