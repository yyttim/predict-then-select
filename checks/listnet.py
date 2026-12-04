"""Linear top-one ListNet for four ordered expression levels."""

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax


def relevance_levels(y, reference, upper_percent=(20, 10, 5)):
    """Count training-set percentile thresholds crossed by each measurement."""
    ordered = np.sort(reference)
    sizes = np.ceil(len(ordered) * np.asarray(upper_percent) / 100).astype(int)
    cuts = ordered[-np.clip(sizes, 2, len(ordered))]
    return np.searchsorted(np.sort(cuts), y, side="right")


def loss(w, features, target_probs, penalty):
    scores = features @ w
    partition = logsumexp(scores)
    gradient = features.T @ (np.exp(scores - partition) - target_probs) + penalty * w
    return partition - target_probs @ scores + np.sum(penalty * w**2) / 2, gradient


def listnet_readout(x, y, folds, penalties):
    """Select the slope penalty on held source lists; the intercept cancels in a softmax."""
    penalties = np.asarray(penalties)
    errors = np.zeros(len(penalties))
    for fold in [*np.unique(folds), None]:
        train = np.ones(len(y), dtype=bool) if fold is None else folds != fold
        design = np.ascontiguousarray(x[train] - x[train].mean(axis=0))
        grades = relevance_levels(y, y[train])
        eigenvalues, basis = eigh(design.T @ design / len(design), check_finite=False)
        rotated = design @ basis
        w = np.zeros(x.shape[1])
        target = softmax(grades[train])
        if fold is None:
            grid = [errors.argmin()]
        else:
            grid = np.argsort(-penalties)
            valid_x = x[~train] - x[train].mean(axis=0)
            valid_target = softmax(grades[~train])
        for j in grid:
            alpha = penalties[j]
            scale = np.sqrt(np.maximum(eigenvalues, 0) + alpha)
            projected = np.ascontiguousarray(rotated / scale)
            diagonal = alpha / scale**2
            initial = (basis.T @ w) * scale
            result = minimize(
                loss,
                initial,
                args=(projected, target, diagonal),
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 350, "gtol": 5e-7, "ftol": 1e-12, "maxls": 50},
            )
            if not result.success or not np.isfinite(result.fun):
                raise RuntimeError(f"ListNet fit failed: {result.message}")
            w = basis @ (result.x / scale)
            if fold is None:
                return w, alpha
            scores = valid_x @ w
            errors[j] += logsumexp(scores) - valid_target @ scores
    raise ValueError("At least one source fold is required")
