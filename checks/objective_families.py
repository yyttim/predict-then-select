"""Fit pointwise readouts to training-defined fluorescence targets."""

import numpy as np
from scipy.linalg import eigh

from checks.targets import LOGIT_GRID, logistic_path
from reproduce import PENALTIES


def targets(y, reference):
    """Apply gates determined from training-side fluorescence to any sample."""
    ordered = np.sort(reference)
    cut10, cut20 = (
        ordered[-min(len(ordered), max(2, (q * len(ordered) + 99) // 100))]
        for q in (10, 20)
    )
    excess = np.maximum(0, np.log(np.maximum(y, 0.001)) - np.log(max(cut20, 0.001)))
    return np.column_stack([y, excess]), y >= cut10


def pointwise_slopes(x, y, folds):
    """Tune raw-fluorescence MSE, upper-tail log-excess MSE and binary cross-entropy on source folds."""
    ridge_error = np.zeros((len(PENALTIES), 2))
    logistic_error = np.zeros(len(LOGIT_GRID))
    for fold in (*np.unique(folds), None):
        train = np.ones(len(x), dtype=bool) if fold is None else folds != fold
        response, binary = targets(y, y[train])
        center = x[train].mean(axis=0)
        mean = response[train].mean(axis=0)
        centered = x[train] - center
        eig, vec = eigh(centered.T @ centered / train.sum(), check_finite=False)
        covariance = vec.T @ (centered.T @ (response[train] - mean)) / train.sum()
        if fold is None:
            ridge_penalties = PENALTIES[ridge_error.argmin(axis=0)]
            ridge = vec @ (covariance / (eig[:, None] + ridge_penalties))
            logistic_penalty = LOGIT_GRID[logistic_error.argmin()]
            logistic = logistic_path(
                x, binary, [logistic_penalty], max_iterations=3000
            )[0][0]
            return ridge[:, 0], logistic, ridge[:, 1]
        validation = (x[~train] - center) @ vec
        for i, penalty in enumerate(PENALTIES):
            prediction = validation @ (covariance / (eig[:, None] + penalty)) + mean
            ridge_error[i] += np.square(prediction - response[~train]).sum(axis=0)
        fits = logistic_path(x[train], binary[train], LOGIT_GRID, max_iterations=3000)
        for i, (slope, bias) in enumerate(fits):
            score = x[~train] @ slope + bias
            logistic_error[i] += np.sum(np.logaddexp(0, score) - binary[~train] * score)
