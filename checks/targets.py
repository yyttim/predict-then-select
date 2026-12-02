"""Test alternative upper-tail label scales and a top-decile logistic baseline."""

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.special import expit

LOGIT_GRID = (50, 5, 0.5, 0.05, 0.005, 0.0005, 0.00005)


def logistic_path(x, y, penalties, max_iterations=650):
    """Warm-start ridge-penalized Bernoulli fits; the intercept is unpenalized."""
    center = x.mean(axis=0)
    centered = x - center
    n = len(x)
    prevalence = y.mean()
    if not 0 < prevalence < 1:
        # A one-class fold contributes the same validation loss for every penalty.
        bias = np.log((y.sum() + 0.5) / (n - y.sum() + 0.5))
        return [(np.zeros(x.shape[1]), bias) for _ in penalties]
    eigenvalues, basis = eigh(centered.T @ centered / n, check_finite=False)
    design = centered @ basis
    w = np.zeros(x.shape[1])
    bias = np.log(prevalence / (1 - prevalence))
    fits = []

    def value_gradient(theta, scale, penalty):
        slope = theta[:-1] / scale
        score = design @ slope + theta[-1]
        error = expit(score) - y
        loss = np.mean(np.logaddexp(0, score) - y * score)
        grad = (design.T @ error / n + penalty * slope) / scale
        return loss + 0.5 * penalty * (slope @ slope), np.r_[grad, error.mean()]

    for penalty in penalties:
        # Rotate and rescale the coordinates to condition the optimization.
        scale = np.sqrt(
            prevalence * (1 - prevalence) * np.maximum(eigenvalues, 0) + penalty
        )

        optimum = minimize(
            value_gradient,
            np.r_[w * scale, bias],
            args=(scale, penalty),
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": max_iterations},
        )
        if not optimum.success or np.max(np.abs(optimum.jac)) > 3e-5:
            raise RuntimeError(
                f"Logistic fit failed at penalty {penalty}: {optimum.message}"
            )
        w, bias = optimum.x[:-1] / scale, optimum.x[-1]
        slope = basis @ w
        fits.append((slope, bias - center @ slope))
    return fits


def logistic_readout(x, binary, folds, max_iterations=650):
    errors = np.zeros(len(LOGIT_GRID))
    for fold in range(3):
        train = folds != fold
        for i, (slope, intercept) in enumerate(
            logistic_path(x[train], binary[train], LOGIT_GRID, max_iterations)
        ):
            score = x[~train] @ slope + intercept
            errors[i] += np.sum(np.logaddexp(0, score) - binary[~train] * score)
    penalty = LOGIT_GRID[errors.argmin()]
    return logistic_path(x, binary, [penalty], max_iterations)[0][0]
