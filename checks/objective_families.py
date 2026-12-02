"""Fit regression, classification and pairwise ranking on matched cell screens."""

import numpy as np
from scipy.linalg import eigh
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from checks.capacity import pool_cutoffs, ranked_precision
from checks.ranknet import fit_ranknet
from checks.targets import LOGIT_GRID, logistic_path
from reproduce import (
    N_BOOT,
    PENALTIES,
    SEEDS,
    field_draw,
    paired_resamples,
    read_marker,
)

DIMENSIONS = (8, 128)
FIELD_BUDGETS = (16, 64, 256, 1024, -1)
METHODS = ("raw", "classify10", "RankNet", "RankNet20", "Z20")
CONVENTIONAL = ("raw", "classify10", "RankNet")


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
    """Tune raw-fluorescence MSE, upper-fifth log-excess MSE and binary cross-entropy on source folds."""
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


def family_slopes(x, y, folds):
    raw, logistic, graded = pointwise_slopes(x, y, folds)
    all_pairs, _ = fit_ranknet(x, y, folds)
    upper_pairs, _ = fit_ranknet(x, y, folds, upper=True)
    return np.column_stack([raw, logistic, all_pairs, upper_pairs, graded])


def screen(task, methods=METHODS, fit=family_slopes):
    root, marker, budget = task
    source = 1
    x, train = read_marker(root, 1, marker)
    test, held = read_marker(root, 0, marker)
    gold = np.lexsort((held["ids"], -held["fluorescence"]))
    rank = np.argsort(gold)
    block, draws, weights = paired_resamples(held, source, marker, len(SEEDS))
    _, boundary, remainder = pool_cutoffs(gold, block, draws)
    quota = np.full((N_BOOT + 1, 1), 96, dtype=np.int32)
    n_fields = len(np.unique(train["field"][train["fit"]]))
    full = budget < 0 or budget >= n_fields
    panel = np.zeros((N_BOOT + 1, len(DIMENSIONS), len(methods)))
    correlations = []
    truth_ranks = rankdata(held["fluorescence"])
    seeds = [103] if full else SEEDS
    with threadpool_limits(1):
        for i, seed in enumerate(seeds):
            sample, folds = field_draw(train, seed, marker, None if full else budget)
            y = train["fluorescence"][sample]
            for size_index, size in enumerate(DIMENSIONS):
                xx = x[sample, :size]
                slopes = fit(xx, y, folds)
                scores = test[:, :size] @ slopes
                if (budget, size) in ((16, 8), (-1, 128)):
                    for method in ("raw", "Z20"):
                        if method not in methods:
                            continue
                        prediction = scores[:, methods.index(method)]
                        rho = np.corrcoef(truth_ranks, rankdata(prediction))[0, 1]
                        correlations.append((source, marker, budget, size, method, rho))
                orders = np.stack([np.lexsort((held["ids"], -s)) for s in scores.T])
                precision = ranked_precision(
                    block[orders], rank[orders], draws, quota, boundary, remainder
                )
                hits = np.rint(precision[:, :, 0] * 96 / 100)
                panel[:, size_index] += hits if full else hits * weights[:, i, None]
    return marker, budget, panel, correlations
