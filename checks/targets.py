"""Test alternative upper-tail label scales and a top-decile logistic baseline."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from reproduce import (
    METHODS as MAIN_TARGETS,
)
from reproduce import (
    N_BOOT,
    SEEDS,
    family_bounds,
    field_draw,
    fluorescence_targets,
    open_bundle,
    read_marker,
    ridge_readouts,
    shortlist_hits,
)

CUTOFFS = (20, 1)
SCALES = ("binary", "log", "raw", "percentile")
TARGET_NAMES = tuple(f"{scale}_{q}" for q in CUTOFFS for scale in SCALES) + (
    "raw",
    "full_log",
    "binary10_ridge",
    "binary10_logistic",
)
LOGIT_GRID = (50, 5, 0.5, 0.05, 0.005, 0.0005, 0.00005)
LOGIT_METHODS = ("quantitative20", "raw", "binary10_ridge", "binary10_logistic")
BASELINE_INDEX = [TARGET_NAMES.index(s) for s in ("log_20", *LOGIT_METHODS[1:])]


def scale_targets(y):
    ordered = np.sort(y)
    rank = (rankdata(y, method="average") - 0.5) / len(y)
    columns = []
    for q in CUTOFFS:
        cutoff = ordered[-max(2, (q * len(y) + 99) // 100)]
        rank_cutoff = rank[y == cutoff][0]
        columns.extend(
            (
                y >= cutoff,
                np.maximum(0, np.log(y) - np.log(cutoff)),
                np.maximum(0, y - cutoff),
                np.maximum(0, rank - rank_cutoff),
            )
        )
    return np.column_stack(columns)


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


def fit_and_screen(task):
    root, source, marker = task
    x, training = read_marker(root, source, source, marker)
    coefs = []
    with threadpool_limits(1):
        for seed in SEEDS:
            take, folds = field_draw(training, seed, marker)
            y = training["fluorescence"][take]
            binary10 = fluorescence_targets(y)[:, MAIN_TARGETS.index("gate10%")]
            targets = np.column_stack([scale_targets(y), y, np.log(y), binary10])
            ridge, _ = ridge_readouts(x[take], targets, folds)
            logistic = logistic_readout(x[take], binary10, folds)
            coefs.append(np.column_stack([ridge, logistic]))

        test, held = read_marker(root, source, 1 - source, marker)
        ids = held["ids"]
        gold = np.lexsort((ids, -held["fluorescence"])).astype(np.int32)
        n_high = (len(ids) + 9) // 10
        high = gold[:n_high]
        truth_ranks = rankdata(held["fluorescence"])
        truth_ranks -= truth_ranks.mean()
        norm_truth = np.linalg.norm(truth_ranks)
        metrics = np.zeros((len(LOGIT_METHODS), 3))
        levels, block = np.unique(held["block"], return_inverse=True)
        n = len(levels)
        rng = np.random.default_rng(75011 + source * 919 + marker)
        draws = rng.multinomial(n, np.full(n, 1 / n), N_BOOT)
        draws = np.vstack([np.ones(n), draws]).astype(np.int32)
        rng = np.random.default_rng(610231 + source)
        n = len(SEEDS)
        multiplicity = rng.multinomial(n, np.full(n, 1 / n), N_BOOT)
        weights = np.vstack([np.ones(n), multiplicity]) / n
        means = np.zeros((N_BOOT + 1, len(TARGET_NAMES)))
        for i, coef in enumerate(coefs):
            scores = test @ coef
            order = np.stack([np.lexsort((ids, -score)) for score in scores.T]).astype(
                np.int32
            )
            counts = shortlist_hits(gold, order, block.astype(np.int32), draws)
            means += weights[:, i, None] * counts
            ranks = rankdata(scores[:, BASELINE_INDEX], axis=0)
            centered = ranks - ranks.mean(axis=0)
            spearman = (truth_ranks @ centered) / (
                norm_truth * np.linalg.norm(centered, axis=0)
            )
            auc = (ranks[high].sum(axis=0) - n_high * (n_high + 1) / 2) / (
                n_high * (len(ids) - n_high)
            )
            metrics += np.column_stack((spearman, auc, counts[0, BASELINE_INDEX]))
    return means, metrics / n


def write_results(macro, metrics, out):
    out.mkdir(parents=True, exist_ok=True)
    cutoffs = macro[:, :, : len(CUTOFFS) * len(SCALES)].reshape(
        2, N_BOOT + 1, len(CUTOFFS), len(SCALES)
    )
    gains = cutoffs[..., 1:] - cutoffs[..., :1]
    rows = []
    for contrast, values in (
        ("gain20", gains[:, :, 0]),
        ("gain1", gains[:, :, 1]),
        ("interaction", gains[:, :, 0] - gains[:, :, 1]),
    ):
        # The two alternatives to log excess form one four-contrast family.
        log_lo, log_hi = family_bounds(values[:, :, 0].T)
        lo, hi = family_bounds(
            values[:, :, 1:].transpose(1, 0, 2).reshape(N_BOOT + 1, 4)
        )
        for b in (0, 1):
            rows.append((b, "log", contrast, values[b, 0, 0], log_lo[b], log_hi[b], 2))
            for ix, scale in enumerate(("raw", "percentile")):
                j = 2 * b + ix
                rows.append((b, scale, contrast, values[b, 0, ix + 1], lo[j], hi[j], 4))
    pd.DataFrame(
        rows, columns=["source", "scale", "contrast", "estimate", "lo", "hi", "family"]
    ).to_csv(out / "label_scales.csv", index=False)
    rows = [
        (b, q, scale, cutoffs[b, 0, j, i])
        for b in (0, 1)
        for j, q in enumerate(CUTOFFS)
        for i, scale in enumerate(SCALES)
    ]
    pd.DataFrame(rows, columns=["source", "upper_pct", "scale", "hits96"]).to_csv(
        out / "label_scale_yields.csv", index=False
    )

    refs = macro[:, :, BASELINE_INDEX]
    # Cross the regression scale with the part of the fluorescence range retained.
    pairs = [
        ("raw_20", "raw"),
        ("log_20", "full_log"),
        ("full_log", "raw"),
        ("log_20", "raw_20"),
    ]
    rows = []
    for target, control in pairs:
        first = macro[:, :, TARGET_NAMES.index(target)]
        second = macro[:, :, TARGET_NAMES.index(control)]
        lower, upper = family_bounds((first - second).T)
        for b in (0, 1):
            rows.append(
                (
                    b,
                    target,
                    control,
                    first[b, 0],
                    second[b, 0],
                    first[b, 0] - second[b, 0],
                    lower[b],
                    upper[b],
                )
            )
    pd.DataFrame(
        rows,
        columns=[
            "source",
            "target",
            "control",
            "target_hits",
            "control_hits",
            "gain",
            "lo",
            "hi",
        ],
    ).to_csv(out / "regression_scale.csv", index=False)
    rows = [
        (b, method, *metrics[b, i])
        for b in (0, 1)
        for i, method in enumerate(LOGIT_METHODS)
    ]
    pd.DataFrame(
        rows, columns=["source", "method", "spearman", "auroc", "hits96"]
    ).sort_values(["source", "method"]).to_csv(
        out / "baseline_metrics.csv", index=False
    )
    delta = (refs[:, :, :1] - refs[:, :, 1:]).transpose(1, 0, 2).reshape(N_BOOT + 1, 6)
    lo, hi = family_bounds(delta)
    rows = [
        (b, m, delta[0, 3 * b + i], lo[3 * b + i], hi[3 * b + i])
        for b in (0, 1)
        for i, m in enumerate(LOGIT_METHODS[1:])
    ]
    pd.DataFrame(
        rows,
        columns=[
            "source",
            "control",
            "quantitative_minus_control",
            "family_lo",
            "family_hi",
        ],
    ).to_csv(out / "logistic_baselines.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs", type=Path, help="screening inputs ZIP or extracted directory"
    )
    parser.add_argument("--out", type=Path, default=Path("reproduced"))
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    with open_bundle(args.inputs) as (root, markers):
        tasks = [(root, b, j) for b in (0, 1) for j in range(len(markers))]
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            values, metrics = zip(*pool.map(fit_and_screen, tasks))
    macro = np.stack(values).reshape(2, len(markers), N_BOOT + 1, -1).mean(axis=1)
    metrics = (
        np.stack(metrics).reshape(2, len(markers), len(LOGIT_METHODS), 3).mean(axis=1)
    )
    write_results(macro, metrics, args.out)
