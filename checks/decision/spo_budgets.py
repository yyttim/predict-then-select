"""Uniform-oracle binary SPO+ at nested label budgets and on all source fields."""

import argparse
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning, linprog
from threadpoolctl import threadpool_limits

from reproduce import (
    SEEDS,
    open_bundle,
    paired_resamples,
    read_marker,
    shortlist_hits,
)

from .loss import ALPHAS, capacity, solve_majorant
from .spo import choose, loss, negative_only
from .spo_study import WIDE
from .study import BUDGETS, set_and_folds

NAMES = ("spo_original", "spo_wide", "binary10_ridge", "quantitative20")
GRID_NAMES = NAMES[:2]
CONTROLS = NAMES[2:]


def zero_certificate(x, high, k):
    """Residual of a feasible capped convex combination; None if none is found."""
    negative = x[~high]
    if len(negative) < k:
        return None
    target = np.r_[x[high].mean(axis=0), 1.0]
    order = np.random.default_rng(830).permutation(len(negative))
    subsets = [
        order[:size] for size in np.unique(np.minimum([1536, 4096], len(negative)))
    ]
    if len(negative) > 4096:
        # Look for a certificate in a subset, then check it in the original coordinates.
        centered = negative - negative.mean(axis=0)
        cov = centered.T @ centered / len(centered)
        cov.flat[:: len(cov) + 1] += 1e-4
        direction = np.linalg.solve(cov, target[:-1] - negative.mean(axis=0))
        near = np.argsort(-(centered @ direction))
        subsets.extend((np.union1d(order[:700], near[:700]), order))
    for selected in subsets:
        rows = negative[selected]
        size = len(rows)
        matrix = np.vstack((rows.T, np.ones(size)))
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Unrecognized options detected",
                category=OptimizeWarning,
            )
            options = {"primal_feasibility_tolerance": 1e-9, "threads": 1}
            # On retry, use the thread count of the existing HiGHS scheduler.
            for _ in range(2):
                result = linprog(
                    np.zeros(size),
                    A_eq=matrix,
                    b_eq=target,
                    bounds=(0, 1 / k),
                    method="highs-ipm",
                    options=options,
                )
                if result.status != 4:
                    break
                options.pop("threads", None)
        if not result.success:
            continue
        weights = np.clip(result.x, 0, 1 / k)
        # Repair the equality residual using strictly interior weights only.
        free = (weights > 1e-8 / k) & (weights < (1 - 1e-8) / k)
        if free.any():
            correction = np.linalg.lstsq(
                matrix[:, free], target - matrix @ weights, rcond=None
            )[0]
            weights[free] += correction
        error = max(
            np.max(np.abs(matrix @ weights - target)),
            -weights.min(),
            weights.max() - 1 / k,
        )
        if error <= 1e-10:
            return float(error)
    return None


def negative_face(centered_negatives, k):
    """Unit-penalty direction when every augmented winner is negative."""
    n, d = centered_negatives.shape
    empty = np.empty(0, dtype=int)
    # On this face the nonconstant part of the loss is homogeneous. Solving at
    # a smaller penalty magnifies a weak nonzero direction without changing it.
    # Strong convexity bounds its error by sqrt(2 * unit-scale dual gap).
    for penalty in (1.0, 0.001, 0.000001, 0.000000001):
        weight, _, gap = solve_majorant(
            centered_negatives,
            np.zeros(n),
            empty,
            k,
            penalty,
            np.zeros(n),
            anchor=np.zeros(d),
        )
        direction = penalty * weight
        norm = np.linalg.norm(direction)
        if norm == 0:
            continue
        delta = np.partition(centered_negatives @ (direction / norm), -k)[-k:].mean()
        error = np.sqrt(2 * penalty * gap)
        if delta < 0 and error <= 0.02 * norm:
            return direction, penalty * gap
    raise ArithmeticError(
        "Could not resolve the nonzero capped-hull separation direction"
    )


def solve_path(x, y, k, penalties):
    high = y > 0
    if not high.any() or high.all():
        return np.zeros((x.shape[1], len(penalties))), True, 0.0, 0.0
    k = min(k, int(high.sum()))
    certificate = zero_certificate(x, high, k)
    if certificate is not None:
        return np.zeros((x.shape[1], len(penalties))), True, certificate, 0.0
    weights = []
    max_gap = 0.0
    centered = x - x[high].mean(axis=0)
    terminal = negative_face(centered[~high], k) if (~high).sum() >= k else None
    for alpha in penalties:
        if terminal is not None and negative_only(x @ (terminal[0] / alpha), y, k):
            weight = terminal[0] / alpha
            gap = terminal[1] / alpha
            if gap <= 8e-6:
                weights.append(weight)
                max_gap = max(max_gap, gap)
                continue
        weight, primal, gap = solve_majorant(
            centered,
            y,
            np.empty(0, dtype=int),
            k,
            alpha,
            np.zeros(len(x)),
            anchor=np.zeros(x.shape[1]),
        )
        actual = loss(x @ weight, y, k) + alpha * (weight @ weight) / 2
        np.testing.assert_allclose(actual, primal, atol=1e-8)
        weights.append(weight)
        max_gap = max(max_gap, gap)
    return np.column_stack(weights), False, 0.0, max_gap


def budget_fit(x, y, folds, target):
    native = np.zeros(len(WIDE))
    max_residual = max_gap = 0.0
    for fold in range(3):
        train = folds != fold
        valid = ~train
        weight, _, residual, gap = solve_path(
            x[train], y[train], capacity(train.sum(), target), WIDE
        )
        k = capacity(valid.sum(), target)
        for i, score in enumerate((x[valid] @ weight).T):
            native[i] += valid.sum() * loss(score, y[valid], k)
        max_residual, max_gap = max(residual, max_residual), max(gap, max_gap)
    offset = len(WIDE) - len(ALPHAS)
    indices = [offset + np.argmin(native[offset:]), np.argmin(native)]
    alphas = tuple(WIDE[i] for i in indices)
    weight, zero, residual, gap = solve_path(
        x, y, capacity(len(y), target), sorted(set(alphas), reverse=True)
    )
    fitted_alphas = sorted(set(alphas), reverse=True)
    return weight[:, [fitted_alphas.index(a) for a in alphas]], (
        *alphas,
        zero,
        residual,
        max(residual, max_residual),
        max(gap, max_gap),
    )


def constant_yield(pool_sizes, k=96):
    """Exact expectation under uniformly breaking a complete tie in each resampled pool."""
    sizes = np.asarray(pool_sizes)
    return np.minimum(k, sizes) * ((sizes + 9) // 10) / sizes


def fit_marker(task):
    root, j, name, fields = task
    x, tr = read_marker(root, 1, j)
    test, held = read_marker(root, 0, j)
    order = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
    seeds = SEEDS if fields > 0 else [103]
    blocks, copies, weights = paired_resamples(held, 1, j, len(seeds))
    tied = constant_yield(copies @ np.bincount(blocks))
    hits = np.zeros((len(copies), 2))
    rows = []
    with threadpool_limits(1):
        for i, seed in enumerate(seeds):
            take, folds = set_and_folds(tr, seed, j, fields)
            y = tr["fluorescence"][take]
            binary = (y >= np.sort(y)[-max(2, (len(y) + 9) // 10)]).astype(float)
            if fields == 64:
                slopes = []
                for grid in (ALPHAS, WIDE):
                    w, _ = choose(
                        x[take], binary, tr["ids"][take], folds, len(order), grid
                    )
                    slopes.append(w[:, 0])
                slopes = np.column_stack(slopes)
            else:
                slopes, _ = budget_fit(x[take], binary, folds, len(order))
            scores = test @ slopes
            ranked = np.stack([np.lexsort((held["ids"], -v)) for v in scores.T]).astype(
                np.int32
            )
            counts = shortlist_hits(order, ranked, blocks, copies).astype(float)
            zeros = np.ptp(scores, axis=0) == 0
            counts[:, zeros] = tied[:, None]
            hits += weights[:, i, None] * counts
            rows.append((1, name, fields, int(seed), bool(zeros[0]), *counts[0]))
    return fields, rows, hits


def summarize(fits, out):
    cases = [r for _, rows, _ in fits for r in rows]
    pd.DataFrame(
        cases,
        columns=[
            "source",
            "marker",
            "fields",
            "seed",
            "constant",
            "spo_original",
            "spo_wide",
        ],
    ).to_csv(out / "spo_lists.csv", index=False)
    for budget in BUDGETS:
        hits = np.mean([h for n, _, h in fits if n == budget], axis=0)
        np.savez_compressed(
            out / f"spo_resamples_{budget}.npz", hits=hits, methods=GRID_NAMES
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (
        open_bundle(args.inputs) as (root, markers),
        ProcessPoolExecutor(max_workers=args.jobs) as pool,
    ):
        tasks = [
            (root, j, name, fields)
            for fields in BUDGETS
            for j, name in enumerate(markers)
        ]
        fits = list(pool.map(fit_marker, tasks))
    summarize(fits, args.out)


if __name__ == "__main__":
    main()
