"""Half-weight the within-group grades while retaining each positive cell's membership."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from permute_grades import screen
from reproduce import (
    N_BOOT,
    SEEDS,
    family_bounds,
    field_draw,
    open_bundle,
    read_marker,
    ridge_readouts,
)

FRACTIONS = (20, 1)
TARGETS = ("binary", "half", "full")
COMPARISONS = ((1, 0), (2, 1), (2, 0))


def grade_readouts(x, fluorescence, folds, percent):
    log_y = np.log(np.maximum(fluorescence.astype(float), 0.001))
    h = max(2, (len(x) * percent + 99) // 100)
    ordered = np.sort(log_y)
    cutoff = (ordered[-h] + ordered[-h - 1]) / 2
    positive = log_y > cutoff
    if positive.sum() != h:
        raise ValueError("Tied measurements straddle the midpoint in the BSCCM draw")
    grades = np.maximum(log_y - cutoff, 0)
    grades /= grades[positive].mean()
    _, penalty = ridge_readouts(x, positive[:, None].astype(float), folds)
    centered = x - x.mean(axis=0)
    gram = centered.T @ centered / len(x)
    gram.flat[:: gram.shape[0] + 1] += penalty.item()
    targets = np.column_stack((positive, (positive + grades) / 2, grades))
    return cho_solve(cho_factor(gram), centered.T @ targets / len(x))


def image_marker(task):
    root, source, marker = task
    x, train = read_marker(root, source, source, marker)
    held_x, held = read_marker(root, source, 1 - source, marker)
    truth = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
    blocks, group = np.unique(held["block"], return_inverse=True)
    rng = np.random.default_rng(75011 + 919 * source + marker)
    draws = rng.multinomial(len(blocks), np.full(len(blocks), 1 / len(blocks)), N_BOOT)
    draws = np.vstack((np.ones(len(blocks)), draws)).astype(np.int32)
    rng = np.random.default_rng(610231 + source)
    weights = rng.multinomial(len(SEEDS), np.full(len(SEEDS), 1 / len(SEEDS)), N_BOOT)
    weights = np.vstack((np.ones(len(SEEDS)), weights)) / len(SEEDS)
    total = np.zeros((1 + N_BOOT, len(FRACTIONS), len(TARGETS)))
    with threadpool_limits(1):
        for i, seed in enumerate(SEEDS):
            fit, folds = field_draw(train, seed, marker)
            slopes = [
                grade_readouts(x[fit], train["fluorescence"][fit], folds, q)
                for q in FRACTIONS
            ]
            counts = screen(
                held_x @ np.column_stack(slopes),
                held["ids"],
                truth,
                group.astype(np.int32),
                draws,
            )
            total += weights[:, i, None, None] * counts.reshape(total.shape)
    return total


def summarize(means, pools):
    # means[pool, bootstrap draw, cutoff, target]; draw zero is the observed sample.
    rows, contrasts = [], []
    for p, pool in enumerate(pools):
        for j, q in enumerate(FRACTIONS):
            rows.append((pool, q, *means[p, 0, j]))
    for graded, reference in COMPARISONS:
        diff = means[:, :, :, graded] - means[:, :, :, reference]
        mat = diff.transpose(1, 0, 2).reshape(1 + N_BOOT, -1)
        lo, hi = family_bounds(mat)
        for i, (pool, q) in enumerate((p, q) for p in pools for q in FRACTIONS):
            contrasts.append(
                (pool, q, TARGETS[graded], TARGETS[reference], mat[0, i], lo[i], hi[i])
            )
    return (
        pd.DataFrame(rows, columns=["pool", "upper_percent", *TARGETS]),
        pd.DataFrame(
            contrasts,
            columns=[
                "pool",
                "upper_percent",
                "target",
                "reference",
                "gain",
                "lo",
                "hi",
            ],
        ),
    )


def image_study(inputs, out, jobs):
    with open_bundle(inputs) as (root, markers):
        tasks = [(root, b, j) for b in (0, 1) for j in range(len(markers))]
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            values = np.stack(list(pool.map(image_marker, tasks)))
    means = values.reshape(2, len(markers), 1 + N_BOOT, 2, 3).mean(axis=1)
    yields, effects = summarize(means, ["A to B", "B to A"])
    yields.to_csv(out / "image_yields.csv", index=False)
    effects.to_csv(out / "image_contrasts.csv", index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="study", required=True)
    image_cli = sub.add_parser("image", help="Run on the BSCCMNIST input bundle")
    image_cli.add_argument("inputs", type=Path)
    image_cli.add_argument("--out", type=Path, required=True)
    image_cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    image_study(args.inputs, args.out, args.jobs)
