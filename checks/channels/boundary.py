"""Check how random grades change binary score order across a 96-place boundary."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from reproduce import (
    CUTOFFS,
    SEEDS,
    field_draw,
    fluorescence_targets,
    open_bundle,
    read_marker,
    ridge_readouts,
)


@njit
def tally(mean_scores, influences, grade_variance, shuffled_scores, slots):
    counts = np.zeros((3, 5))
    for i in range(slots):
        for j in range(slots, 2 * slots):
            margin = mean_scores[i] - mean_scores[j]
            if margin <= 0:
                continue
            delta = influences[i] - influences[j]
            variance = grade_variance * (delta @ delta)
            if variance > 0:
                ratio = margin / np.sqrt(variance)
                band = int(ratio >= 1) + int(ratio >= 2)
            else:
                band = 2
            simulated = shuffled_scores[i] - shuffled_scores[j]
            counts[band, 0] += 1
            counts[band, 1] += np.mean(simulated < 0)
            counts[band, 2] += variance / (variance + margin * margin)
            counts[band, 3] += variance
            counts[band, 4] += np.mean((simulated - margin) ** 2)
    return counts


def marker_counts(task):
    root, source, marker, permutations = task
    x, train = read_marker(root, source, source, marker)
    test_x, test = read_marker(root, source, 1 - source, marker)
    result = np.zeros((2, 3, 5))
    with threadpool_limits(1):
        for seed in SEEDS:
            use, fold = field_draw(train, seed, marker)
            design = x[use] - x[use].mean(0)
            labels = fluorescence_targets(train["fluorescence"][use])
            gram = design.T @ design
            for column, percent in enumerate((20, 1)):
                ix = 1 + 2 * CUTOFFS.index(percent)
                gate, excess = labels[:, ix : ix + 2].T
                pos = gate.astype(bool)
                grade = excess[pos] / excess[pos].mean()
                slope, penalty = ridge_readouts(design, gate[:, None], fold)
                score = test_x @ slope[:, 0]
                order = np.lexsort((test["ids"], -score))[:192]
                system = cho_factor(
                    gram + len(design) * penalty.item() * np.eye(gram.shape[0])
                )
                influence = test_x[order] @ cho_solve(system, design[pos].T)
                mean_score = score[order]
                np.testing.assert_allclose(influence.sum(axis=1), mean_score, atol=1e-9)
                rng = np.random.default_rng([72651, int(seed), source, marker, percent])
                assignments = np.stack(
                    [rng.permutation(grade) for _ in range(permutations)]
                )
                shuffled = np.ascontiguousarray(influence @ assignments.T)
                centered = np.ascontiguousarray(
                    influence - influence.mean(axis=1, keepdims=True)
                )
                result[column] += tally(
                    mean_score, centered, grade.var(ddof=1), shuffled, 96
                )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--permutations", type=int, default=128)
    args = parser.parse_args()
    if args.permutations < 1:
        parser.error("--permutations must be positive")
    with open_bundle(args.archive) as (root, markers):
        tasks = [
            (root, b, j, args.permutations) for b in (0, 1) for j in range(len(markers))
        ]
        with ProcessPoolExecutor(args.jobs) as pool:
            all_counts = np.stack(list(pool.map(marker_counts, tasks)))
    by_source = all_counts.reshape(2, len(markers), 2, 3, 5).sum(1)
    rows = []
    for b in (0, 1):
        for col, pct in enumerate((20, 1)):
            for band, (n, flips, bound, exact, observed) in enumerate(
                by_source[b, col]
            ):
                if n:
                    rows.append(
                        (
                            b,
                            pct,
                            ("below_1", "1_to_2", "at_least_2")[band],
                            int(n),
                            flips / n,
                            bound / n,
                            exact / n,
                            observed / n,
                        )
                    )
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        rows,
        columns=[
            "source",
            "upper_percent",
            "margin_in_shuffle_sd",
            "pairs",
            "fraction_reversed",
            "mean_upper_bound",
            "predicted_variance",
            "observed_mean_squared_change",
        ],
    ).to_csv(args.out / "boundary_margins.csv", index=False)


if __name__ == "__main__":
    main()
