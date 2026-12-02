"""Compare two ways of retaining half the grade signal with raw-fluorescence MSE regression."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from checks.channels.partial_pairing import partial_assignments
from permute_grades import screen
from reproduce import (
    CUTOFFS,
    N_BOOT,
    SEEDS,
    field_draw,
    fluorescence_targets,
    open_bundle,
    paired_resamples,
    read_marker,
    ridge_readouts,
)


def one_marker(task):
    root, marker = task
    source = 1
    x, train = read_marker(root, 1, marker)
    held_x, held = read_marker(root, 0, marker)
    gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
    blocks, copies, weights = paired_resamples(held, source, marker, len(SEEDS))
    means = np.zeros((N_BOOT + 1, 3))
    gate_col = 1 + 2 * CUTOFFS.index(20)
    with threadpool_limits(1):
        for i, seed in enumerate(SEEDS):
            take, fold = field_draw(train, seed, marker)
            labels = fluorescence_targets(train["fluorescence"][take])
            design = x[take] - x[take].mean(0)
            raw_gate, penalties = ridge_readouts(design, labels[:, [0, gate_col]], fold)
            positive = labels[:, gate_col].astype(bool)
            grades = labels[positive, gate_col + 1]
            grades = grades / grades.mean()
            gram = design.T @ design
            gram.flat[:: len(gram) + 1] += len(design) * penalties[1]
            ridge_map = cho_solve(cho_factor(gram), design[positive].T)
            # Same half-strength assignments as the measured pairing curve.
            rng = np.random.default_rng([72451, source, marker, seed, 20, 2])
            partial = partial_assignments(grades, 0.5, 128, rng)
            paired = (1 + grades) / 2
            slopes = np.column_stack(
                (raw_gate[:, 0], ridge_map @ paired, ridge_map @ partial)
            )
            hits = screen(held_x @ slopes, held["ids"], gold, blocks, copies)
            summary = np.column_stack((hits[:, 0], hits[:, 1], hits[:, 2:].mean(1)))
            means += weights[:, i, None] * summary
    return means


def summarize(fits, out):
    means = np.mean(fits, axis=0)
    names = ("raw", "paired_half_weight", "partial_reassignment")
    np.savez_compressed(out / "pairing_resamples.npz", hits=means, methods=names)
    rows = [
        (1, name, means[0, 0], means[0, j], means[0, j] - means[0, 0])
        for j, name in enumerate(names[1:], 1)
    ]
    pd.DataFrame(rows, columns=["source", "method", "raw_hits", "hits", "gain"]).to_csv(
        out / "pairing_benchmark.csv", index=False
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
        tasks = [(root, j) for j in range(len(markers))]
        fits = list(pool.map(one_marker, tasks))
    summarize(fits, args.out)


if __name__ == "__main__":
    main()
