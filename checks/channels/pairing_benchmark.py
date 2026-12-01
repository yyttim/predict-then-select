"""Compare two ways of retaining half the grade signal with ordinary regression."""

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
    family_bounds,
    field_draw,
    fluorescence_targets,
    open_bundle,
    paired_resamples,
    read_marker,
    ridge_readouts,
)


def one_marker(task):
    root, source, marker = task
    x, train = read_marker(root, source, source, marker)
    held_x, held = read_marker(root, source, 1 - source, marker)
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


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    with open_bundle(args.inputs) as (root, markers):
        tasks = [(root, source, j) for source in (0, 1) for j in range(len(markers))]
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            raw = np.stack(list(pool.map(one_marker, tasks)))
    means = raw.reshape(2, len(markers), N_BOOT + 1, 3).mean(1).transpose(1, 0, 2)
    gaps = means[:, :, 1:] - means[:, :, :1]
    lo, hi = family_bounds(gaps.reshape(N_BOOT + 1, 4))
    rows = []
    for s in (0, 1):
        for j, name in enumerate(("paired_half_weight", "partial_reassignment")):
            col = 2 * s + j
            rows.append(
                (
                    s,
                    name,
                    means[0, s, 0],
                    means[0, s, j + 1],
                    gaps[0, s, j],
                    lo[col],
                    hi[col],
                )
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        rows, columns=["source", "method", "raw_hits", "hits", "gain", "lo", "hi"]
    ).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
