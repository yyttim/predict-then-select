"""Compare the measured intensity pairing with shuffled labels at a common ridge penalty."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from reproduce import (
    CUTOFFS,
    N_BOOT,
    SEEDS,
    family_bounds,
    field_draw,
    fluorescence_targets,
    open_bundle,
    read_marker,
    ridge_readouts,
)
from verify_network import count_lists


def shuffled_targets(flag, excess, fields, rng, within_field):
    high = np.flatnonzero(flag)
    h = len(high)
    grades = excess.astype(float) / excess[high].mean()
    if within_field:
        targets = np.column_stack((flag, grades, np.tile(grades[:, None], (1, 96))))
        for field in np.unique(fields[high]):
            group = high[fields[high] == field]
            if len(group) > 1:
                orders = np.argsort(rng.random((96, len(group))), axis=1)
                targets[group, 2:] = grades[group][orders].T
        return targets
    rounds = (64 + h - 1) // h
    targets = np.zeros((len(flag), 2 + rounds * h))
    targets[:, 0] = flag
    targets[:, 1] = grades
    for r in range(rounds):
        cells = rng.permutation(high)
        values = rng.permutation(grades[high])
        for offset in range(h):
            targets[cells, 2 + r * h + offset] = np.roll(values, offset)
    return targets


def screen(scores, ids, truth, groups, draws):
    # A short prefix usually fills all 96 slots even after resampling fields.
    orders = np.stack([np.lexsort((ids, -v)) for v in scores.T]).astype(np.int32)
    width = min(len(ids), 512)
    while True:
        try:
            return count_lists(truth, orders[:, :width], groups, draws)
        except ValueError:
            if width == len(ids):
                raise
            width = min(len(ids), 2 * width)


def marker_result(task):
    root, b, j = task
    x, train = read_marker(root, b, b, j)
    xt, test = read_marker(root, b, 1 - b, j)
    gold = np.lexsort((test["ids"], -test["fluorescence"])).astype(np.int32)
    blocks, group = np.unique(test["block"], return_inverse=True)
    target_rng = np.random.default_rng(75011 + 919 * b + j)
    draws = target_rng.multinomial(
        len(blocks), np.full(len(blocks), 1 / len(blocks)), N_BOOT
    )
    draws = np.vstack((np.ones(len(blocks)), draws)).astype(np.int32)
    source_rng = np.random.default_rng(610231 + b)
    mult = source_rng.multinomial(
        len(SEEDS), np.full(len(SEEDS), 1 / len(SEEDS)), N_BOOT
    )
    weights = np.vstack((np.ones(len(SEEDS)), mult)) / len(SEEDS)
    means = np.zeros((N_BOOT + 1, 2, 2, 3))
    with threadpool_limits(1):
        for i, seed in enumerate(SEEDS):
            fit, fold = field_draw(train, seed, j)
            base = fluorescence_targets(train["fluorescence"][fit])
            z = x[fit] - x[fit].mean(0)
            gram = z.T @ z / len(z)
            for jcut, percent in enumerate((20, 1)):
                index = 1 + 2 * CUTOFFS.index(percent)
                gate, grades = base[:, index : index + 2].T
                _, penalty = ridge_readouts(z, gate[:, None], fold)
                system = cho_factor(gram + penalty.item() * np.eye(gram.shape[0]))
                for scope, local in enumerate((False, True)):
                    rng = np.random.default_rng([19831, b, j, seed, percent])
                    labels = shuffled_targets(
                        gate, grades, train["field"][fit], rng, local
                    )
                    slopes = cho_solve(system, z.T @ labels / len(z))
                    counts = screen(
                        xt @ slopes, test["ids"], gold, group.astype(np.int32), draws
                    )
                    summary = np.column_stack(
                        (counts[:, 0], counts[:, 1], counts[:, 2:].mean(1))
                    )
                    means[:, scope, jcut] += weights[:, i, None] * summary
    return means


def report(scores, out):
    table, interactions = [], []
    names = (
        "observed_minus_binary",
        "observed_minus_shuffled",
        "shuffled_minus_binary",
    )
    for scope, title in enumerate(("all positive cells", "within training field")):
        values = scores.mean(axis=1)[:, :, scope]
        binary, observed, shuffled = values.transpose(3, 0, 1, 2)
        d = np.stack(
            (observed - binary, observed - shuffled, shuffled - binary), axis=-1
        )
        matrix = d.transpose(1, 0, 2, 3).reshape(N_BOOT + 1, -1)
        lo, hi = family_bounds(matrix)
        indices = [(b, p, name) for b in (0, 1) for p in (20, 1) for name in names]
        table.extend(
            [(*key, matrix[0, k], lo[k], hi[k], title) for k, key in enumerate(indices)]
        )
        change = (d[:, :, 0] - d[:, :, 1]).transpose(1, 0, 2).reshape(N_BOOT + 1, -1)
        lo, hi = family_bounds(change)
        for k, (b, name) in enumerate((b, n) for b in (0, 1) for n in names):
            interactions.append((b, name, change[0, k], lo[k], hi[k], title))
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        table,
        columns=["source", "upper_percent", "comparison", "hits_per_96", "lo", "hi", "shuffle_scope"],
    ).to_csv(out / "grade_permutation.csv", index=False)
    pd.DataFrame(
        interactions, columns=["source", "comparison", "change", "lo", "hi", "shuffle_scope"]
    ).to_csv(out / "pairing_by_cutoff.csv", index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("--out", type=Path, default=Path("reproduced"))
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    with open_bundle(args.inputs) as (root, markers):
        tasks = [(root, b, j) for b in (0, 1) for j in range(len(markers))]
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = np.stack(list(pool.map(marker_result, tasks)))
    report(results.reshape(2, len(markers), N_BOOT + 1, 2, 2, 3), args.out)
