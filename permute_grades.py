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
    # Extend the ranked prefix if the resampled blocks do not fill all 96 places.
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
    root, j = task
    b = 1
    x, train = read_marker(root, 1, j)
    xt, test = read_marker(root, 0, j)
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


# Paired block-bootstrap critical values for contrasts and cutoff interactions.
CRITICAL = {
    "all positive cells": (2.80282805267709, 2.62083030117271),
    "within training field": (2.80965876981952, 2.54047842524299),
}


def report(scores, out):
    names = (
        "observed_minus_binary",
        "observed_minus_shuffled",
        "shuffled_minus_binary",
    )
    rows, changes = [], []
    for scope, (title, (critical, interaction_critical)) in enumerate(CRITICAL.items()):
        binary, observed, shuffled = scores[:, scope].transpose(2, 0, 1)
        contrasts = np.stack(
            (observed - binary, observed - shuffled, shuffled - binary), axis=-1
        )
        margin = critical * contrasts[1:].std(axis=0, ddof=1)
        for j, gate in enumerate((20, 1)):
            for k, method in enumerate(names):
                delta = contrasts[0, j, k]
                rows.append(
                    (
                        1,
                        gate,
                        method,
                        delta,
                        delta - margin[j, k],
                        delta + margin[j, k],
                        title,
                    )
                )
        change = contrasts[:, 0] - contrasts[:, 1]
        width = interaction_critical * change[1:].std(axis=0, ddof=1)
        for k, method in enumerate(names):
            delta = change[0, k]
            changes.append(
                (1, method, delta, delta - width[k], delta + width[k], title)
            )
    pd.DataFrame(
        rows,
        columns=[
            "source",
            "upper_percent",
            "comparison",
            "hits_per_96",
            "lo",
            "hi",
            "shuffle_scope",
        ],
    ).to_csv(out / "grade_permutation.csv", index=False, float_format="%.8g")
    pd.DataFrame(
        changes, columns=["source", "comparison", "change", "lo", "hi", "shuffle_scope"]
    ).to_csv(out / "pairing_by_cutoff.csv", index=False, float_format="%.8g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--out", type=Path, default=Path("reproduced"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (
        open_bundle(args.inputs) as (root, markers),
        ProcessPoolExecutor(max_workers=args.jobs) as pool,
    ):
        tasks = [(root, j) for j in range(len(markers))]
        fits = list(pool.map(marker_result, tasks))
    report(np.mean(fits, axis=0), args.out)


if __name__ == "__main__":
    main()
