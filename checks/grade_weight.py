"""Half-weight the within-group grades while retaining each positive cell's membership."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from checks.external_cite.prepare import MARKERS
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
RNA_DRAWS = 40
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


def fractional_top(values, places):
    """Give a tied boundary group the fraction of places left after strictly higher values."""
    cut = np.partition(values, len(values) - places, axis=0)[-places]
    higher, tied = values > cut, values == cut
    return higher + tied * ((places - higher.sum(axis=0)) / tied.sum(axis=0))


def rna_donor(task):
    prepared, fits, donor = task
    with np.load(prepared / "cells.npz") as data:
        mask = data["donors"] == donor
        protein = data["proteins"][mask]
    features = np.load(prepared / f"{donor}_features.npy", mmap_mode="r")[mask].astype(
        float
    )
    high = fractional_top(protein, (len(features) + 9) // 10)
    counts = np.zeros((RNA_DRAWS, len(FRACTIONS), len(TARGETS)))
    with threadpool_limits(1):
        for i in range(RNA_DRAWS):
            with np.load(fits / donor / f"{i:02}.npz") as bank:
                for j, q in enumerate(FRACTIONS):
                    # The published permutation fit stores binary and unit-mean graded slopes first.
                    for m, pair in enumerate(bank[f"perms{q}"][:, :, :2]):
                        endpoints = features @ pair
                        scores = np.column_stack(
                            (endpoints[:, 0], endpoints.mean(axis=1), endpoints[:, 1])
                        )
                        counts[i, j] += (
                            high[:, m] @ fractional_top(scores, 96) / len(MARKERS)
                        )
    return counts


def rna_study(prepared, fits, out, jobs):
    with np.load(prepared / "cells.npz") as cells:
        donors = np.unique(cells["donors"])
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        values = np.stack(
            list(pool.map(rna_donor, [(prepared, fits, d) for d in donors]))
        )
    rng = np.random.default_rng(381021)
    dw = rng.multinomial(
        len(donors), np.full(len(donors), 1 / len(donors)), N_BOOT
    ) / len(donors)
    boot = np.zeros((N_BOOT, len(FRACTIONS), len(TARGETS)))
    for i, v in enumerate(values):
        weights = rng.multinomial(len(v), np.full(len(v), 1 / len(v)), N_BOOT) / len(v)
        boot += dw[:, i, None, None] * np.einsum("br,rqt->bqt", weights, v)
    mean = values.mean(axis=(0, 1))
    yields, effects = summarize(
        np.concatenate((mean[None], boot))[None], ["Held donors"]
    )
    yields.to_csv(out / "rna_yields.csv", index=False)
    effects.to_csv(out / "rna_contrasts.csv", index=False)
    rows = [
        (d, q, *values[i, :, j].mean(axis=0))
        for i, d in enumerate(donors)
        for j, q in enumerate(FRACTIONS)
    ]
    pd.DataFrame(rows, columns=["donor", "upper_percent", *TARGETS]).to_csv(
        out / "rna_donors.csv", index=False
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="study", required=True)
    image_cli = sub.add_parser("image", help="Run on the BSCCMNIST input bundle")
    image_cli.add_argument("inputs", type=Path)
    rna_cli = sub.add_parser("rna", help="Run after the RNA-to-protein replication")
    rna_cli.add_argument("prepared", type=Path)
    rna_cli.add_argument("fits", type=Path)
    for cmd in (image_cli, rna_cli):
        cmd.add_argument("--out", type=Path, required=True)
        cmd.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.study == "image":
        image_study(args.inputs, args.out, args.jobs)
    else:
        rna_study(args.prepared, args.fits, args.out, args.jobs)
