"""Fit optical readouts to one or four orientations, then count paired held hits."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

from checks.capacity import pool_cutoffs, ranked_precision
from checks.objective_families import targets
from checks.orientation.summary import ARMS, TARGETS, summarize
from reproduce import (
    N_BOOT,
    PENALTIES,
    SEEDS,
    field_draw,
    open_bundle,
    paired_resamples,
    read_marker,
)

FIELDS = (16, 64, 256, 1024, -1)


def validate(root, views):
    info = json.loads((views / "manifest.json").read_text())
    original = json.loads((root / "manifest.json").read_text())
    with np.load(views / "identity_samples.npz") as probe:
        for s in (0, 1):
            for b in (0, 1):
                name = f"batch{b}_rows.npz"
                if info["rows"][name] != original["sha256"][name]:
                    raise ValueError(f"Cell order does not match for preparation {b}")
                key = f"encoder{s}_batch{b}"
                identity = np.load(root / f"{key}.npy", mmap_mode="r")
                rows = np.linspace(0, len(identity) - 1, 32, dtype=int)
                np.testing.assert_allclose(
                    identity[rows], probe[key], atol=1e-4, rtol=4e-4
                )
    expected = {
        f"encoder{s}_batch{b}_flip{g}.npy"
        for s in (0, 1)
        for b in (0, 1)
        for g in (1, 2, 3)
    }
    if set(info["sha256"]) != expected | {"identity_samples.npz"}:
        raise ValueError("Incomplete orientation feature bundle")
    for name, digest in info["sha256"].items():
        with (views / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Feature checksum failed for {name}")


def view_bank(root, folder, source, batch, marker):
    x, rows = read_marker(root, source, batch, marker)
    with np.load(root / f"batch{batch}_rows.npz") as f:
        take = f["marker"] == marker
    views = [x] + [
        np.load(folder / f"encoder{source}_batch{batch}_flip{g}.npy", mmap_mode="r")[
            take
        ].astype(float)
        for g in (1, 2, 3)
    ]
    return views, sum(views) / len(views), rows


def regression_targets(y, reference):
    return targets(y, reference)[0]


def fit(views, mean, rows, y, folds, encode=regression_targets):
    full_labels = encode(y, y)
    errors = np.zeros((2, len(PENALTIES), full_labels.shape[1]))
    for f in [*np.unique(folds), None]:
        train = np.ones(len(y), bool) if f is None else folds != f
        take = rows[train]
        labels = full_labels if f is None else encode(y, y[train])
        response = labels[train]
        center_y = response.mean(0)
        weights = []
        for k, x in enumerate((views[0], mean)):
            center = x[take].mean(0)
            design = x[take] - center
            gram = design.T @ design / len(take)
            if k == 1:
                # Total covariance = covariance of cell means + within-cell covariance.
                residual = np.zeros_like(gram)
                for view in views:
                    deviations = view[take] - mean[take]
                    residual += deviations.T @ deviations
                gram += residual / (len(take) * len(views))
            eigen, vec = eigh(gram, check_finite=False)
            cov = vec.T @ (design.T @ (response - center_y) / len(take))
            if f is None:
                penalty = PENALTIES[errors[k].argmin(0)]
                weights.append(vec @ (cov / (np.maximum(0, eigen[:, None]) + penalty)))
            else:
                val = (x[rows[~train]] - center) @ vec
                for j, penalty in enumerate(PENALTIES):
                    pred = (
                        val @ (cov / (np.maximum(0, eigen[:, None]) + penalty))
                        + center_y
                    )
                    errors[k, j] += np.square(pred - labels[~train]).sum(0)
    return weights


def run_one(task):
    root, folder, source, j, marker, budgets, seeds = task
    with threadpool_limits(1):
        views, mean, training = view_bank(root, folder, source, source, j)
        test_views, test_mean, held = view_bank(root, folder, source, 1 - source, j)
        original = test_views[0]
        del test_views
        gold = np.lexsort((held["ids"], -held["fluorescence"]))
        truth = np.argsort(gold)
        blocks, copies, mult = paired_resamples(held, source, j, len(seeds))
        _, boundary, remainder = pool_cutoffs(gold, blocks, copies)
        quota = np.full((len(copies), 1), 96, dtype=np.int32)
        totals = np.zeros((len(budgets), N_BOOT + 1, len(ARMS), len(TARGETS)))
        rows = []
        nfields = np.unique(training["field"][training["fit"]]).size
        for k, budget in enumerate(budgets):
            full = budget < 0 or budget >= nfields
            for i, seed in enumerate([103] if full else seeds):
                take, fold = field_draw(
                    training, int(seed), j, None if full else budget
                )
                w0, w4 = fit(
                    views,
                    mean,
                    np.flatnonzero(take),
                    training["fluorescence"][take],
                    fold,
                )
                scores = np.column_stack(
                    (original @ w0, test_mean @ w0, test_mean @ w4)
                )
                order = np.stack([np.lexsort((held["ids"], -v)) for v in scores.T])
                precision = ranked_precision(
                    blocks[order], truth[order], copies, quota, boundary, remainder
                )
                counts = np.rint(precision[:, :, 0] * 96 / 100).reshape(
                    (len(copies), len(ARMS), len(TARGETS))
                )
                totals[k] += counts if full else counts * mult[:, i, None, None]
                for a, arm in enumerate(ARMS):
                    for t, label in enumerate(TARGETS):
                        rows.append(
                            (
                                source,
                                marker,
                                budget,
                                int(seed),
                                arm,
                                label,
                                int(counts[0, a, t]),
                            )
                        )
    return source, totals, rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "inputs",
        type=Path,
        help="Original screening feature ZIP or extracted directory",
    )
    cli.add_argument(
        "views", type=Path, help="Directory written by checks.orientation.encode"
    )
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument(
        "--additional-draws",
        action="store_true",
        help="Use the 40 later source draws at 16 and 64 fields",
    )
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    fields = (16, 64) if args.additional_draws else FIELDS
    seeds = (
        50_000_000
        + np.random.default_rng(20261201).choice(5_000_000, size=40, replace=False)
        if args.additional_draws
        else SEEDS
    )
    args.out.mkdir(parents=True, exist_ok=True)
    with (
        open_bundle(args.inputs) as (root, markers),
        ProcessPoolExecutor(max_workers=args.jobs) as pool,
    ):
        validate(root, args.views)
        tasks = [
            (root, args.views, s, j, name, fields, seeds)
            for s in (0, 1)
            for j, name in enumerate(markers)
        ]
        panel = np.zeros((2, len(fields), N_BOOT + 1, len(ARMS), len(TARGETS)))
        rows = []
        for s, count, cases in pool.map(run_one, tasks):
            panel[s] += count / len(markers)
            rows.extend(cases)
    panel = panel.transpose(2, 0, 1, 3, 4)
    pd.DataFrame(
        rows, columns=["source", "marker", "fields", "seed", "view", "target", "hits"]
    ).to_csv(args.out / "lists.csv.gz", index=False)
    summarize(panel, fields, args.out)


if __name__ == "__main__":
    main()
