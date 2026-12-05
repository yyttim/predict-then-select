"""Reproduce the fixed-feature cell-screening comparison from its input bundle."""

import argparse
import hashlib
import json
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from numba import njit
from scipy.linalg import eigh
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from checks.primary_summary import write_summary

CUTOFFS = (20, 10, 5, 3, 2, 1)
PENALTIES = np.array([0.0005, 0.005, 0.05, 0.5])
N_BOOT = 1999
SEEDS = np.random.default_rng(5192026).choice(10_000_000, 40, replace=False) + 100000
INPUTS = [
    "batch1_rows.npz",
    "batch0_rows.npz",
    "encoder1_batch1.npy",
    "encoder1_batch0.npy",
]
METHODS = ["raw"] + [name for q in CUTOFFS for name in (f"gate{q}%", f"cens_log{q}%")]
COMPARISONS = (
    ("cens_log1%", "gate1%"),
    ("cens_log20%", "gate20%"),
    ("cens_log20%", "raw"),
)


@contextmanager
def open_bundle(path):
    with tempfile.TemporaryDirectory() as tmp:
        root = path if path.is_dir() else Path(tmp)
        if not path.is_dir():
            with ZipFile(path) as archive:
                members = ["manifest.json", *INPUTS]
                if "MODEL_LICENSE.txt" in archive.namelist():
                    members.append("MODEL_LICENSE.txt")
                for name in members:
                    with archive.open(name) as src, (root / name).open("wb") as dest:
                        shutil.copyfileobj(src, dest)
        meta = json.loads((root / "manifest.json").read_text())
        if meta["format"] != 1 or set(meta["sha256"]) not in (
            set(INPUTS),
            {*INPUTS, "MODEL_LICENSE.txt"},
        ):
            raise ValueError("Unrecognized screening input bundle")
        for name in meta["sha256"]:
            with (root / name).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != meta["sha256"][name]:
                    raise ValueError(f"Input checksum failed for {name}")
        yield root, meta["markers"]


def read_marker(root, batch, marker):
    """Read a marker slide using the feature map fitted on the training preparation."""
    with np.load(root / f"batch{batch}_rows.npz") as rows:
        take = rows["marker"] == marker
        data = {
            k: rows[k][take] for k in ("ids", "fluorescence", "field", "block", "fit")
        }
    features = np.load(root / f"encoder1_batch{batch}.npy", mmap_mode="r")
    return features[take].astype(float), data


def hits_from_order(order):
    """Mark the first ceil(N/10) cells in a slide's fluorescence ranking."""
    hit = np.zeros(len(order), dtype=bool)
    hit[order[: (len(order) + 9) // 10]] = True
    return hit


def hit_labels(fluorescence, ids):
    """Mark the brightest tenth of a slide, breaking fluorescence ties by cell ID."""
    return hits_from_order(np.lexsort((ids, -fluorescence)))


def ridge_readouts(x, labels, folds):
    """Fit ridge (MSE + squared L2 penalty), selecting each target's penalty on source folds."""
    error = np.zeros((len(PENALTIES), labels.shape[1]))
    for fold in (0, 1, 2, None):
        tr = np.ones(len(x), dtype=bool) if fold is None else folds != fold
        center = x[tr].mean(0)
        mean = labels[tr].mean(0)
        design = x[tr] - center
        eig, vec = eigh(design.T @ design / tr.sum(), check_finite=False)
        cov = vec.T @ (design.T @ (labels[tr] - mean) / tr.sum())
        if fold is None:
            penalty = PENALTIES[error.argmin(axis=0)]
            return vec @ (cov / (eig[:, None] + penalty)), penalty
        held = (x[~tr] - center) @ vec
        for k, penalty in enumerate(PENALTIES):
            prediction = held @ (cov / (eig[:, None] + penalty)) + mean
            error[k] += np.square(prediction - labels[~tr]).sum(0)


def fluorescence_targets(y):
    ordered = np.sort(y)
    log_y = np.log(np.maximum(y, 0.001))
    values = [y]
    for q in CUTOFFS:
        cut = ordered[-max(2, (len(y) * q + 99) // 100)]
        values.extend((y >= cut, np.maximum(0, log_y - np.log(max(cut, 0.001)))))
    return np.column_stack(values)


def field_draw(train, seed, marker_index, fields=64):
    rng = np.random.default_rng(seed + marker_index * 551)
    available = np.unique(train["field"][train["fit"]])
    sampled = (
        np.isin(train["field"], rng.permutation(available)[:fields]) & train["fit"]
    )
    groups = train["block"][sampled]
    folds = np.full(len(groups), -1)
    for k, part in enumerate(np.array_split(rng.permutation(np.unique(groups)), 3)):
        folds[np.isin(groups, part)] = k
    return sampled, folds


@njit
def shortlist_hits(gold, ranked, block, draws):
    """Count exact top-decile hits in each resampled 96-cell list."""
    size = np.bincount(block)
    truth = np.empty_like(gold)
    truth[gold] = np.arange(len(gold))
    hits = np.zeros((len(draws), len(ranked)), np.int32)
    for i, copies in enumerate(draws):
        left = ((size * copies).sum() + 9) // 10
        boundary = 0
        while copies[block[gold[boundary]]] < left:
            left -= copies[block[gold[boundary]]]
            boundary += 1
        for j, order in enumerate(ranked):
            slots = 96
            for cell in order:
                take = min(slots, copies[block[cell]])
                if truth[cell] < boundary:
                    hits[i, j] += take
                elif truth[cell] == boundary:
                    hits[i, j] += min(take, left)
                slots -= take
                if slots == 0:
                    break
    return hits


def paired_resamples(held, b, j, n_draws):
    levels, block = np.unique(held["block"], return_inverse=True)
    rg = np.random.default_rng(75011 + b * 919 + j)
    draws = rg.multinomial(len(levels), np.full(len(levels), 1 / len(levels)), N_BOOT)
    draws = np.vstack((np.ones(len(levels)), draws)).astype(np.int32)
    rg = np.random.default_rng(610231 + b)
    weights = rg.multinomial(n_draws, np.full(n_draws, 1 / n_draws), N_BOOT)
    weights = np.vstack((np.ones(n_draws), weights)) / n_draws
    return block.astype(np.int32), draws, weights


def marker_screen(task):
    root, j = task
    x, train = read_marker(root, 1, j)
    test, held = read_marker(root, 0, j)
    gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
    high = hits_from_order(gold)
    block, draws, weights = paired_resamples(held, 1, j, len(SEEDS))
    total = np.zeros((1 + N_BOOT, 1 + 2 * len(CUTOFFS)))
    replacements = np.zeros((len(COMPARISONS), 3))
    correlation_methods = [METHODS.index(name) for name in ("raw", "cens_log20%")]
    truth_ranks = rankdata(held["fluorescence"])
    correlations = np.zeros(len(correlation_methods))
    positive_counts = []
    with threadpool_limits(1):
        for i, seed in enumerate(SEEDS):
            sampled, folds = field_draw(train, seed, j)
            labels = fluorescence_targets(train["fluorescence"][sampled])
            coef, _ = ridge_readouts(x[sampled], labels, folds)
            positive_counts.append(np.count_nonzero(labels[:, [2, -1]], axis=0))
            scores = test @ coef
            for k, method in enumerate(correlation_methods):
                correlations[k] += np.corrcoef(
                    truth_ranks, rankdata(scores[:, method])
                )[0, 1]
            order = np.stack([np.lexsort((held["ids"], -v)) for v in scores.T]).astype(
                np.int32
            )
            total += weights[:, i, None] * shortlist_hits(gold, order, block, draws)
            chosen = dict(zip(METHODS, order[:, :96]))
            for pair, (method, control) in enumerate(COMPARISONS):
                entered = np.setdiff1d(
                    chosen[method], chosen[control], assume_unique=True
                )
                left = np.setdiff1d(chosen[control], chosen[method], assume_unique=True)
                replacements[pair] += (
                    len(entered),
                    high[entered].sum(),
                    high[left].sum(),
                )
    return total, replacements / len(SEEDS), correlations / len(SEEDS), positive_counts


def family_bounds(values):
    """Simultaneous paired 95% bootstrap intervals for the supplied columns."""
    sd = values[1:].std(axis=0, ddof=1)
    deviation = abs((values[1:] - values[0]) / np.where(sd > 0, sd, 1))
    step = np.quantile(deviation.max(axis=1), 0.95) * sd
    return values[0] - step, values[0] + step


def write_results(fits, markers, out):
    counts, swaps, correlations, positive_counts = zip(*fits, strict=True)
    scores = np.stack(counts)
    replacements = np.mean(swaps, axis=0)
    methods = ("raw", "cens_log20%")
    mean_hits = scores[:, 0, [METHODS.index(m) for m in methods]].mean(axis=0)
    pd.DataFrame(
        {
            "source": 1,
            "method": methods,
            "spearman": np.mean(correlations, axis=0),
            "hits96": mean_hits,
        }
    ).sort_values("method").to_csv(
        out / "whole_pool.csv", index=False, float_format="%.8g"
    )
    pd.DataFrame(
        {
            "source": 1,
            "upper_percent": [20, 1],
            "median_positive_cells": np.median(
                np.concatenate(positive_counts), axis=0
            ).astype(int),
        }
    ).sort_values("upper_percent").to_csv(out / "label_support.csv", index=False)
    write_summary(scores, markers, CUTOFFS, out)
    details = []
    for i, q in enumerate(CUTOFFS):
        for j, name in enumerate(markers):
            b, z = scores[j, 0, 1 + 2 * i : 3 + 2 * i]
            details.append((1, name, q, b, z, z - b, scores[j, 0, 0]))
    cols = ["upper_percent", "binary_hits", "quantitative_hits", "gain", "raw_hits"]
    pd.DataFrame(details, columns=["source", "marker", *cols]).to_csv(
        out / "marker_curve.csv", index=False
    )
    rows = [
        (1, method, control, n, entered, left, entered - left)
        for (method, control), (n, entered, left) in zip(
            COMPARISONS, replacements, strict=True
        )
    ]
    pd.DataFrame(
        rows,
        columns=[
            "source",
            "method",
            "control",
            "exchanged",
            "high_entered",
            "high_left",
            "net_hits",
        ],
    ).to_csv(out / "shortlist_changes.csv", index=False)
    np.savez_compressed(
        out / "screen_resamples.npz", hits=scores, methods=METHODS, markers=markers
    )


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
        fits = list(pool.map(marker_screen, tasks))
    write_results(fits, markers, args.out)


if __name__ == "__main__":
    main()
