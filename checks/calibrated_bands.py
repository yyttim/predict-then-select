"""Quantize fluorescence above a training cutoff and score matched 96-cell lists."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from reproduce import (
    SEEDS,
    field_draw,
    open_bundle,
    paired_resamples,
    read_marker,
    ridge_readouts,
    shortlist_hits,
)

GATES = (20, 1)
LEVELS = (1, 2, 4, 8, 16)
RESOLUTIONS = (*map(str, LEVELS), "exact")
REPEAT_SEEDS = (
    np.random.default_rng(20261203).choice(10_000_000, len(SEEDS), replace=False)
    + 100000
)


def band_targets(fluorescence, upper_percent, levels=LEVELS):
    """Return mean excess in nested empirical rank bands, then the exact target."""
    y = np.asarray(fluorescence, dtype=float)
    if y.ndim != 1 or len(y) < 2 or not np.isfinite(y).all():
        raise ValueError("Expected at least two finite training fluorescence readings")
    if not 0 < upper_percent <= 100:
        raise ValueError("Training gate must be in (0, 100]")
    levels = tuple(levels)
    if any(not isinstance(m, (int, np.integer)) or m < 1 for m in levels):
        raise ValueError("Band counts must be positive integers")
    count = max(2, int(np.ceil(len(y) * upper_percent / 100)))
    cutoff = np.sort(y)[-count]
    member = y >= cutoff
    readings = y[member]
    excess = np.maximum(0, np.log(np.maximum(readings, 0.001) / max(cutoff, 0.001)))
    # A positive rescaling preserves the ridge shortlist. A constant gate has zero excess.
    mean = excess.mean()
    if mean > 0:
        excess = excess / mean
    # Using ranks strictly below each value keeps tied readings in the same band.
    rank = np.searchsorted(np.sort(readings), readings, side="left")
    targets = np.zeros((len(y), len(levels) + 1))
    for j, m in enumerate(levels):
        bands = rank * m // len(readings)
        size = np.bincount(bands)
        sums = np.bincount(bands, weights=excess)
        targets[member, j] = sums[bands] / size[bands]
    targets[member, -1] = excess
    return targets, member


def screen_marker(task):
    root, marker, seeds = task
    x, train = read_marker(root, 1, marker)
    held_x, held = read_marker(root, 0, marker)
    ids = held["ids"]
    gold = np.lexsort((ids, -held["fluorescence"])).astype(np.int32)
    blocks, draws, weights = paired_resamples(held, 1, marker, len(seeds))
    total = np.zeros((len(draws), len(GATES), len(RESOLUTIONS)))
    within_gate_mse = np.zeros((len(GATES), len(RESOLUTIONS)))
    with threadpool_limits(1):
        for i, seed in enumerate(seeds):
            take, folds = field_draw(train, seed, marker)
            design = x[take]
            labels = [band_targets(train["fluorescence"][take], q) for q in GATES]
            binary = np.column_stack([member for _, member in labels]).astype(float)
            _, penalties = ridge_readouts(design, binary, folds)
            centered = design - design.mean(axis=0)
            gram = centered.T @ centered / len(design)
            for j, (target, member) in enumerate(labels):
                gated_values = target[member]
                error = gated_values - gated_values[:, [-1]]
                within_gate_mse[j] += np.mean(error**2, axis=0) / len(seeds)
                # Hold the binary fit's penalty fixed across resolutions within each gate.
                regularized = gram.copy()
                regularized.flat[:: len(regularized) + 1] += penalties[j]
                slope = cho_solve(
                    cho_factor(regularized), centered.T @ target / len(design)
                )
                scores = held_x @ slope
                ranked = np.stack([np.lexsort((ids, -s)) for s in scores.T]).astype(
                    np.int32
                )
                total[:, j] += weights[:, i, None] * shortlist_hits(
                    gold, ranked, blocks, draws
                )
    return total, within_gate_mse


def resolution_table(hits):
    """Simultaneous intervals over every resolution pair and both gates."""
    pairs = list(combinations(range(len(RESOLUTIONS)), 2))
    gaps = np.stack([hits[:, :, j] - hits[:, :, i] for i, j in pairs], axis=-1)
    sd = gaps[1:].std(axis=0, ddof=1)
    errors = np.abs(gaps[1:] - gaps[0]) / np.where(sd > 0, sd, 1)
    critical = np.quantile(errors.max(axis=(1, 2)), 0.95)
    rows = []
    for j, gate in enumerate(GATES):
        for k, resolution in enumerate(RESOLUTIONS):
            gain = hits[:, j, k] - hits[:, j, 0]
            residual = hits[:, j, -1] - hits[:, j, k]
            radius = critical * gain[1:].std(ddof=1)
            residual_radius = critical * residual[1:].std(ddof=1)
            rows.append(
                (
                    gate,
                    resolution,
                    hits[0, j, k],
                    gain[0],
                    gain[0] - radius,
                    gain[0] + radius,
                    residual[0],
                    residual[0] - residual_radius,
                    residual[0] + residual_radius,
                )
            )
    return pd.DataFrame(
        rows,
        columns=[
            "upper_percent",
            "resolution",
            "hits_per_96",
            "gain_over_one",
            "lo_hits",
            "hi_hits",
            "exact_minus_binned",
            "exact_lo_hits",
            "exact_hi_hits",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--repeat",
        action="store_true",
        help="Repeat on 40 new training-field draws using the same held marker slides.",
    )
    args = parser.parse_args()
    seeds = REPEAT_SEEDS if args.repeat else SEEDS
    with (
        open_bundle(args.inputs) as (root, markers),
        ProcessPoolExecutor(max_workers=args.jobs) as pool,
    ):
        tasks = [(root, j, seeds) for j in range(len(markers))]
        fits, errors = zip(*pool.map(screen_marker, tasks), strict=True)
    table = resolution_table(np.mean(fits, axis=0))
    table["within_gate_label_mse"] = np.mean(errors, axis=0).ravel()
    args.out.mkdir(parents=True, exist_ok=True)
    name = "calibrated_bands_repeat.csv" if args.repeat else "calibrated_bands.csv"
    table.to_csv(args.out / name, index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
