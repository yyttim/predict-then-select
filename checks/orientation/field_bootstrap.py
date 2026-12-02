"""Bootstrap the acquired fields, refit the fluorescence targets, and average cell scores."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

from checks.field_resampling import SEEDS as FRESH_SEEDS
from checks.orientation.encodings import encodings
from checks.orientation.screen import fit_with_penalties, validate, view_bank
from reproduce import SEEDS, family_bounds, field_draw, open_bundle, paired_resamples, shortlist_hits

TARGETS = ("raw", "log_excess20", "ordinal")
METHODS = (*TARGETS, *("bag_" + key for key in TARGETS))
N_BAGS = 64


def bootstrap_targets(sorted_y, multiplicity):
    """Encode the measured reading, excess and grades in a resample of whole fields."""
    cumulative = np.cumsum(multiplicity)
    n = cumulative[-1]
    ranks = [n - min(n, max(2, (n * q + 99) // 100)) + 1 for q in (20, 10, 5)]
    cutoffs = sorted_y[np.searchsorted(cumulative, ranks)]
    log_excess = np.maximum(0, np.log(np.maximum(sorted_y, 0.001) / max(cutoffs[0], 0.001)))
    grades = (sorted_y[:, None] >= cutoffs).sum(axis=1)
    return np.column_stack((sorted_y, log_excess, grades))


def targets(y, reference):
    return encodings(y, reference)[:, [0, 5, 3]]


def field_grams(views, fields, eligible):
    """Store uncentered second moments so a bootstrap fit reweights whole fields."""
    rows = np.flatnonzero(eligible)
    _, selected = np.unique(fields[rows], return_inverse=True)
    indices = np.full(len(fields), -1, dtype=int)
    indices[rows] = selected
    order = rows[np.argsort(selected, kind="stable")]
    boundaries = np.r_[0, np.cumsum(np.bincount(selected))]
    width = views[0].shape[1]
    grams = np.empty((len(boundaries) - 1, width, width))
    for i, (left, right) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        rows = order[left:right]
        grams[i] = sum(view[rows].T @ view[rows] for view in views) / len(views)
    return grams, indices


def averaged_slope(features, sorted_y, fields, grams, penalties, seed):
    """Fit each bootstrap at the penalty chosen on the original acquired fields."""
    selected, index = np.unique(fields, return_inverse=True)
    n = len(selected)
    counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), N_BAGS)
    width = features.shape[1]
    second_moments = (counts @ grams[selected].reshape(n, -1)).reshape(-1, width, width)
    mean_slope = np.zeros((width, len(TARGETS)))
    for copies, moment in zip(counts, second_moments):
        weights = copies[index]
        size = weights.sum()
        center = weights @ features / size
        y = bootstrap_targets(sorted_y, weights)
        y_center = weights @ y / size
        covariance = features.T @ (weights[:, None] * (y - y_center)) / size
        eigen, basis = eigh(moment / size - np.outer(center, center), check_finite=False)
        mean_slope += basis @ ((basis.T @ covariance) / (np.maximum(0, eigen[:, None]) + penalties))
    return mean_slope / N_BAGS


def screen_marker(task):
    root, folder, index, marker, budgets, seeds = task
    with threadpool_limits(1):
        views, mean, source = view_bank(root, folder, 1, index)
        held_views, test, held = view_bank(root, folder, 0, index)
        del held_views
        grams, field_ids = field_grams(views, source["field"], source["fit"])
        gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
        panels, records = [], []
        for fields in budgets:
            draw_seeds = (103,) if fields < 0 else seeds
            block, draws, weights = paired_resamples(held, 1, index, len(draw_seeds))
            panel = np.zeros((len(draws), len(METHODS)))
            for i, seed in enumerate(draw_seeds):
                take, folds = field_draw(source, int(seed), index, None if fields < 0 else fields)
                rows = np.flatnonzero(take)
                y = source["fluorescence"][rows]
                slopes, penalties = fit_with_penalties(views, mean, rows, y, folds, targets)
                order = np.argsort(y, kind="stable")
                rows = rows[order]
                bagged = averaged_slope(
                    mean[rows], y[order], field_ids[rows], grams, penalties[1],
                    1_952_000 + 8_131 * index + int(seed),
                )
                scores = test @ np.column_stack((slopes[1], bagged))
                ranked = np.stack([np.lexsort((held["ids"], -s)) for s in scores.T])
                hits = shortlist_hits(gold, ranked.astype(np.int32), block, draws)
                panel += weights[:, i, None] * hits
                records.append((marker, fields, int(seed), *hits[0]))
            panels.append(panel)
        return records, np.stack(panels, axis=1)


def paired_summary(hits, budgets):
    precision = hits * (100 / 96)
    target = METHODS.index("bag_log_excess20")
    columns = [j for j in range(len(METHODS)) if j != target]
    gaps = precision[:, :, [target]] - precision[:, :, columns]
    lower, upper = (
        x.reshape(gaps.shape[1:]) for x in family_bounds(gaps.reshape(len(gaps), -1))
    )
    rows = [
        (b, METHODS[k], precision[0, i, target], precision[0, i, k],
         gaps[0, i, j], lower[i, j], upper[i, j])
        for i, b in enumerate(budgets) for j, k in enumerate(columns)
    ]
    return pd.DataFrame(rows, columns=[
        "fields", "control", "bootstrap_excess_pct", "control_pct", "gain_pp", "lo_pp", "hi_pp",
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("views", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--additional-draws", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    budgets = (16, 64) if args.additional_draws else (16, 64, -1)
    seeds = FRESH_SEEDS if args.additional_draws else SEEDS
    with open_bundle(args.inputs) as (root, markers), ProcessPoolExecutor(args.jobs) as pool:
        validate(root, args.views)
        tasks = [(root, args.views, j, marker, budgets, seeds) for j, marker in enumerate(markers)]
        records, panels = zip(*pool.map(screen_marker, tasks))
    hits = np.mean(panels, axis=0)
    paired_summary(hits, budgets).to_csv(
        args.out / "field_bootstrap_comparison.csv", index=False, float_format="%.8g"
    )
    np.savez_compressed(args.out / "field_bootstrap_resamples.npz", hits=hits, fields=budgets, methods=METHODS)
    pd.DataFrame([row for part in records for row in part], columns=["marker", "fields", "seed", *METHODS]).to_csv(
        args.out / "field_bootstrap_lists.csv", index=False
    )


if __name__ == "__main__":
    main()
