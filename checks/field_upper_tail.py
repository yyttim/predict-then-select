"""Fit an upper-tail fluorescence readout after shrinking training-field offsets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from checks.graded_support.study import label_targets
from checks.listwise_screen import ALL_METHODS, all_slopes
from checks.objective_families import targets
from checks.screening_metrics import METRICS, METHODS, hit_labels, metrics
from reproduce import (
    PENALTIES, SEEDS, family_bounds, field_draw, open_bundle, paired_resamples,
    read_marker, ridge_readouts, shortlist_hits,
)


def adjust_field_means(target, fields):
    """Subtract empirical-Bayes field offsets estimated by unbalanced one-way ANOVA."""
    _, group = np.unique(fields, return_inverse=True)
    counts = np.bincount(group)
    n, groups = target.size, counts.size
    if groups <= 1 or n <= groups:
        return target.copy(), 0.0
    means = np.bincount(group, weights=target) / counts
    grand = target.mean()
    ms_between = counts @ (means - grand) ** 2 / (groups - 1)
    deviations = target - means[group]
    ms_within = deviations @ deviations / (n - groups)
    effective_size = (n - counts @ counts / n) / (groups - 1)
    var_between = max(0.0, (ms_between - ms_within) / effective_size)
    if var_between == 0:
        return target.copy(), 0.0
    rho = var_between / (var_between + ms_within)
    shrink = counts * rho / (1 + (counts - 1) * rho)
    return target - shrink[group] * (means[group] - grand), rho


ABLATION_METHODS = ("raw", "raw_adjusted", "upper_tail", "adjusted")


def known_icc(target, group, counts, rho):
    """Shrink field means using the supplied intraclass correlation (one gives full centering)."""
    means = np.bincount(group, weights=target) / counts
    weight = counts * rho / (1 + (counts - 1) * rho)
    return target - (weight * (means - target.mean()))[group]


def _field_slopes(x, fluorescence, fields, folds, *, ablation, full_centering=False):
    unique_folds = np.unique(folds)
    if len(unique_folds) < 2 or len(np.unique(fields)) != sum(
        len(np.unique(fields[folds == fold])) for fold in unique_folds
    ):
        raise ValueError("Use at least two folds of disjoint training fields")
    count = (len(ABLATION_METHODS) if ablation else 1) + int(full_centering)
    error = np.zeros((len(PENALTIES), count))
    for fold in (*unique_folds, None):
        fit = np.ones(len(x), dtype=bool) if fold is None else folds != fold
        raw, excess = targets(fluorescence, fluorescence[fit])[0].T
        adjusted, rho = adjust_field_means(excess[fit], fields[fit])
        if ablation:
            raw_adjusted, _ = adjust_field_means(raw[fit], fields[fit])
            labels = np.column_stack((raw[fit], raw_adjusted, excess[fit], adjusted))
            validation_labels = np.column_stack((raw, raw, excess, excess))[~fit]
            if full_centering:
                _, group, counts = np.unique(fields[fit], return_inverse=True, return_counts=True)
                labels = np.column_stack((labels, known_icc(raw[fit], group, counts, 1.0)))
                validation_labels = np.column_stack((validation_labels, raw[~fit]))
        else:
            labels = adjusted[:, None]
            validation_labels = excess[~fit, None]
        center = x[fit].mean(0)
        mean = labels.mean(0)
        design = x[fit] - center
        eig, vectors = eigh(design.T @ design / len(design), check_finite=False)
        covariance = vectors.T @ (design.T @ (labels - mean)) / len(design)
        if fold is None:
            penalties = PENALTIES[error.argmin(axis=0)]
            return vectors @ (covariance / (eig[:, None] + penalties)), rho, penalties
        validation = (x[~fit] - center) @ vectors
        for i, penalty in enumerate(PENALTIES):
            pred = validation @ (covariance / (eig[:, None] + penalty)) + mean
            error[i] += np.square(pred - validation_labels).sum(axis=0)


def field_adjusted_slope(x, fluorescence, fields, folds):
    """Return a ranking slope, training ICC and penalty tuned against unadjusted excess."""
    slopes, rho, penalties = _field_slopes(x, fluorescence, fields, folds, ablation=False)
    return slopes[:, 0], rho, penalties[0]


def field_ablation_slopes(x, fluorescence, fields, folds, *, full_centering=False):
    """Fit both targets with and without shrinkage; optionally append fully centered intensity."""
    slopes, _, _ = _field_slopes(
        x, fluorescence, fields, folds, ablation=True, full_centering=full_centering
    )
    return slopes


def marker_result(task):
    root, marker = task
    x, train = read_marker(root, 1, marker)
    held_x, held = read_marker(root, 0, marker)
    x, held_x = x[:, :128], held_x[:, :128]
    ids = held["ids"]
    gold = np.lexsort((ids, -held["fluorescence"])).astype(np.int32)
    hits = hit_labels(held["fluorescence"], ids)
    ranks = rankdata(held["fluorescence"])
    blocks, draws, weights = paired_resamples(held, 1, marker, len(SEEDS))
    counts = np.zeros((len(draws), 1 + len(ALL_METHODS) + len(METHODS)))
    metric_rows, correlations = [], []
    with threadpool_limits(1):
        for i, seed in enumerate(SEEDS):
            sample, folds = field_draw(train, seed, marker)
            design = x[sample]
            y = train["fluorescence"][sample]
            slope, rho, _ = field_adjusted_slope(design, y, train["field"][sample], folds)
            broad, nested, excess = label_targets(y).T
            primary, _ = ridge_readouts(
                design, np.column_stack((broad, nested, excess, nested - broad, y)), folds
            )
            candidates = np.column_stack((slope, all_slopes(design, y, folds), primary))
            scores = held_x @ candidates
            order = np.stack([np.lexsort((ids, -s)) for s in scores.T]).astype(np.int32)
            counts += weights[:, i, None] * shortlist_hits(gold, order, blocks, draws)
            metric_rows.append(metrics(scores[:, 0], ids, hits, ranks))
            correlations.append(rho)
    return counts, np.mean(metric_rows, axis=0), np.mean(correlations)


def summarize(results, names, out):
    counts = np.mean([r[0] for r in results], axis=0)
    rows = []
    for panel, methods, start in (
        ("objective", ALL_METHODS, 1), ("target", METHODS, 1 + len(ALL_METHODS))
    ):
        differences = counts[:, [0]] - counts[:, start:start + len(methods)]
        lo, hi = family_bounds(differences)
        for i, name in enumerate(methods):
            rows.append((panel, name, counts[0, 0], counts[0, start + i],
                         differences[0, i], lo[i], hi[i]))
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["panel", "baseline", "adjusted_hits", "baseline_hits",
                                "gain", "lo", "hi"]).to_csv(
        out / "contrasts.csv", index=False, float_format="%.9g"
    )
    summary = pd.DataFrame([r[1] for r in results], index=names, columns=METRICS)
    summary.index.name = "marker"
    summary["mean_icc"] = [r[2] for r in results]
    summary.loc["mean"] = summary.mean()
    summary.to_csv(out / "metrics.csv", float_format="%.9g")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    with open_bundle(args.inputs) as (root, names), ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(marker_result, [(root, j) for j in range(len(names))]))
    summarize(results, names, args.out)


if __name__ == "__main__":
    main()
