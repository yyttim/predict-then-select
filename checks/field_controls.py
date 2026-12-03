"""Ablate field grouping, centering strength and fluorescence target on 64-field screens."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, eigh
from threadpoolctl import threadpool_limits

from checks.calibrated_bands import REPEAT_SEEDS
from checks.field_upper_tail import adjust_field_means
from checks.listnet import relevance_levels
from checks.objective_families import targets
from checks.screening_metrics import hit_labels
from reproduce import PENALTIES, SEEDS, family_bounds, field_draw, open_bundle, paired_resamples, read_marker, shortlist_hits

N_PERMUTATIONS = 40
METHODS = ("raw", "raw_adjusted", "four_grade", "four_grade_adjusted", "upper_tail", "adjusted", "fully_centered")
CONTROLS = (*METHODS, "permuted_reestimated_icc", "permuted_matched_icc")
COMPARISONS = (
    ("adjusted", "upper_tail"),
    ("adjusted", "fully_centered"),
    ("adjusted", "four_grade_adjusted"),
    ("adjusted", "raw_adjusted"),
    ("adjusted", "permuted_reestimated_icc"),
    ("adjusted", "permuted_matched_icc"),
    ("raw_adjusted", "raw"),
    ("four_grade_adjusted", "four_grade"),
)


def known_icc(target, group, counts, rho):
    means = np.bincount(group, weights=target) / counts
    weight = counts * rho / (1 + (counts - 1) * rho)
    return target - (weight * (means - target.mean()))[group]


def control_slopes(x, y, fields, folds, seed, marker, primary):
    # Learn cutoffs and offsets on fitting fields; tune each real model against
    # its original, uncorrected target in held-out training blocks.
    errors = np.zeros((len(PENALTIES), len(METHODS)))
    for fold in (*np.unique(folds), None):
        fit = np.ones(len(y), dtype=bool) if fold is None else folds != fold
        xx, labels, field = x[fit], y[fit], fields[fit]
        group, counts = np.unique(field, return_inverse=True, return_counts=True)[1:]
        ref = np.column_stack((targets(y, labels)[0], relevance_levels(y, labels)))
        raw, excess, grade = ref[fit].T
        adjusted, rho = adjust_field_means(excess, field)
        response = np.column_stack((
            raw, adjust_field_means(raw, field)[0], grade, adjust_field_means(grade, field)[0],
            excess, adjusted, known_icc(excess, group, counts, 1.0),
        ))
        center = xx.mean(axis=0)
        design = xx - center
        gram = design.T @ design / len(xx)
        eig, vec = eigh(gram, check_finite=False)
        cov = vec.T @ (design.T @ (response - response.mean(axis=0)) / len(xx))
        if fold is not None:
            val = (x[~fit] - center) @ vec
            truth = ref[~fit][:, [0, 0, 2, 2, 1, 1, 1]]
            for j, penalty in enumerate(PENALTIES):
                err = val @ (cov / (eig[:, None] + penalty)) + response.mean(axis=0) - truth
                errors[j] += np.square(err).sum(axis=0)
            continue
        penalties = PENALTIES[errors.argmin(axis=0)]
        w = vec @ (cov / (eig[:, None] + penalties))
        base = METHODS.index("upper_tail")
        adjusted_index = METHODS.index("adjusted")
        if not primary:
            return w[:, [base, adjusted_index]], rho, counts
        # The placebo changes field membership alone while holding sizes and
        # the true-field readout's selected penalty fixed.
        rng = np.random.default_rng([107667, int(seed), marker])
        placebo = []
        for _ in range(N_PERMUTATIONS):
            perm = rng.permutation(group)
            placebo.extend((adjust_field_means(excess, perm)[0], known_icc(excess, perm, counts, rho)))
        matrix = cho_factor(gram + penalties[adjusted_index] * np.eye(len(gram)))
        random_slopes = cho_solve(matrix, design.T @ np.column_stack(placebo) / len(xx))
        return np.column_stack((w, random_slopes)), rho, counts


def screen(task):
    root, marker, primary = task
    seeds = SEEDS if primary else REPEAT_SEEDS
    x, train = read_marker(root, 1, marker)
    xt, held = read_marker(root, 0, marker)
    reserve = ~train["fit"]
    source_hits = hit_labels(train["fluorescence"][reserve], train["ids"][reserve])
    gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
    groups, draws, weights = paired_resamples(held, 1, marker, len(seeds))
    width = len(CONTROLS) if primary else 2
    totals = np.zeros((len(draws), width))
    source = np.zeros(width)
    correlations, shrinkage = [], []
    with threadpool_limits(1):
        for j, seed in enumerate(seeds):
            fit, folds = field_draw(train, seed, marker)
            w, rho, sizes = control_slopes(
                x[fit, :128], train["fluorescence"][fit], train["field"][fit], folds, seed, marker, primary
            )
            correlations.append(rho)
            shrinkage.extend(sizes * rho / (1 + (sizes - 1) * rho))
            scores = xt[:, :128] @ w
            orders = np.stack([np.lexsort((held["ids"], -s)) for s in scores.T]).astype(np.int32)
            result = shortlist_hits(gold, orders, groups, draws)
            scores = x[reserve, :128] @ w
            source_result = np.array([
                source_hits[np.lexsort((train["ids"][reserve], -s))[:96]].sum() for s in scores.T
            ])
            if primary:
                start = len(METHODS)
                result = np.column_stack((result[:, :start], result[:, start::2].mean(1),
                                          result[:, start + 1::2].mean(1)))
                source_result = np.r_[source_result[:start], source_result[start::2].mean(),
                                      source_result[start + 1::2].mean()]
            totals += weights[:, j, None] * result
            source += source_result / len(seeds)
    return totals, source, correlations, shrinkage


def summarize(results, markers, out):
    rows, summary = [], []
    for primary in (True, False):
        draw_set = "original" if primary else "fresh"
        names = CONTROLS if primary else ("upper_tail", "adjusted")
        pairs = COMPARISONS if primary else (("adjusted", "upper_tail"),)
        comparisons = [(names.index(method), names.index(reference)) for method, reference in pairs]
        counts, source, icc, weights = zip(*results[primary])
        held = np.mean(counts, axis=0)
        reserved = np.mean(source, axis=0)
        diff = np.column_stack([held[:, a] - held[:, b] for a, b in comparisons])
        lo, hi = family_bounds(diff)
        for j, (a, b) in enumerate(comparisons):
            rows.append((draw_set, names[a], names[b], held[0, a], held[0, b], diff[0, j], lo[j], hi[j],
                         reserved[a], reserved[b]))
        base, adj = names.index("upper_tail"), names.index("adjusted")
        marker_gain = np.stack([value[:, adj] - value[:, base] for value in counts], axis=1)
        leave_one_out = (marker_gain.sum(1, keepdims=True) - marker_gain) / (len(markers) - 1)
        leave_lo, leave_hi = family_bounds(leave_one_out)
        for m, name in enumerate(markers):
            summary.append((draw_set, name, counts[m][0, base], counts[m][0, adj], source[m][base], source[m][adj],
                            np.median(icc[m]), np.median(weights[m]), leave_one_out[0, m], leave_lo[m], leave_hi[m]))
        summary.append((draw_set, "panel", held[0, base], held[0, adj], reserved[base], reserved[adj],
                        np.median(np.concatenate(icc)), np.median(np.concatenate(weights)), np.nan, np.nan, np.nan))
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=("draw_set", "method", "comparator", "method_hits", "comparator_hits",
                                "gain", "lo", "hi", "source_method_hits", "source_comparator_hits")).to_csv(
        out / "controls.csv", index=False, float_format="%.9g")
    pd.DataFrame(summary, columns=("draw_set", "marker", "upper_tail_hits", "adjusted_hits", "source_upper_tail_hits",
                                   "source_adjusted_hits", "median_icc", "median_field_shrinkage",
                                   "gain_without_marker", "lo_without_marker", "hi_without_marker")).to_csv(
        out / "draw_checks.csv", index=False, float_format="%.9g")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    with open_bundle(args.inputs) as (root, markers), ProcessPoolExecutor(args.jobs) as pool:
        results = {p: list(pool.map(screen, [(root, m, p) for m in range(len(markers))])) for p in (True, False)}
    summarize(results, markers, args.out)


if __name__ == "__main__":
    main()
