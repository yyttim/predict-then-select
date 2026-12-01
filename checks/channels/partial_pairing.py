"""Partially preserve measured training-grade assignments in real BSCCM ridge screens."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from checks.channels.score_variance import shortlist_hits
from permute_grades import shuffled_targets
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

LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)


def partial_assignments(grade, rho, repeats, rng):
    """Fix a uniform subset, then uniformly permute the remaining grade indices."""
    h = len(grade)
    expected_reserved = rho * (h - 1)
    lower = int(np.floor(expected_reserved))
    assignments = np.tile(grade[:, None], (1, repeats))
    for col in range(repeats):
        reserved = lower + int(rng.random() < expected_reserved - lower)
        free = rng.permutation(h)[reserved:]
        assignments[free, col] = grade[rng.permutation(free)]
    return assignments


def score_assignments(targets, ridge_map, test_x, ids, high):
    # With very few positive labels, numerous permutations give identical fits.
    if len(targets) <= 8:
        targets, restore = np.unique(targets, axis=1, return_inverse=True)
    else:
        restore = None
    slopes = ridge_map @ targets
    counts = []
    for start in range(0, slopes.shape[1], 64):
        scores = slopes[:, start : start + 64].T @ test_x.T
        counts.append(shortlist_hits(scores.T, ids, high))
    hits = np.concatenate(counts)
    return hits if restore is None else hits[restore]


def marker_result(task):
    root, source, marker, name, repeats, mc_seed = task
    x, train = read_marker(root, source, source, marker)
    test_x, test = read_marker(root, source, 1 - source, marker)
    gold = np.lexsort((test["ids"], -test["fluorescence"]))
    high = np.zeros(len(gold), dtype=bool)
    high[gold[: (len(gold) + 9) // 10]] = True
    rows = []
    with threadpool_limits(1):
        for seed in SEEDS:
            sample, folds = field_draw(train, seed, marker)
            labels = fluorescence_targets(train["fluorescence"][sample])
            design = x[sample] - x[sample].mean(axis=0)
            gram = design.T @ design
            for q in (20, 1):
                index = 1 + 2 * CUTOFFS.index(q)
                gate, excess = labels[:, index : index + 2].T
                pos = gate.astype(bool)
                _, penalty = ridge_readouts(design, gate[:, None], folds)
                factor = cho_factor(
                    gram + len(design) * penalty.item() * np.eye(len(gram))
                )
                ridge_map = cho_solve(factor, design[pos].T)
                # Reuse the original balanced permutations for an identical rho=0 baseline.
                original_rng = np.random.default_rng([19831, source, marker, seed, q])
                original = shuffled_targets(
                    gate, excess, train["field"][sample], original_rng, False
                )[pos]
                grade = original[:, 1]
                mean_targets = np.column_stack(
                    [1 + rho * (grade - 1) for rho in LEVELS]
                )
                partial = []
                for level, rho in enumerate(LEVELS[1:-1], 1):
                    rng = np.random.default_rng(
                        [mc_seed, source, marker, seed, q, level]
                    )
                    partial.append(partial_assignments(grade, rho, repeats, rng))
                targets = np.column_stack([mean_targets, original[:, 2:], *partial])
                hits = score_assignments(targets, ridge_map, test_x, test["ids"], high)
                fixed_hits, rest = np.split(hits, [len(LEVELS)])
                n_shuffle = original.shape[1] - 2
                shuffled, intermediate = np.split(rest, [n_shuffle])
                batches = [
                    shuffled,
                    *np.split(intermediate, len(partial)),
                    fixed_hits[-1:],
                ]
                for level, (rho, batch) in enumerate(zip(LEVELS, batches)):
                    # Balanced endpoint permutations are dependent within rounds.
                    mc_variance = np.nan
                    if 0 < rho < 1:
                        mc_variance = batch.var(ddof=1) / repeats
                    elif rho == 1:
                        mc_variance = 0.0
                    rows.append(
                        (
                            source,
                            name,
                            seed,
                            q,
                            rho,
                            fixed_hits[0],
                            batch.mean(),
                            fixed_hits[level],
                            len(batch),
                            mc_variance,
                        )
                    )
    return rows


def write_results(rows, out):
    cases = pd.DataFrame(
        rows,
        columns=[
            "source",
            "marker",
            "draw",
            "upper_percent",
            "rho",
            "binary_hits",
            "partial_hits",
            "mean_score_hits",
            "assignments",
            "assignment_mean_variance",
        ],
    )
    cases["partial_minus_binary"] = cases.partial_hits - cases.binary_hits
    cases["mean_score_minus_binary"] = cases.mean_score_hits - cases.binary_hits
    cases["mean_score_minus_partial"] = cases.mean_score_hits - cases.partial_hits
    methods = [
        "partial_minus_binary",
        "mean_score_minus_binary",
        "mean_score_minus_partial",
    ]
    keys = ["source", "upper_percent", "rho"]
    grouped = cases.groupby(keys, sort=False)
    summary = grouped[
        ["binary_hits", "partial_hits", "mean_score_hits", *methods]
    ].mean()
    summary["assignment_mc_se"] = (
        np.sqrt(grouped.assignment_mean_variance.sum(min_count=1)) / grouped.size()
    )
    # These intervals condition on the observed candidate pools. All marker and method
    # outcomes for one training draw are resampled together within each source.
    half = (
        cases[cases.rho == 0.5]
        .groupby(["source", "upper_percent", "draw"])[methods]
        .mean()
    )
    by_source = []
    for b in (0, 1):
        rng = np.random.default_rng(610231 + b)
        weights = rng.multinomial(
            len(SEEDS), np.full(len(SEEDS), 1 / len(SEEDS)), N_BOOT
        )
        weights = np.vstack((np.ones(len(SEEDS)), weights)) / len(SEEDS)
        for q in (20, 1):
            by_source.append(weights @ half.loc[b, q].reindex(SEEDS).to_numpy())
    values = np.stack(by_source, axis=1)
    intervals = []
    for i, method in enumerate(methods):
        lo, hi = family_bounds(values[:, :, i])
        for col, (b, q) in enumerate((b, q) for b in (0, 1) for q in (20, 1)):
            intervals.append((b, q, 0.5, method, values[0, col, i], lo[col], hi[col]))
    out.mkdir(parents=True, exist_ok=True)
    cases.to_csv(out / "partial_pairing_cases.csv", index=False)
    summary.to_csv(out / "partial_pairing.csv")
    pd.DataFrame(
        intervals, columns=[*keys, "comparison", "hits_per_96", "lo", "hi"]
    ).to_csv(out / "partial_pairing_intervals.csv", index=False)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("--out", type=Path, default=Path("reproduced/grade-channel"))
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument("--repeats", type=int, default=128)
    cli.add_argument("--mc-seed", type=int, default=72451)
    args = cli.parse_args()
    if args.repeats < 2:
        cli.error("--repeats must be at least two")
    with open_bundle(args.inputs) as (root, markers):
        tasks = [
            (root, b, j, name, args.repeats, args.mc_seed)
            for b in (0, 1)
            for j, name in enumerate(markers)
        ]
        with ProcessPoolExecutor(args.jobs) as pool:
            rows = [row for group in pool.map(marker_result, tasks) for row in group]
    write_results(rows, args.out)


if __name__ == "__main__":
    main()
