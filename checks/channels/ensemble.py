"""Average partially reassigned ridge scores at a fixed 64-field label budget."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from checks.channels.partial_pairing import partial_assignments
from reproduce import (
    CUTOFFS,
    SEEDS,
    field_draw,
    fluorescence_targets,
    open_bundle,
    read_marker,
    ridge_readouts,
)

SIZES = (1, 4, 16, 64, 256)
BUDGET = 96
METRICS = ("hits", "absolute_hit_difference", "replaced_cells")


def shortlist(scores, ids, k=BUDGET):
    """Select the largest scores, resolving boundary ties by ascending cell ID."""
    cutoff = np.partition(scores, -k)[-k]
    above = np.flatnonzero(scores > cutoff)
    ties = np.flatnonzero(scores == cutoff)
    places = k - len(above)
    if len(ties) > places:
        ties = ties[np.argsort(ids[ties])[:places]]
    return np.concatenate((above, ties))


def nested_targets(grades, replicates, rng, sizes=SIZES):
    """Draw disjoint bundles, using nested prefixes for the sizes within each bundle."""
    largest = max(sizes)
    values = partial_assignments(grades, 0.5, replicates * largest, rng)
    values = values.reshape(len(grades), replicates, largest)
    return [values[:, :, :m].mean(axis=2) for m in sizes]


def marker_result(task):
    root, marker, name, replicates, mc_seed = task
    source = 1
    x, train = read_marker(root, 1, marker)
    candidates, held = read_marker(root, 0, marker)
    ids = held["ids"]
    hits = np.zeros(len(ids), dtype=bool)
    hits[shortlist(held["fluorescence"], ids, (len(ids) + 9) // 10)] = True
    rows = []
    with threadpool_limits(1):
        for seed in SEEDS:
            sample, folds = field_draw(train, seed, marker)
            labels = fluorescence_targets(train["fluorescence"][sample])
            design = x[sample] - x[sample].mean(axis=0)
            gram = design.T @ design
            for q in (20, 1):
                col = 1 + 2 * CUTOFFS.index(q)
                gate, excess = labels[:, col : col + 2].T
                positive = gate.astype(bool)
                grades = excess[positive] / excess[positive].mean()
                _, penalty = ridge_readouts(design, gate[:, None], folds)
                factor = cho_factor(
                    gram + len(design) * penalty.item() * np.eye(len(gram))
                )
                ridge_map = cho_solve(factor, design[positive].T)

                mean_scores = candidates @ (ridge_map @ (1 + 0.5 * (grades - 1)))
                selected = shortlist(mean_scores, ids)
                in_reference = np.zeros(len(ids), dtype=bool)
                in_reference[selected] = True
                ref_hits = hits[selected].sum()
                gap = mean_scores[selected].min() - mean_scores[~in_reference].max()
                rng = np.random.default_rng([mc_seed, source, marker, seed, q])
                targets = nested_targets(grades, replicates, rng)
                for size, target in zip(SIZES, targets):
                    scores = (candidates @ (ridge_map @ target)).T
                    measurements = []
                    for one_score in scores:
                        cells = shortlist(one_score, ids)
                        count = hits[cells].sum()
                        replacements = (~in_reference[cells]).sum()
                        measurements.append(
                            (count, abs(count - ref_hits), replacements)
                        )
                    values = np.asarray(measurements)
                    means = values.mean(axis=0)
                    # Independent bundles within this fit. Sizes share prefixes.
                    mc_var = values.var(axis=0, ddof=1) / replicates
                    rows.append(
                        (
                            source,
                            name,
                            seed,
                            q,
                            size,
                            replicates,
                            ref_hits,
                            gap,
                            *means,
                            *mc_var,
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
            "ensemble_size",
            "mc_replicates",
            "reference_hits",
            "reference_gap",
            *METRICS,
            *(f"{metric}_mc_var" for metric in METRICS),
        ],
    )
    groups = cases.groupby(["source", "upper_percent", "ensemble_size"], sort=False)
    summary = groups[["reference_hits", *METRICS]].mean()
    summary["reference_minus_ensemble"] = summary.reference_hits - summary.hits
    for metric in METRICS:
        total_var = groups[f"{metric}_mc_var"].sum()
        summary[f"{metric}_mc_se"] = np.sqrt(total_var) / groups.size()
    out.mkdir(parents=True, exist_ok=True)
    cases.to_csv(out / "ensemble_cases.csv", index=False)
    summary.to_csv(out / "ensemble.csv")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("--out", type=Path, default=Path("reproduced/grade-channel"))
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument("--replicates", type=int, default=32)
    cli.add_argument("--mc-seed", type=int, default=904871)
    args = cli.parse_args()
    if args.replicates < 2:
        cli.error("--replicates must be at least two")
    with open_bundle(args.inputs) as (root, markers):
        tasks = [
            (root, j, name, args.replicates, args.mc_seed)
            for j, name in enumerate(markers)
        ]
        with ProcessPoolExecutor(args.jobs) as pool:
            rows = [row for block in pool.map(marker_result, tasks) for row in block]
    write_results(rows, args.out)


if __name__ == "__main__":
    main()
