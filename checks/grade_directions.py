"""Test whether finer fluorescence labels give repeatable changes in cell scores."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from checks.calibrated_bands import GATES, band_targets
from reproduce import SEEDS, field_draw, open_bundle, read_marker, ridge_readouts

TARGETS = ("membership", "four_bands", "exact")
MASS_TARGETS = (*TARGETS, "hit_group_means")


def grade_fits(design, fluorescence, folds):
    targets = [band_targets(fluorescence, gate, (1, 4))[0] for gate in GATES]
    if any(not np.any(labels[:, -1]) for labels in targets):
        raise ValueError("A mean-one grade requires positive fluorescence excess inside each gate")
    binary = np.column_stack([labels[:, 0] for labels in targets])
    _, penalties = ridge_readouts(design, binary, folds)
    centered = design - design.mean(0)
    gram = centered.T @ centered / len(design)
    top_decile = fluorescence >= np.sort(fluorescence)[-int(np.ceil(len(design) / 10))]
    slopes, masses = [], []
    for labels, penalty in zip(targets, penalties):
        # Within each side of the hit cutoff, preserve the sum of the exact grades.
        member = labels[:, 0] > 0
        hit_group_means = np.zeros(len(labels))
        for group in (member & top_decile, member & ~top_decile):
            if group.any():
                hit_group_means[group] = labels[group, -1].mean()
        labels = np.column_stack((labels, hit_group_means))
        system = cho_factor(gram + penalty * np.eye(len(gram)))
        slopes.append(cho_solve(system, centered.T @ labels / len(design)))
        masses.append(labels[top_decile].sum(0) / labels.sum(0))
    return slopes, masses


def candidate_pool(features, fluorescence, ids):
    order = np.lexsort((ids, -fluorescence))
    hits = np.zeros(len(ids), dtype=bool)
    hits[order[: (len(ids) + 9) // 10]] = True
    return features, hits, ids


def update_correlation(first, second, i, j):
    centered = []
    for scores in (first, second):
        delta = scores[:, j] - scores[:, i]
        delta -= delta.mean()
        norm = np.linalg.norm(delta)
        # Four bands can already reproduce every reading in a very small gate.
        if norm <= 1e-12 * max(np.linalg.norm(scores[:, i]), np.linalg.norm(scores[:, j])):
            return np.nan
        centered.append(delta / norm)
    return centered[0] @ centered[1]


def marker_directions(task):
    root, marker = task
    x, train = read_marker(root, 1, marker)
    xt, held = read_marker(root, 0, marker)
    reserved = ~train["fit"]
    if np.intersect1d(train["block"][reserved], train["block"][~reserved]).size:
        raise ValueError("Reserved source blocks overlap fitting blocks")
    pools = {
        "source_blocks": candidate_pool(
            x[reserved], train["fluorescence"][reserved], train["ids"][reserved]
        ),
        "held_slide": candidate_pool(xt, held["fluorescence"], held["ids"]),
    }
    changes, masses = [], []
    with threadpool_limits(1):
        for seed in SEEDS:
            take, folds = field_draw(train, seed, marker)
            first, target_mass = grade_fits(x[take], train["fluorescence"][take], folds)
            available = train["fit"] & ~np.isin(train["field"], train["field"][take])
            other, other_folds = field_draw(
                {**train, "fit": available}, seed + 190955, marker
            )
            second, _ = grade_fits(x[other], train["fluorescence"][other], other_folds)
            yields = {}
            for pool, (features, hits, ids) in pools.items():
                for gate, b1, b2 in zip(GATES, first, second):
                    s1, s2 = features @ b1, features @ b2
                    lists = [np.lexsort((ids, -score))[:96] for score in s1.T]
                    yields[pool, gate] = [hits[group].sum() for group in lists]
                    for i, j in combinations(range(len(TARGETS)), 2):
                        entered = np.setdiff1d(lists[j], lists[i], assume_unique=True)
                        left = np.setdiff1d(lists[i], lists[j], assume_unique=True)
                        correlation = update_correlation(s1, s2, i, j)
                        changes.append((
                            marker, pool, gate, TARGETS[i], TARGETS[j],
                            correlation, np.isfinite(correlation),
                            len(entered), hits[entered].sum(), hits[left].sum(),
                            hits[lists[i]].sum(), hits[lists[j]].sum(),
                        ))
            for gate, mass in zip(GATES, target_mass):
                for target, fraction, source_hits, held_hits in zip(
                    MASS_TARGETS, mass, yields["source_blocks", gate], yields["held_slide", gate]
                ):
                    masses.append((gate, target, fraction, source_hits, held_hits))
    return changes, masses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    with open_bundle(args.inputs) as (root, markers), ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(marker_directions, [(root, j) for j in range(len(markers))]))
    keys = ["candidate_pool", "upper_percent", "old_target", "new_target"]
    columns = ["update_correlation", "defined_pair_fraction", "exchanged_cells",
               "hits_entering", "hits_leaving", "old_hits_per_96", "new_hits_per_96"]
    changes = pd.DataFrame(
        [row for changes, _ in results for row in changes], columns=["marker", *keys, *columns]
    ).groupby(["marker", *keys], sort=False, as_index=False)[columns].mean()
    changes = changes.groupby(keys, sort=False, as_index=False)[columns].mean()
    changes["entering_hit_fraction"] = changes.hits_entering / changes.exchanged_cells
    changes["leaving_hit_fraction"] = changes.hits_leaving / changes.exchanged_cells
    masses = pd.DataFrame(
        [row for _, masses in results for row in masses],
        columns=["upper_percent", "target", "target_mass_on_training_hits_fraction",
                 "source_block_hits_per_96", "held_hits_per_96"],
    ).groupby(["upper_percent", "target"], sort=False, as_index=False).mean()
    args.out.mkdir(exist_ok=True, parents=True)
    changes.to_csv(args.out / "grade_directions.csv", index=False, float_format="%.9g")
    masses.to_csv(args.out / "target_mass.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
