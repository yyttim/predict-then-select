"""Check field adjustment on the original and three reflected image views."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from checks.field_upper_tail import adjust_field_means
from checks.objective_families import targets
from checks.orientation.screen import fit, validate, view_bank
from reproduce import SEEDS, family_bounds, field_draw, open_bundle, paired_resamples, shortlist_hits


def upper_labels(y, reference):
    excess = targets(y, reference)[0][:, 1]
    return np.column_stack((excess, excess))


def marker_screen(task):
    root, folder, marker = task
    with threadpool_limits(1):
        views, mean, src = view_bank(root, folder, 1, marker)
        held_views, test, held = view_bank(root, folder, 0, marker)
        del held_views
        gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
        blocks, draws, weights = paired_resamples(held, 1, marker, len(SEEDS))
        counts = np.zeros((len(draws), 2))
        for i, seed in enumerate(SEEDS):
            mask, folds = field_draw(src, seed, marker)
            fields = src["field"][mask]

            def adjust(response, train):
                adjusted, _ = adjust_field_means(response[:, 1], fields[train])
                return np.column_stack((response[:, 0], adjusted))

            _, coef = fit(views, mean, np.flatnonzero(mask), src["fluorescence"][mask],
                          folds, upper_labels, training_transform=adjust)
            scores = test @ coef
            orders = np.stack([np.lexsort((held["ids"], -s)) for s in scores.T])
            counts += weights[:, i, None] * shortlist_hits(gold, orders, blocks, draws)
        return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("views", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    with open_bundle(args.inputs) as (root, markers), ProcessPoolExecutor(args.jobs) as workers:
        validate(root, args.views)
        results = list(workers.map(marker_screen, [(root, args.views, j) for j in range(len(markers))]))
    means = np.mean(results, axis=0)
    gain = means[:, 1] - means[:, 0]
    lo, hi = family_bounds(gain[:, None])
    row = [means[0, 0], means[0, 1], gain[0], lo[0], hi[0]]
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row], columns=["upper_tail_hits", "adjusted_hits", "gain", "lo", "hi"]).to_csv(
        args.out / "four_view.csv", index=False, float_format="%.9g"
    )


if __name__ == "__main__":
    main()
