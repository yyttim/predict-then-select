"""Repeat the ListNet and fluorescence regression comparison on fresh draws of training fields."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from checks.feature_crossover import COMPONENTS
from checks.listnet import listnet_readout
from reproduce import PENALTIES, field_draw, open_bundle, read_marker, ridge_readouts

BUDGETS = (16, 64, 256, 1024)
SEEDS = 50_000_000 + np.random.default_rng(20261201).choice(
    5_000_000, size=40, replace=False
)


def screen_marker(task):
    root, marker, budget = task
    train_x, train = read_marker(root, 1, marker)
    held_x, held = read_marker(root, 0, marker)
    order = np.lexsort((held["ids"], -held["fluorescence"]))
    high = np.zeros(len(order), dtype=bool)
    high[order[: (len(order) + 9) // 10]] = True
    full = budget >= len(np.unique(train["field"][train["fit"]]))
    seeds = (103,) if full else SEEDS
    hits = np.empty((len(seeds), len(COMPONENTS), 2), dtype=int)
    with threadpool_limits(1):
        for draw, seed in enumerate(seeds):
            keep, folds = field_draw(train, int(seed), marker, None if full else budget)
            y = train["fluorescence"][keep]
            for j, width in enumerate(COMPONENTS):
                x = train_x[keep, :width]
                raw, _ = ridge_readouts(x, y[:, None], folds)
                ranker, _ = listnet_readout(x, y, folds, PENALTIES)
                scores = held_x[:, :width] @ np.column_stack((raw, ranker))
                for method, score in enumerate(scores.T):
                    selected = np.lexsort((held["ids"], -score))[:96]
                    hits[draw, j, method] = high[selected].sum()
    # A slide that has exhausted its fields contributes one fixed list to each draw.
    return np.broadcast_to(hits, (len(SEEDS), len(COMPONENTS), 2)).copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    rows = []
    with (
        open_bundle(args.inputs) as (root, markers),
        ProcessPoolExecutor(max_workers=args.jobs) as pool,
    ):
        for budget in BUDGETS:
            tasks = [(root, j, budget) for j in range(len(markers))]
            panel = np.stack(list(pool.map(screen_marker, tasks))).mean(axis=0)
            for j, width in enumerate(COMPONENTS):
                raw, ranker = panel[:, j].T
                gap = ranker - raw
                rows.append(
                    (
                        budget,
                        width,
                        raw.mean(),
                        ranker.mean(),
                        gap.mean(),
                        (gap > 0).sum(),
                        (gap == 0).sum(),
                        (gap < 0).sum(),
                    )
                )
    columns = (
        "fields components raw_hits listnet_hits listnet_minus_raw wins ties losses"
    )
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns.split()).to_csv(
        args.out / "field_resampling.csv", index=False, float_format="%.8g"
    )


if __name__ == "__main__":
    main()
