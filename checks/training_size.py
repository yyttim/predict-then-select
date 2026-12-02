"""Refit the nested training-field comparison used in the training-size figure."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from reproduce import (
    N_BOOT,
    field_draw,
    fluorescence_targets,
    open_bundle,
    paired_resamples,
    read_marker,
    ridge_readouts,
    shortlist_hits,
)

SEEDS = (103, 307, 509, 701, 907, 1103)
BUDGETS = (64, 256, 1024, None)


def screen_marker(task):
    root, j = task
    b = 1
    x, train = read_marker(root, 1, j)
    test, held = read_marker(root, 0, j)
    gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
    block, draws, weights = paired_resamples(held, b, j, len(SEEDS))
    n_fields = len(np.unique(train["field"][train["fit"]]))
    effects = np.zeros((N_BOOT + 1, len(BUDGETS)))
    with threadpool_limits(1):
        for k, budget in enumerate(BUDGETS):
            all_fields = budget is None or budget >= n_fields
            for i, seed in enumerate(SEEDS[:1] if all_fields else SEEDS):
                sampled, folds = field_draw(train, seed, j, budget)
                labels = fluorescence_targets(train["fluorescence"][sampled])
                coef, _ = ridge_readouts(x[sampled], labels[:, [1, 2, -2, -1]], folds)
                scores = test @ coef
                order = np.stack([np.lexsort((held["ids"], -v)) for v in scores.T])
                b20, q20, b1, q1 = shortlist_hits(
                    gold, order.astype(np.int32), block, draws
                ).T
                effects[:, k] += (q20 - b20 - q1 + b1) * (
                    1 if all_fields else weights[:, i]
                )
    return effects


def summarize(fits, out):
    values = np.mean(fits, axis=0)
    pd.DataFrame(
        {"source": 1, "training_fields": [64, 256, 1024, "all"], "change": values[0]}
    ).to_csv(out / "training_size.csv", index=False)
    np.savez_compressed(out / "training_size_resamples.npz", interaction=values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (
        open_bundle(args.inputs) as (root, markers),
        ProcessPoolExecutor(max_workers=args.jobs) as pool,
    ):
        tasks = [(root, j) for j in range(len(markers))]
        fits = list(pool.map(screen_marker, tasks))
    summarize(fits, args.out)


if __name__ == "__main__":
    main()
