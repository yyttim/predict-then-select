"""Refit the nested training-field comparison used in the training-size figure."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from reproduce import (
    N_BOOT,
    family_bounds,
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
    root, b, j = task
    x, train = read_marker(root, b, b, j)
    test, held = read_marker(root, b, 1 - b, j)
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


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("--out", type=Path, default=Path("reproduced"))
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    with open_bundle(args.inputs) as (root, markers):
        tasks = [(root, b, j) for b in (0, 1) for j in range(len(markers))]
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            effects = np.stack(list(pool.map(screen_marker, tasks)))
    mean = effects.reshape(2, len(markers), N_BOOT + 1, len(BUDGETS)).mean(axis=1)
    values = mean.transpose(1, 0, 2).reshape(N_BOOT + 1, -1)
    lo, hi = family_bounds(values)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "source": np.repeat([0, 1], len(BUDGETS)),
            "training_fields": [64, 256, 1024, "all"] * 2,
            "change": values[0],
            "lo": lo,
            "hi": hi,
        }
    ).to_csv(args.out / "training_size.csv", index=False)


if __name__ == "__main__":
    main()
