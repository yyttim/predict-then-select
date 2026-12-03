"""Verify the gate contrast when membership and positive excess select exactly the same cells."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from reproduce import SEEDS, field_draw, open_bundle, read_marker, ridge_readouts


def screen(task):
    root, marker = task
    x, train = read_marker(root, 1, marker)
    z, held = read_marker(root, 0, marker)
    ids = held["ids"]
    gold = np.lexsort((ids, -held["fluorescence"]))
    high = np.zeros(len(ids), bool)
    high[gold[: (len(ids) + 9) // 10]] = True
    rows = []
    with threadpool_limits(1):
        for seed in SEEDS:
            take, folds = field_draw(train, seed, marker)
            y = train["fluorescence"][take]
            ordered = np.sort(y)
            log_y = np.log(np.maximum(y, 0.001)).astype(float)
            for q in (20, 1):
                n = max(2, (len(y) * q + 99) // 100)
                cut = (
                    float(np.log(max(ordered[-n], 0.001)))
                    + float(np.log(max(ordered[-n - 1], 0.001)))
                ) / 2
                member = y >= ordered[-n]
                excess = np.maximum(log_y - cut, 0)
                if not np.array_equal(excess > 0, member):
                    raise ValueError("The gate boundary is tied in this sample")
                heads, _ = ridge_readouts(
                    x[take], np.column_stack((member, excess)), folds
                )
                binary, graded = (
                    high[np.lexsort((ids, -s))[:96]].sum() for s in (z @ heads).T
                )
                rows.append((q, binary, graded))
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (
        open_bundle(args.inputs) as (root, markers),
        ProcessPoolExecutor(args.jobs) as pool,
    ):
        cases = [
            row
            for group in pool.map(screen, [(root, j) for j in range(len(markers))])
            for row in group
        ]
    means = (
        pd.DataFrame(cases, columns=["upper_percent", "binary_hits", "graded_hits"])
        .groupby("upper_percent")
        .mean()
    )
    means["gain_pp"] = (means.graded_hits - means.binary_hits) * 100 / 96
    means.to_csv(args.out / "midpoint.csv")


if __name__ == "__main__":
    main()
