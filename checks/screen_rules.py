"""Count where high-expression cells enter and leave the 96-cell shortlist."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from reproduce import (
    METHODS,
    SEEDS,
    field_draw,
    fluorescence_targets,
    open_bundle,
    read_marker,
    ridge_readouts,
)


def rank_exchanges(graded, control, high, slots=96):
    """Count exchanged cells in ranks k+1 to 2k and past 2k of the other order."""
    entrants = np.setdiff1d(graded[:slots], control[:slots], assume_unique=True)
    departures = np.setdiff1d(control[:slots], graded[:slots], assume_unique=True)
    near_in = np.isin(entrants, control[slots : 2 * slots])
    near_out = np.isin(departures, graded[slots : 2 * slots])
    return [
        (len(entered), len(left), high[entered].sum(), high[left].sum())
        for entered, left in (
            (entrants[near_in], departures[near_out]),
            (entrants[~near_in], departures[~near_out]),
        )
    ]


def screen(task):
    root, marker = task
    x, train = read_marker(root, 1, marker)
    z, held = read_marker(root, 0, marker)
    ids = held["ids"]
    gold = np.lexsort((ids, -held["fluorescence"]))
    high = np.zeros(len(ids), bool)
    high[gold[: (len(ids) + 9) // 10]] = True
    columns = [METHODS.index("raw"), METHODS.index("cens_log20%")]
    totals = np.zeros((2, 4), dtype=int)
    with threadpool_limits(1):
        for seed in SEEDS:
            take, fold = field_draw(train, seed, marker)
            labels = fluorescence_targets(train["fluorescence"][take])[:, columns]
            heads, _ = ridge_readouts(x[take], labels, fold)
            raw, graded = (np.lexsort((ids, -scores)) for scores in (z @ heads).T)
            totals += rank_exchanges(graded, raw, high)
    return totals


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
        totals = sum(pool.map(screen, [(root, j) for j in range(len(markers))]))
        n_lists = len(markers) * len(SEEDS)
    df = pd.DataFrame(
        {
            "source": 1,
            "upper_percent": 20,
            "control": "raw",
            "other_rank": ("97-192", "193+"),
            "paired_lists": n_lists,
            "entered": totals[:, 0],
            "left": totals[:, 1],
            "high_entered": totals[:, 2],
            "high_left": totals[:, 3],
            "net_hits_per_list": (totals[:, 2] - totals[:, 3]) / n_lists,
        }
    )
    df.sort_values("other_rank").to_csv(args.out / "rank_exchanges.csv", index=False)


if __name__ == "__main__":
    main()
