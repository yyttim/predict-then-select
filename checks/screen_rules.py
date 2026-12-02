"""Test which screening rules, slide structure and source-only model choices affect yield."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from reproduce import (
    CUTOFFS,
    METHODS,
    SEEDS,
    field_draw,
    fluorescence_targets,
    open_bundle,
    read_marker,
    ridge_readouts,
)

HIT_PERCENT = (2, 5, 10, 20)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cv_slopes(x, y, groups, seed):
    """Tune the penalty using only the training side of an outer field fold."""
    rng = np.random.default_rng(seed)
    inner = np.full(len(groups), -1)
    for k, part in enumerate(np.array_split(rng.permutation(np.unique(groups)), 3)):
        inner[np.isin(groups, part)] = k
    return ridge_readouts(x, fluorescence_targets(y), inner)[0]


def prepare(task):
    root, dest, j = task
    b = 1
    x, tr = read_marker(root, 1, j)
    with np.load(root / "batch0_rows.npz") as held:
        pool_size = int((held["marker"] == j).sum())
    all_w, utility, all_rho = [], [], []
    with threadpool_limits(1):
        for seed in SEEDS:
            use, folds = field_draw(tr, seed, j)
            xx, yy = x[use], tr["fluorescence"][use]
            block, uid = tr["block"][use], tr["ids"][use]
            u, rho = [], []
            for h in range(3):
                keep = folds != h
                w = cv_slopes(
                    xx[keep], yy[keep], block[keep], [11817, int(seed), b, j, h]
                )
                scores = xx[~keep] @ w
                values, ids = yy[~keep], uid[~keep]
                high = np.zeros(len(values), bool)
                high[np.lexsort((ids, -values))[: (len(values) + 9) // 10]] = True
                slots = max(1, int(np.ceil(len(values) * 96 / pool_size)))
                u.append([high[np.lexsort((ids, -s))[:slots]].mean() for s in scores.T])
                rr = rankdata(scores, axis=0)
                truth = rankdata(values)
                den = np.sqrt(
                    np.sum((rr - rr.mean(0)) ** 2, axis=0)
                    * np.sum((truth - truth.mean()) ** 2)
                )
                rho.append(
                    np.divide(
                        (truth - truth.mean()) @ (rr - rr.mean(0)),
                        den,
                        out=np.zeros(len(w.T)),
                        where=den > 0,
                    )
                )
            utility.append(np.mean(u, axis=0))
            all_rho.append(np.mean(rho, axis=0))
            all_w.append(ridge_readouts(xx, fluorescence_targets(yy), folds)[0])
    p = dest / f"b{b}_m{j}.npz"
    np.savez_compressed(
        p, weights=all_w, utility=utility, rho=all_rho, pool_size=pool_size
    )
    return p.name, sha(p)


@njit
def count_hits(rankings, gold, group, draws, qs):
    pop = np.bincount(group)
    inv = np.empty_like(gold)
    inv[gold] = np.arange(len(gold))
    out = np.zeros((len(draws), len(rankings), len(qs)), np.int16)
    boundaries = np.empty(len(qs), np.int32)
    remaining = np.empty(len(qs), np.int32)
    for d, weights in enumerate(draws):
        n = (pop * weights).sum()
        pos = 0
        passed = 0
        for h, q in enumerate(qs):
            target = (q * n + 99) // 100
            while passed + weights[group[gold[pos]]] < target:
                passed += weights[group[gold[pos]]]
                pos += 1
            boundaries[h] = pos
            remaining[h] = target - passed
        for z, order in enumerate(rankings):
            left = 96
            for cell in order:
                mult = min(left, weights[group[cell]])
                for h in range(len(qs)):
                    if inv[cell] < boundaries[h]:
                        out[d, z, h] += mult
                    elif inv[cell] == boundaries[h]:
                        out[d, z, h] += min(mult, remaining[h])
                left -= mult
                if left == 0:
                    break
            if left:
                raise ValueError("Incomplete score order")
    return out


def rank_exchanges(graded, control, high, slots=96):
    """Count exchanged cells in ranks k+1 to 2k and past 2k of the other order."""
    entrants = np.setdiff1d(graded[:slots], control[:slots], assume_unique=True)
    departures = np.setdiff1d(control[:slots], graded[:slots], assume_unique=True)
    near_in = np.isin(entrants, control[slots : 2 * slots])
    near_out = np.isin(departures, graded[slots : 2 * slots])
    counts = []
    for entered, left in (
        (entrants[near_in], departures[near_out]),
        (entrants[~near_in], departures[~near_out]),
    ):
        counts.append((len(entered), len(left), high[entered].sum(), high[left].sum()))
    return counts


def assess(task):
    root, heads, j = task
    x, held = read_marker(root, 0, j)
    ids = held["ids"]
    gold = np.lexsort((ids, -held["fluorescence"]))
    high = np.zeros(len(gold), bool)
    high[gold[: (len(gold) + 9) // 10]] = True
    rows = []
    with np.load(heads / f"b1_m{j}.npz") as fits, threadpool_limits(1):
        for seed, w in zip(SEEDS, fits["weights"], strict=True):
            orders = np.stack([np.lexsort((ids, -s)) for s in (x @ w).T])
            for q in CUTOFFS:
                graded = orders[METHODS.index(f"cens_log{q}%")]
                controls = [f"gate{q}%"] + (["raw"] if q == 20 else [])
                for method in controls:
                    old = orders[METHODS.index(method)]
                    for band, counts in zip(
                        ("97-192", "193+"),
                        rank_exchanges(graded, old, high),
                        strict=True,
                    ):
                        rows.append((1, j, seed, q, method, band, *counts))
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    heads = args.out / "heads"
    heads.mkdir(exist_ok=True, parents=True)
    with (
        open_bundle(args.inputs) as (root, markers),
        ProcessPoolExecutor(args.jobs) as pool,
    ):
        tasks = [(root, heads, j) for j in range(len(markers))]
        hashes = dict(pool.map(prepare, tasks))
        (args.out / "lock.json").write_text(json.dumps({"heads": hashes}, indent=2))
        rows = [r for per_marker in pool.map(assess, tasks) for r in per_marker]
    df = pd.DataFrame(
        rows,
        columns=[
            "source",
            "marker",
            "draw",
            "upper_percent",
            "control",
            "other_rank",
            "entered",
            "left",
            "high_entered",
            "high_left",
        ],
    )
    groups = df.groupby(["source", "upper_percent", "control", "other_rank"])
    totals = groups[["entered", "left", "high_entered", "high_left"]].sum()
    totals.insert(0, "paired_lists", groups.size())
    totals["net_hits_per_list"] = (
        totals.high_entered - totals.high_left
    ) / totals.paired_lists
    totals.to_csv(args.out / "rank_exchanges.csv")


if __name__ == "__main__":
    main()
