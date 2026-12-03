"""Fit broad membership, two nested cutoffs, and individual log excess to the same fields."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from reproduce import (
    SEEDS,
    field_draw,
    open_bundle,
    paired_resamples,
    read_marker,
    ridge_readouts,
    shortlist_hits,
)

METHODS = ("binary20", "two_gate", "full20")
# Fixed simultaneous 95% critical value for the study's paired label-resolution contrasts.
CRITICAL = 2.483879925127472


def label_targets(fluorescence):
    ordered = np.sort(fluorescence)
    broad, hit = [ordered[-max(2, (q * len(ordered) + 99) // 100)] for q in (20, 10)]
    membership = (fluorescence >= broad).astype(float)
    nested = membership + (fluorescence >= hit)
    excess = np.maximum(
        np.log(np.maximum(fluorescence, 0.001)) - np.log(max(broad, 0.001)), 0
    )
    # Positive rescaling leaves the ridge shortlist unchanged and matches the study fits.
    mean_excess = excess[membership > 0].mean()
    if mean_excess > 0:
        excess /= mean_excess
    return np.column_stack((membership, nested, excess))


def screen_marker(task):
    root, marker = task
    x, train = read_marker(root, 1, marker)
    test_x, held = read_marker(root, 0, marker)
    ids = held["ids"]
    truth_order = np.lexsort((ids, -held["fluorescence"])).astype(np.int32)
    block, draws, weights = paired_resamples(held, 1, marker, len(SEEDS))
    total = np.zeros((len(draws), len(METHODS)))
    cases = []
    with threadpool_limits(1):
        for i, seed in enumerate(SEEDS):
            take, folds = field_draw(train, seed, marker)
            labels = label_targets(train["fluorescence"][take])
            slopes, _ = ridge_readouts(x[take], labels, folds)
            orders = np.stack(
                [np.lexsort((ids, -s)) for s in (test_x @ slopes).T]
            ).astype(np.int32)
            hits = shortlist_hits(truth_order, orders, block, draws)
            total += weights[:, i, None] * hits
            cases.append((1, marker, seed, *hits[0]))
    return total, cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--out", type=Path, default=Path("matched_grades"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with (
        open_bundle(args.inputs) as (root, markers),
        ProcessPoolExecutor(args.jobs) as pool,
    ):
        results = list(
            pool.map(screen_marker, [(root, j) for j in range(len(markers))])
        )
    per_marker = np.stack([total for total, _ in results])
    means = per_marker.mean(axis=0)
    cases = [case for _, rows in results for case in rows]
    pd.DataFrame(cases, columns=["source", "marker_index", "seed", *METHODS]).to_csv(
        args.out / "cases.csv", index=False
    )
    np.savez_compressed(args.out / "resamples.npz", hits=means, methods=METHODS)
    marker_rows = [
        (1, marker, method, per_marker[j, 0, k])
        for j, marker in enumerate(markers)
        for k, method in enumerate(METHODS)
    ]
    pd.DataFrame(marker_rows, columns=["source", "marker", "method", "hits"]).to_csv(
        args.out / "marker_means.csv", index=False
    )
    increments = np.diff(means, axis=1)
    margins = CRITICAL * increments[1:].std(axis=0, ddof=1)
    rows = [
        (
            "two_gate",
            1,
            METHODS[k + 1],
            METHODS[k],
            means[0, k + 1],
            means[0, k],
            increments[0, k],
            increments[0, k] - margins[k],
            increments[0, k] + margins[k],
        )
        for k in range(len(METHODS) - 1)
    ]
    pd.DataFrame(
        rows,
        columns=[
            "family",
            "source",
            "target",
            "control",
            "target_hits",
            "control_hits",
            "gain",
            "lo",
            "hi",
        ],
    ).to_csv(args.out / "contrasts.csv", index=False)


if __name__ == "__main__":
    main()
