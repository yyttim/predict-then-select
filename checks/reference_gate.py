"""Count shortlist hits against a fluorescence cutoff set on the source sample."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from threadpoolctl import threadpool_limits

from reproduce import (
    METHODS,
    N_BOOT,
    SEEDS,
    family_bounds,
    field_draw,
    fluorescence_targets,
    open_bundle,
    read_marker,
    ridge_readouts,
)

TARGETS = ("raw", "gate10%", "gate20%", "cens_log20%", "gate1%", "cens_log1%")
SELECTED = [METHODS.index(t) for t in TARGETS]


@njit
def fixed_gate_hits(orders, high, blocks, copies):
    out = np.zeros((len(copies), len(orders)), np.uint8)
    for i, weights in enumerate(copies):
        for j, ranking in enumerate(orders):
            free = 96
            for cell in ranking:
                count = min(weights[blocks[cell]], free)
                if high[cell]:
                    out[i, j] += count
                free -= count
                if not free:
                    break
            if free:
                raise ValueError("The resampled candidate pool cannot fill the list")
    return out


def evaluate(task):
    root, b, j = task
    source, train = read_marker(root, b, b, j)
    test, held = read_marker(root, b, 1 - b, j)
    groups, blocks = np.unique(held["block"], return_inverse=True)
    rng = np.random.default_rng(75011 + b * 919 + j)
    copies = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), N_BOOT)
    copies = np.vstack((np.ones(len(groups), dtype=int), copies))
    rng = np.random.default_rng(610231 + b)
    draws = rng.multinomial(len(SEEDS), np.full(len(SEEDS), 1 / len(SEEDS)), N_BOOT)
    draws = np.vstack((np.ones(len(SEEDS)), draws)) / len(SEEDS)
    totals = np.zeros((N_BOOT + 1, len(TARGETS)))
    cases = []
    with threadpool_limits(1):
        for i, seed in enumerate(SEEDS):
            use, folds = field_draw(train, seed, j)
            y = train["fluorescence"][use]
            gate = np.sort(y)[-((len(y) + 9) // 10)]
            scores, _ = ridge_readouts(
                source[use], fluorescence_targets(y)[:, SELECTED], folds
            )
            orders = np.stack(
                [np.lexsort((held["ids"], -s)) for s in (test @ scores).T]
            )
            high = held["fluorescence"] >= gate
            counts = fixed_gate_hits(orders, high, blocks, copies)
            direct = high[orders[:, :96]].sum(1)
            np.testing.assert_array_equal(counts[0], direct)
            totals += draws[:, i, None] * counts
            cases.append([b, j, int(seed), gate, high.mean(), *direct])
    return totals, cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    with open_bundle(args.bundle) as (root, markers):
        tasks = [(root, b, j) for b in (0, 1) for j in range(len(markers))]
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(evaluate, tasks))
    cases = pd.DataFrame(
        [row for _, rows in results for row in rows],
        columns=[
            "source",
            "marker",
            "draw",
            "reference_cutoff",
            "candidate_hit_fraction",
            *TARGETS,
        ],
    )
    cases["marker"] = cases["marker"].map(dict(enumerate(markers)))
    means = (
        np.stack([a for a, _ in results])
        .reshape(2, len(markers), N_BOOT + 1, -1)
        .mean(1)
    )
    measures = []
    for group in means:
        by_target = dict(zip(TARGETS, group.T))
        wide = by_target["cens_log20%"] - by_target["gate20%"]
        narrow = by_target["cens_log1%"] - by_target["gate1%"]
        measures.extend([wide, narrow, wide - narrow])
    columns = np.column_stack(measures)
    lo, hi = family_bounds(columns)
    contrasts = pd.DataFrame(
        {
            "source": np.repeat([0, 1], 3),
            "contrast": [
                "graded_minus_binary_20",
                "graded_minus_binary_1",
                "wide_minus_narrow",
            ]
            * 2,
            "hits": columns[0],
            "lo": lo,
            "hi": hi,
        }
    )
    args.out.mkdir(parents=True, exist_ok=True)
    cases.to_csv(args.out / "source_gate_draws.csv", index=False)
    by_marker = cases.groupby(["source", "marker"], as_index=False)[
        ["candidate_hit_fraction", *TARGETS]
    ].mean()
    by_marker.to_csv(args.out / "source_gate_markers.csv", index=False)
    contrasts.to_csv(args.out / "source_gate_contrasts.csv", index=False)


if __name__ == "__main__":
    main()
