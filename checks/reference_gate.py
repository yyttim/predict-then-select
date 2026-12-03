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
    SEEDS,
    field_draw,
    fluorescence_targets,
    open_bundle,
    paired_resamples,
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


def screen(task):
    root, marker = task
    x, train = read_marker(root, 1, marker)
    test, held = read_marker(root, 0, marker)
    block, draws, weights = paired_resamples(held, 1, marker, len(SEEDS))
    total = np.zeros((len(draws), len(TARGETS)))
    with threadpool_limits(1):
        for i, seed in enumerate(SEEDS):
            take, folds = field_draw(train, seed, marker)
            y = train["fluorescence"][take]
            gate = np.sort(y)[-((len(y) + 9) // 10)]
            high = held["fluorescence"] >= gate
            coef, _ = ridge_readouts(
                x[take], fluorescence_targets(y)[:, SELECTED], folds
            )
            orders = np.stack(
                [np.lexsort((held["ids"], -v)) for v in (test @ coef).T]
            ).astype(np.int32)
            total += weights[:, i, None] * fixed_gate_hits(orders, high, block, draws)
    return total


def summarize(fits, out):
    means = np.mean(fits, axis=0)
    wide = means[:, TARGETS.index("cens_log20%")] - means[:, TARGETS.index("gate20%")]
    narrow = means[:, TARGETS.index("cens_log1%")] - means[:, TARGETS.index("gate1%")]
    effects = np.column_stack((wide, narrow, wide - narrow))
    # Original simultaneous calibration for these paired source-cutoff contrasts.
    margin = 2.576806205712862 * effects[1:].std(axis=0, ddof=1)
    pd.DataFrame(
        {
            "source": 1,
            "contrast": [
                "graded_minus_binary_20",
                "graded_minus_binary_1",
                "wide_minus_narrow",
            ],
            "hits": effects[0],
            "lo": effects[0] - margin,
            "hi": effects[0] + margin,
        }
    ).to_csv(out / "source_gate_contrasts.csv", index=False)
    np.savez_compressed(out / "source_gate_resamples.npz", hits=means, methods=TARGETS)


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
        fits = list(pool.map(screen, tasks))
    summarize(fits, args.out)


if __name__ == "__main__":
    main()
