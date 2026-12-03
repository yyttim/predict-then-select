"""Refit the matched training targets and vary only the fraction shortlisted."""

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
    field_draw,
    fluorescence_targets,
    open_bundle,
    paired_resamples,
    read_marker,
    ridge_readouts,
)

FRACTIONS = (1, 5, 10)
TARGETS = ("gate20%", "cens_log20%", "gate1%", "cens_log1%")


@njit
def pool_cutoffs(gold, block, draws):
    """Compute shortlist sizes and the measured top tenth in each resampled pool."""
    sizes = np.bincount(block)
    quotas = np.empty((len(draws), len(FRACTIONS)), np.int32)
    boundary = np.empty(len(draws), np.int32)
    remaining = np.empty(len(draws), np.int32)
    for d, mult in enumerate(draws):
        n = (sizes * mult).sum()
        for k, percent in enumerate(FRACTIONS):
            quotas[d, k] = (n * percent + 99) // 100
        # Repeated copies of a cell may straddle the top-decile boundary.
        left = (n + 9) // 10
        for pos, cell in enumerate(gold):
            copies = mult[block[cell]]
            if copies >= left:
                boundary[d], remaining[d] = pos, left
                break
            left -= copies
    return quotas, boundary, remaining


@njit
def ranked_precision(ranked_blocks, ranked_truth, draws, quotas, boundary, remaining):
    """Score nested shortlists exactly, including partially selected cell copies."""
    result = np.empty((len(draws), len(ranked_blocks), quotas.shape[1]))
    for d, mult in enumerate(draws):
        for m in range(len(ranked_blocks)):
            filled = hits = k = 0
            for pos, group in enumerate(ranked_blocks[m]):
                copies = mult[group]
                truth = ranked_truth[m, pos]
                eligible = 0
                if truth < boundary[d]:
                    eligible = copies
                elif truth == boundary[d]:
                    eligible = remaining[d]
                while k < quotas.shape[1] and quotas[d, k] <= filled + copies:
                    quota = quotas[d, k]
                    found = hits + min(quota - filled, eligible)
                    result[d, m, k] = 100.0 * found / quota
                    k += 1
                if k == quotas.shape[1]:
                    break
                hits += eligible
                filled += copies
    return result


def screen_marker(task):
    root, marker = task
    source = 1
    x, train = read_marker(root, 1, marker)
    test, held = read_marker(root, 0, marker)
    gold = np.lexsort((held["ids"], -held["fluorescence"]))
    truth_rank = np.argsort(gold).astype(np.int32)
    block, draws, weights = paired_resamples(held, source, marker, len(SEEDS))
    cutoffs = pool_cutoffs(gold, block, draws)
    target_indices = [METHODS.index(name) for name in TARGETS]
    result = np.zeros((N_BOOT + 1, len(TARGETS), len(FRACTIONS)))
    with threadpool_limits(1):
        for draw, seed in enumerate(SEEDS):
            sample, folds = field_draw(train, seed, marker)
            labels = fluorescence_targets(train["fluorescence"][sample])
            coef, _ = ridge_readouts(x[sample], labels[:, target_indices], folds)
            scores = test @ coef
            order = np.stack([np.lexsort((held["ids"], -s)) for s in scores.T])
            precision = ranked_precision(
                block[order], truth_rank[order], draws, *cutoffs
            )
            result += weights[:, draw, None, None] * precision
    return result


def summarize(fits, out):
    means = np.mean(fits, axis=0)
    np.savez_compressed(
        out / "quota_resamples.npz", precision=means, methods=TARGETS, percent=FRACTIONS
    )
    broad = means[:, 1] - means[:, 0]
    extreme = means[:, 3] - means[:, 2]
    pairs = []
    # Fixed max-t calibrations from the original paired quota comparisons.
    for q, effects, critical in [
        (20, broad, 2.5280192378476913),
        (1, extreme, 2.5095688432443404),
        (None, broad - extreme, 2.5624713122292446),
    ]:
        margin = critical * effects[1:].std(axis=0, ddof=1)
        table = pd.DataFrame(
            {
                "source": 1,
                "selected_fraction": [f"{pct}%" for pct in FRACTIONS],
                "change_in_precision_pp": effects[0],
                "lo": effects[0] - margin,
                "hi": effects[0] + margin,
            }
        )
        if q is None:
            table.to_csv(out / "selection_size.csv", index=False, float_format="%.8g")
        else:
            table.insert(2, "training_upper_percent", q)
            pairs.append(table)
    pd.concat(pairs, ignore_index=True).to_csv(
        out / "selection_size_gains.csv", index=False, float_format="%.8g"
    )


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
