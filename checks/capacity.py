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
    family_bounds,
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
    root, source, marker = task
    x, train = read_marker(root, source, source, marker)
    test, held = read_marker(root, source, 1 - source, marker)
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


def write_results(scores, out):
    # Axes are bootstrap draw, source, method, and selected fraction.
    wide = scores[:, :, 1] - scores[:, :, 0]
    narrow = scores[:, :, 3] - scores[:, :, 2]
    keys = {
        "source": np.repeat([0, 1], len(FRACTIONS)),
        "selected_fraction": [f"{pct}%" for pct in FRACTIONS] * 2,
    }
    out.mkdir(parents=True, exist_ok=True)
    gains = []
    interaction = wide - narrow
    for cutoff, effect in [(20, wide), (1, narrow), (None, interaction)]:
        matrix = effect.reshape(len(effect), -1)
        lo, hi = family_bounds(matrix)
        frame = pd.DataFrame(
            dict(**keys, change_in_precision_pp=matrix[0], lo=lo, hi=hi)
        )
        if cutoff is None:
            frame.to_csv(out / "selection_size.csv", index=False, float_format="%.8g")
        else:
            frame.insert(2, "training_upper_percent", cutoff)
            gains.append(frame)
    pd.concat(gains, ignore_index=True).to_csv(
        out / "selection_size_gains.csv", index=False, float_format="%.8g"
    )
    # Exploratory comparison of the smallest and largest shortlist fractions.
    difference = interaction[:, :, 0] - interaction[:, :, -1]
    lo, hi = family_bounds(difference)
    for source in (0, 1):
        print(
            f"Source {source}, interaction at 1% minus 10% selected: "
            f"{difference[0, source]:.2f} pp [{lo[source]:.2f}, {hi[source]:.2f}]"
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path, help="screening inputs ZIP or directory")
    cli.add_argument("--out", type=Path, default=Path("reproduced"))
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    with open_bundle(args.inputs) as (root, markers):
        tasks = [(root, s, m) for s in (0, 1) for m in range(len(markers))]
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            scores = np.stack(list(pool.map(screen_marker, tasks)))
    scores = scores.reshape(2, len(markers), N_BOOT + 1, len(TARGETS), len(FRACTIONS))
    write_results(scores.mean(axis=1).transpose(1, 0, 2, 3), args.out)


if __name__ == "__main__":
    main()
