"""Compare rankings from full-order and upper-fifth training across image feature counts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from checks.feature_crossover import COMPONENTS, bounds, contraction_bounds
from checks.listmle import listmle_readout
from checks.listnet import listnet_readout
from checks.ranknet import fit_ranknet
from checks.ranksvm import fit_ranksvm
from reproduce import (
    PENALTIES,
    family_bounds,
    field_draw,
    open_bundle,
    paired_resamples,
    read_marker,
    ridge_readouts,
    shortlist_hits,
)

RANKERS = (
    "RankNet",
    "RankNet20",
    "RankSVM",
    "RankSVM20",
    "ListMLE",
    "ListMLE20",
    "ListNet",
)


def scores_for_marker(task):
    root, marker = task
    x, train = read_marker(root, 1, marker)
    held_x, held = read_marker(root, 0, marker)
    take, folds = field_draw(train, 103, marker, fields=None)
    labels, ids = train["fluorescence"][take], train["ids"][take]
    gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
    blocks, draws, _ = paired_resamples(held, 1, marker, 1)
    results = []
    with threadpool_limits(1):
        for size in COMPONENTS:
            features = np.ascontiguousarray(x[take, :size])
            raw, _ = ridge_readouts(features, labels[:, None], folds)
            slopes = [raw]
            for ranker in (fit_ranknet, fit_ranksvm):
                for upper in (False, True):
                    w, _ = ranker(features, labels, folds, upper=upper)
                    slopes.append(w)
            for upper in (False, True):
                w, _ = listmle_readout(features, labels, ids, folds, upper=upper)
                slopes.append(w)
            w, _ = listnet_readout(features, labels, folds, PENALTIES)
            slopes.append(w)
            predictions = held_x[:, :size] @ np.column_stack(slopes)
            orders = np.stack([np.lexsort((held["ids"], -s)) for s in predictions.T])
            results.append(shortlist_hits(gold, orders.astype(np.int32), blocks, draws))
    return np.stack(results, axis=1)


def training_range_contrasts(hits):
    """Paired changes in Precision@96 from restricting the order to the upper fifth."""
    rankers = ("RankNet", "RankSVM", "ListMLE")
    methods = ("raw", *RANKERS)
    gains = np.stack(
        [
            hits[..., methods.index(name + "20")] - hits[..., methods.index(name)]
            for name in rankers
        ],
        axis=-1,
    )
    # One simultaneous family covers every ranker at every feature count.
    gains_pp = gains.reshape(len(hits), -1) * (100 / 96)
    lo, hi = family_bounds(gains_pp)
    return pd.DataFrame(
        {
            "components": np.repeat(COMPONENTS, len(rankers)),
            "ranker": np.tile(rankers, len(COMPONENTS)),
            "upper_minus_full_pp": gains_pp[0],
            "lo_pp": lo,
            "hi_pp": hi,
        }
    )


def summarize(fits, out):
    hits = np.mean(fits, axis=0)
    training_range_contrasts(hits).to_csv(
        out / "ranker_training_range.csv", index=False, float_format="%.8g"
    )
    gaps = hits[..., 1:] - hits[..., :1]
    lo, hi = bounds(gaps, 3.488625084576038)
    rows = [
        (
            1,
            size,
            name,
            hits[0, j, 0],
            hits[0, j, k + 1],
            gaps[0, j, k],
            lo[j, k],
            hi[j, k],
        )
        for j, size in enumerate(COMPONENTS)
        for k, name in enumerate(RANKERS)
    ]
    pd.DataFrame(
        rows,
        columns=[
            "source",
            "components",
            "ranker",
            "raw_hits",
            "ranker_hits",
            "ranker_minus_raw",
            "lo",
            "hi",
        ],
    ).to_csv(out / "rank_losses.csv", index=False, float_format="%.8g")
    changes = gaps[:, 0] - gaps[:, -1]
    lo, hi = bounds(changes, 2.906409554825651)
    rows = [
        (1, m, gaps[0, 0, k], gaps[0, -1, k], changes[0, k], lo[k], hi[k])
        for k, m in enumerate(RANKERS)
    ]
    pd.DataFrame(
        rows,
        columns=[
            "source",
            "ranker",
            "gap_at_8",
            "gap_at_128",
            "eight_minus_128",
            "lo",
            "hi",
        ],
    ).to_csv(out / "rank_loss_changes.csv", index=False, float_format="%.8g")
    lo, hi = contraction_bounds(gaps, 3.254663065324974)
    rows = []
    for j, size in enumerate((64, 96)):
        for k, name in enumerate(RANKERS):
            early, late = gaps[0, 0, k], gaps[0, COMPONENTS.index(size), k]
            rows.append(
                (1, size, name, early, late, abs(early) - abs(late), lo[j, k], hi[j, k])
            )
    pd.DataFrame(
        rows,
        columns=[
            "source",
            "higher_components",
            "ranker",
            "gap_at_8",
            "gap_at_higher",
            "absolute_gap_reduction",
            "lo",
            "hi",
        ],
    ).to_csv(out / "rank_loss_contractions.csv", index=False, float_format="%.8g")
    np.savez_compressed(
        out / "ranker_resamples.npz",
        hits=hits,
        components=COMPONENTS,
        methods=("raw", *RANKERS),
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
        fits = list(pool.map(scores_for_marker, tasks))
    summarize(fits, args.out)


if __name__ == "__main__":
    main()
