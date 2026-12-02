"""Refit fully labeled image readouts at six sizes and measure changes in their relative yield."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from checks.listwise_screen import listwise_slopes
from checks.objective_families import pointwise_slopes
from checks.ranknet import fit_ranknet
from checks.ranksvm import fit_ranksvm
from reproduce import (
    field_draw,
    open_bundle,
    paired_resamples,
    read_marker,
    shortlist_hits,
)

COMPONENTS = (8, 16, 32, 64, 96, 128)
METHODS = ("raw", "classify10", "RankNet", "RankSVM", "ListNet", "ordinal_ridge", "Z20")


def screen_marker(task):
    root, marker = task
    source_x, source_cells = read_marker(root, 1, marker)
    held_x, held = read_marker(root, 0, marker)
    keep, folds = field_draw(source_cells, 103, marker, fields=None)
    y = source_cells["fluorescence"][keep]
    gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
    is_hit = np.zeros(len(gold), dtype=bool)
    is_hit[gold[: (len(gold) + 9) // 10]] = True
    blocks, draws, _ = paired_resamples(held, 1, marker, 1)
    results = []
    exchanges = []
    with threadpool_limits(1):
        for size in COMPONENTS:
            x = source_x[keep, :size]
            raw, classifier, upper_tail = pointwise_slopes(x, y, folds)
            ranknet, _ = fit_ranknet(x, y, folds)
            ranksvm, _ = fit_ranksvm(x, y, folds)
            ordinal, listnet = listwise_slopes(x, y, folds).T
            slopes = np.column_stack(
                (raw, classifier, ranknet, ranksvm, listnet, ordinal, upper_tail)
            )
            predictions = held_x[:, :size] @ slopes
            orders = np.stack(
                [np.lexsort((held["ids"], -scores)) for scores in predictions.T]
            )
            results.append(shortlist_hits(gold, orders.astype(np.int32), blocks, draws))
            lists = dict(zip(METHODS, orders[:, :96]))
            for method, reference in (
                ("ordinal_ridge", "raw"),
                ("ListNet", "raw"),
                ("ListNet", "ordinal_ridge"),
            ):
                entering = np.setdiff1d(lists[method], lists[reference], assume_unique=True)
                leaving = np.setdiff1d(lists[reference], lists[method], assume_unique=True)
                exchanges.append(
                    (size, method, reference, len(entering), is_hit[entering].sum(), is_hit[leaving].sum())
                )
    return np.stack(results, axis=1), exchanges


# Fixed critical values for the simultaneous 95% comparison families.
CRITICAL = {
    "pair": 2.9250449463580144,
    "all_pairs": 3.6237867773044194,
    "contraction": 2.78101666475183,
    "all_contractions": 3.3947301412463684,
    "encoding": 3.3087777377616026,
    "encoding_change": 2.70604284772683,
}


def bounds(samples, critical):
    width = critical * samples[1:].std(axis=0, ddof=1)
    return samples[0] - width, samples[0] + width


def contraction_bounds(gaps, critical):
    # |a| - |b| = max_s min_t (s*a + t*b), with s and t in {-1, 1}.
    signs = np.array([-1, 1])
    signed = (
        gaps[:, :1, ..., None, None] * signs[:, None]
        + gaps[:, [COMPONENTS.index(64), COMPONENTS.index(96)], ..., None, None] * signs
    )
    lo, hi = bounds(signed, critical)
    return lo.min(axis=-1).max(axis=-1), hi.min(axis=-1).max(axis=-1)


def summarize(fits, out):
    hits = np.mean(fits, axis=0)

    def write(name, rows, columns):
        pd.DataFrame(rows, columns=columns.split()).to_csv(
            out / f"{name}.csv", index=False, float_format="%.8g"
        )

    rows = [
        (1, size, m, hits[0, j, k])
        for j, size in enumerate(COMPONENTS)
        for k, m in enumerate(METHODS[:5])
    ]
    write("yields", rows, "source components method hits")
    upper_tail = hits[0, :, METHODS.index("Z20")]
    write("upper_tail", zip(COMPONENTS, upper_tail), "components hits")
    raw, rank, ordinal = (
        hits[:, :, METHODS.index(m)] for m in ("raw", "ListNet", "ordinal_ridge")
    )
    gap = rank - raw
    pair_bounds = bounds(gap, CRITICAL["pair"])
    all_bounds = bounds(gap, CRITICAL["all_pairs"])
    rows = [
        (
            1,
            size,
            raw[0, j],
            rank[0, j],
            gap[0, j],
            *(v[j] for v in (*pair_bounds, *all_bounds)),
        )
        for j, size in enumerate(COMPONENTS)
    ]
    write(
        "curve",
        rows,
        "source components raw_hits listnet_hits listnet_minus_raw lo hi all_pairs_lo all_pairs_hi",
    )
    pair_bounds = contraction_bounds(gap, CRITICAL["contraction"])
    all_bounds = contraction_bounds(gap, CRITICAL["all_contractions"])
    rows = []
    for j, size in enumerate((64, 96)):
        early, late = gap[0, 0], gap[0, COMPONENTS.index(size)]
        rows.append(
            (
                1,
                size,
                early,
                late,
                abs(early) - abs(late),
                *(v[j] for v in (*pair_bounds, *all_bounds)),
            )
        )
    write(
        "gap_contraction",
        rows,
        "source higher_components gap_at_8 gap_at_higher absolute_gap_reduction lo hi all_pairs_lo all_pairs_hi",
    )
    diffs = np.stack((ordinal - raw, rank - ordinal, gap), axis=-1)
    terms = (
        "ordinal_ridge_minus_raw",
        "ListNet_minus_ordinal_ridge",
        "ListNet_minus_raw",
    )
    lo, hi = bounds(diffs, CRITICAL["encoding"])
    rows = [
        (1, size, name, diffs[0, j, k], lo[j, k], hi[j, k])
        for j, size in enumerate(COMPONENTS)
        for k, name in enumerate(terms)
    ]
    write("encoding_and_loss", rows, "source components contrast hits lo hi")
    change = diffs[:, 0] - diffs[:, -1]
    lo, hi = bounds(change, CRITICAL["encoding_change"])
    rows = [(1, name, change[0, k], lo[k], hi[k]) for k, name in enumerate(terms)]
    write("encoding_and_loss_change", rows, "source contrast eight_minus_128 lo hi")
    np.savez_compressed(
        out / "feature_resamples.npz", hits=hits, components=COMPONENTS, methods=METHODS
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
    summarize([counts for counts, _ in fits], args.out)
    rows = [
        (marker, *exchange)
        for marker, (_, exchanges) in zip(markers, fits, strict=True)
        for exchange in exchanges
    ]
    columns = ["marker", "components", "method", "reference", "cells_exchanged", "hits_entering", "hits_leaving"]
    pd.DataFrame(rows, columns=columns).to_csv(args.out / "shortlist_exchanges.csv", index=False)


if __name__ == "__main__":
    main()
