"""Refit fully labeled image readouts at six sizes and measure changes in their relative yield."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from checks.listwise_screen import listwise_slopes
from checks.objective_families import pointwise_slopes
from checks.ranknet import fit_ranknet
from checks.ranksvm import fit_ranksvm
from reproduce import (
    family_bounds,
    field_draw,
    open_bundle,
    paired_resamples,
    read_marker,
    shortlist_hits,
)

COMPONENTS = (8, 16, 32, 64, 96, 128)
METHODS = ("raw", "classify10", "RankNet", "RankSVM", "ListNet", "ordinal_ridge")


def screen_marker(task):
    root, source, marker = task
    source_x, source_cells = read_marker(root, source, source, marker)
    held_x, held = read_marker(root, source, 1 - source, marker)
    keep, folds = field_draw(source_cells, 103, marker, fields=None)
    y = source_cells["fluorescence"][keep]
    gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
    blocks, draws, _ = paired_resamples(held, source, marker, 1)
    results = []
    with threadpool_limits(1):
        for size in COMPONENTS:
            x = source_x[keep, :size]
            raw, classifier, _ = pointwise_slopes(x, y, folds)
            ranknet, _ = fit_ranknet(x, y, folds)
            ranksvm, _ = fit_ranksvm(x, y, folds)
            ordinal, listnet = listwise_slopes(x, y, folds).T
            slopes = np.column_stack(
                (raw, classifier, ranknet, ranksvm, listnet, ordinal)
            )
            predictions = held_x[:, :size] @ slopes
            orders = np.stack(
                [np.lexsort((held["ids"], -scores)) for scores in predictions.T]
            )
            results.append(shortlist_hits(gold, orders.astype(np.int32), blocks, draws))
    return np.stack(results, axis=1)


def intervals(samples):
    lower, upper = family_bounds(samples.reshape(len(samples), -1))
    return lower.reshape(samples.shape[1:]), upper.reshape(samples.shape[1:])


def contraction_bounds(gaps):
    # |a| - |b| = max_s min_t (s*a + t*b) for signs s,t in {-1, 1}.
    signs = np.array([1, -1])
    reference = gaps[:, :, :1]
    target = gaps[:, :, [COMPONENTS.index(64), COMPONENTS.index(96)]]
    signed = (
        reference[..., None, None] * signs[:, None] + target[..., None, None] * signs
    )
    lo, hi = intervals(signed)
    return lo.min(axis=-1).max(axis=-1), hi.min(axis=-1).max(axis=-1)


def summarize(panel, out):
    out.mkdir(parents=True, exist_ok=True)
    yields = [
        (source, dimension, method, panel[0, source, d, m])
        for source in range(2)
        for d, dimension in enumerate(COMPONENTS)
        for m, method in enumerate(METHODS[:5])
    ]
    pd.DataFrame(yields, columns=["source", "components", "method", "hits"]).to_csv(
        out / "yields.csv", index=False, float_format="%.8g"
    )
    raw = panel[..., METHODS.index("raw")]
    listnet = panel[..., METHODS.index("ListNet")]
    ordinal = panel[..., METHODS.index("ordinal_ridge")]
    primary = listnet - raw
    # The unselected simultaneous family includes all ten conventional pairs.
    pairs = [(j, i) for i, j in combinations(range(5), 2)]
    gaps = np.stack([panel[..., j] - panel[..., i] for j, i in pairs], axis=-1)
    main_pair = pairs.index((METHODS.index("ListNet"), METHODS.index("raw")))
    all_lo, all_hi = intervals(gaps)
    lo, hi = intervals(primary)
    curve = []
    for s in range(2):
        for j, size in enumerate(COMPONENTS):
            curve.append(
                (
                    s,
                    size,
                    raw[0, s, j],
                    listnet[0, s, j],
                    primary[0, s, j],
                    lo[s, j],
                    hi[s, j],
                    all_lo[s, j, main_pair],
                    all_hi[s, j, main_pair],
                )
            )
    pd.DataFrame(
        curve,
        columns=[
            "source",
            "components",
            "raw_hits",
            "listnet_hits",
            "listnet_minus_raw",
            "lo",
            "hi",
            "all_pairs_lo",
            "all_pairs_hi",
        ],
    ).to_csv(out / "curve.csv", index=False, float_format="%.8g")

    lo, hi = contraction_bounds(primary)
    all_lo, all_hi = contraction_bounds(gaps)
    rows = []
    for s in range(2):
        for j, size in enumerate((64, 96)):
            first = primary[0, s, 0]
            second = primary[0, s, COMPONENTS.index(size)]
            rows.append(
                (
                    s,
                    size,
                    first,
                    second,
                    abs(first) - abs(second),
                    lo[s, j],
                    hi[s, j],
                    all_lo[s, j, main_pair],
                    all_hi[s, j, main_pair],
                )
            )
    pd.DataFrame(
        rows,
        columns=[
            "source",
            "higher_components",
            "gap_at_8",
            "gap_at_higher",
            "absolute_gap_reduction",
            "lo",
            "hi",
            "all_pairs_lo",
            "all_pairs_hi",
        ],
    ).to_csv(out / "gap_contraction.csv", index=False, float_format="%.8g")

    terms = (
        "ordinal_ridge_minus_raw",
        "ListNet_minus_ordinal_ridge",
        "ListNet_minus_raw",
    )
    decomposition = np.stack([ordinal - raw, listnet - ordinal, primary], axis=-1)
    lo, hi = intervals(decomposition)
    rows = [
        (s, size, term, decomposition[0, s, j, k], lo[s, j, k], hi[s, j, k])
        for s in range(2)
        for j, size in enumerate(COMPONENTS)
        for k, term in enumerate(terms)
    ]
    pd.DataFrame(
        rows, columns=["source", "components", "contrast", "hits", "lo", "hi"]
    ).to_csv(out / "encoding_and_loss.csv", index=False, float_format="%.8g")
    reversal = decomposition[:, :, 0] - decomposition[:, :, -1]
    lo, hi = intervals(reversal)
    rows = [
        (s, term, reversal[0, s, k], lo[s, k], hi[s, k])
        for s in range(2)
        for k, term in enumerate(terms)
    ]
    pd.DataFrame(
        rows, columns=["source", "contrast", "eight_minus_128", "lo", "hi"]
    ).to_csv(out / "encoding_and_loss_change.csv", index=False, float_format="%.8g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    with open_bundle(args.inputs) as (root, markers):
        tasks = [(root, source, j) for source in range(2) for j in range(len(markers))]
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = np.stack(list(pool.map(screen_marker, tasks)))
    panel = results.reshape(2, len(markers), *results.shape[1:]).mean(axis=1)
    summarize(panel.transpose(1, 0, 2, 3), args.out)


if __name__ == "__main__":
    main()
