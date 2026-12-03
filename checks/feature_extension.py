"""Screen the full nested feature map on the same fields and held cells at each width."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from checks.feature_crossover import COMPONENTS
from checks.field_upper_tail import field_adjusted_slope
from checks.listmle import listmle_readout
from checks.listwise_screen import ALL_METHODS, all_slopes
from reproduce import family_bounds, field_draw, open_bundle, paired_resamples, read_marker, shortlist_hits


WIDTHS = (*COMPONENTS, 192, 256, 384, 512, 640)
METHODS = (*ALL_METHODS, "ListMLE", "field_upper_tail")
CONTRASTS = (("Z20", "raw"), ("ordinal_ridge", "raw"),
             ("ListNet", "raw"), ("ListNet", "ordinal_ridge"))


def screen_marker(task):
    root, marker = task
    source_x, source = read_marker(root, 1, marker)
    held_x, held = read_marker(root, 0, marker)
    if min(source_x.shape[1], held_x.shape[1]) < WIDTHS[-1]:
        raise ValueError("Use the 640-component screening input bundle for this benchmark")
    take, folds = field_draw(source, 103, marker, fields=None)
    labels, ids = source["fluorescence"][take], source["ids"][take]
    gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
    blocks, draws, _ = paired_resamples(held, 1, marker, 1)
    counts = []
    with threadpool_limits(1):
        for size in WIDTHS:
            x = np.ascontiguousarray(source_x[take, :size])
            slopes = all_slopes(x, labels, folds)
            mle, _ = listmle_readout(x, labels, ids, folds, upper=False)
            adjusted, _, _ = field_adjusted_slope(x, labels, source["field"][take], folds)
            scores = held_x[:, :size] @ np.column_stack((slopes, mle, adjusted))
            orders = np.stack([np.lexsort((held["ids"], -s)) for s in scores.T])
            counts.append(shortlist_hits(gold, orders.astype(np.int32), blocks, draws))
    return np.stack(counts, axis=1)


def summarize(fits, out):
    hits = np.mean(fits, axis=0)
    pd.DataFrame(
        [(size, method, hits[0, wi, mi]) for wi, size in enumerate(WIDTHS)
         for mi, method in enumerate(METHODS)],
        columns=["components", "method", "hits"],
    ).to_csv(out / "extended_yields.csv", index=False)
    field_gaps = hits[:, :, [-1]] - hits[:, :, :-1]
    flat = field_gaps.reshape(len(hits), -1)
    lower, upper = family_bounds(flat)
    field_table = pd.DataFrame(
        [(size, control) for size in WIDTHS for control in METHODS[:-1]],
        columns=["components", "baseline"],
    )
    field_table["gain"], field_table["lo"], field_table["hi"] = flat[0], lower, upper
    field_table.to_csv(out / "field_contrasts.csv", index=False, float_format="%.9g")
    # Each contrast compares a method gap at a wider setting to the same gap at eight.
    rows, differences = [], []
    for wi, size in enumerate(WIDTHS):
        if size <= 128:
            continue
        for method, other in CONTRASTS:
            gap = hits[:, :, METHODS.index(method)] - hits[:, :, METHODS.index(other)]
            rows.append((size, f"{method}_minus_{other}"))
            differences.append(gap[:, wi] - gap[:, 0])
    difference = np.column_stack(differences)
    lo, hi = family_bounds(difference)
    table = pd.DataFrame(rows, columns=["components", "contrast"])
    table["change_hits"], table["lo"], table["hi"] = difference[0], lo, hi
    table.to_csv(out / "extended_contrasts.csv", index=False, float_format="%.9g")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path, help="640-component input bundle or extracted directory")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    with open_bundle(args.inputs) as (root, markers), ProcessPoolExecutor(args.jobs) as pool:
        fits = list(pool.map(screen_marker, [(root, j) for j in range(len(markers))]))
    args.out.mkdir(parents=True, exist_ok=True)
    summarize(fits, args.out)


if __name__ == "__main__":
    main()
