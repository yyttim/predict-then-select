"""Run the four-target ablation across the full nested image representation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from checks.feature_extension import WIDTHS
from checks.field_upper_tail import ABLATION_METHODS, field_ablation_slopes
from reproduce import family_bounds, field_draw, open_bundle, paired_resamples, read_marker, shortlist_hits


def screen_marker(task):
    root, marker = task
    source_x, source = read_marker(root, 1, marker)
    held_x, held = read_marker(root, 0, marker)
    if min(source_x.shape[1], held_x.shape[1]) < max(WIDTHS):
        raise ValueError("Use the 640-component screening input bundle for this benchmark")
    take, folds = field_draw(source, 103, marker, fields=None)
    fluorescence = source["fluorescence"][take]
    fields = source["field"][take]
    gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
    block, resamples, _ = paired_resamples(held, 1, marker, 1)
    counts = []
    with threadpool_limits(1):
        for width in WIDTHS:
            slopes = field_ablation_slopes(source_x[take, :width], fluorescence, fields, folds)
            scores = held_x[:, :width] @ slopes
            orders = np.stack([np.lexsort((held["ids"], -score)) for score in scores.T])
            counts.append(shortlist_hits(gold, orders.astype(np.int32), block, resamples))
    return np.stack(counts, axis=1)


def summarize(counts, out):
    panel = np.mean(counts, axis=0)
    table = pd.DataFrame(panel[0], columns=ABLATION_METHODS)
    table.insert(0, "components", WIDTHS)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "field_ablation_curve.csv", index=False)
    # Joint intervals for changing a single component at a time across all widths.
    contrasts = [("upper_tail", "raw"), ("adjusted", "raw_adjusted"),
                 ("raw_adjusted", "raw"), ("adjusted", "upper_tail")]
    rows, differences = [], []
    for i, width in enumerate(WIDTHS):
        for method, reference in contrasts:
            gap = panel[:, i, ABLATION_METHODS.index(method)] - panel[:, i, ABLATION_METHODS.index(reference)]
            differences.append(gap)
            rows.append((width, method, reference))
    values = np.column_stack(differences)
    low, high = family_bounds(values)
    effects = pd.DataFrame(rows, columns=["components", "method", "reference"])
    effects["gain"], effects["lo"], effects["hi"] = values[0], low, high
    effects.to_csv(out / "field_ablation_contrasts.csv", index=False, float_format="%.9g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="640-component input bundle or extracted directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    with open_bundle(args.inputs) as (root, markers), ProcessPoolExecutor(args.jobs) as pool:
        counts = list(pool.map(screen_marker, [(root, j) for j in range(len(markers))]))
    summarize(counts, args.out)


if __name__ == "__main__":
    main()
