"""Project each 128-feature score onto the first eight components using training cells."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from checks.listwise_screen import listwise_slopes
from reproduce import (
    family_bounds,
    field_draw,
    open_bundle,
    paired_resamples,
    read_marker,
    ridge_readouts,
    shortlist_hits,
)

METHODS = ("raw MSE", "four-grade MSE", "ListNet")


def readouts(x, y, folds):
    raw, _ = ridge_readouts(x, y[:, None], folds)
    return np.column_stack((raw, listwise_slopes(x, y, folds)))


def screen_marker(task):
    root, marker = task
    source_x, source = read_marker(root, 1, marker)
    held_x, held = read_marker(root, 0, marker)
    take, folds = field_draw(source, 103, marker, fields=None)
    x = source_x[take]
    y = source["fluorescence"][take]
    center = x.mean(axis=0)
    x -= center
    held_x -= center
    with threadpool_limits(1):
        eight = readouts(x[:, :8], y, folds)
        full = readouts(x, y, folds)
        projected = np.linalg.lstsq(x[:, :8], x @ full, rcond=None)[0]
        scores = (held_x[:, :8] @ eight, held_x[:, :8] @ projected, held_x @ full)
        orders = np.stack(
            [np.lexsort((held["ids"], -s)) for stage in scores for s in stage.T]
        ).astype(np.int32)
        gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
        blocks, draws, _ = paired_resamples(held, 1, marker, 1)
        return shortlist_hits(gold, orders, blocks, draws).reshape(len(draws), 3, 3)


def summarize(fits, out):
    restricted, projected, full = np.mean(fits, axis=0).transpose(1, 0, 2)
    pd.DataFrame({
        "method": METHODS,
        "fit8_hits": restricted[0],
        "projected8_hits": projected[0],
        "fit128_hits": full[0],
    }).to_csv(out / "feature_projection.csv", index=False)

    residual = full - projected
    refit = projected - restricted
    columns = {}
    for j, method in enumerate(METHODS):
        columns[("residual", method)] = residual[:, j]
        columns[("projected minus fit8", method)] = refit[:, j]
    for j in (1, 2):
        columns[("residual difference", f"{METHODS[0]} minus {METHODS[j]}")] = (
            residual[:, 0] - residual[:, j]
        )
    contrasts = np.column_stack(list(columns.values()))
    lo, hi = family_bounds(contrasts)
    pd.DataFrame([
        (effect, method, contrasts[0, i], lo[i], hi[i])
        for i, (effect, method) in enumerate(columns)
    ], columns=["effect", "method", "hits", "lo", "hi"]).to_csv(
        out / "feature_projection_contrasts.csv", index=False, float_format="%.8g"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    with (
        open_bundle(args.inputs) as (root, markers),
        ProcessPoolExecutor(args.jobs) as pool,
    ):
        fits = list(pool.map(screen_marker, [(root, j) for j in range(len(markers))]))
    args.out.mkdir(exist_ok=True, parents=True)
    summarize(fits, args.out)


if __name__ == "__main__":
    main()
