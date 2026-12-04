"""Compare a listwise loss with squared error on the same ordinal fluorescence labels."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

from checks.listnet import listnet_readout, relevance_levels
from checks.objective_families import pointwise_slopes
from checks.ranknet import fit_ranknet
from reproduce import (
    N_BOOT,
    PENALTIES,
    SEEDS,
    field_draw,
    open_bundle,
    paired_resamples,
    read_marker,
    shortlist_hits,
)

DIMENSIONS = (8, 128)
TRAINING_FIELDS = 64
ALL_METHODS = ("raw", "classify10", "RankNet", "Z20", "ordinal_ridge", "ListNet")


def graded_ridge_readout(x, y, folds, penalties, encode):
    """Tune a ridge fit, recomputing grades from the training side of each fold."""
    errors = np.zeros(len(penalties))
    for fold in [*np.unique(folds), None]:
        train = np.ones(len(x), dtype=bool) if fold is None else folds != fold
        levels = encode(y, y[train])
        center = x[train].mean(axis=0)
        mean = levels[train].mean()
        design = x[train] - center
        eig, vec = eigh(design.T @ design / train.sum(), check_finite=False)
        cov = vec.T @ (design.T @ (levels[train] - mean)) / train.sum()
        if fold is None:
            penalty = penalties[errors.argmin()]
            return vec @ (cov / (eig + penalty)), penalty
        val = (x[~train] - center) @ vec
        for j, penalty in enumerate(penalties):
            pred = val @ (cov / (eig + penalty)) + mean
            errors[j] += np.square(pred - levels[~train]).sum()
    raise ValueError("At least one source fold is required")


def ordinal_slope(x, y, folds, penalties):
    return graded_ridge_readout(x, y, folds, penalties, relevance_levels)[0]


def listwise_slopes(x, y, folds):
    ordinal = ordinal_slope(x, y, folds, PENALTIES)
    ranker, _ = listnet_readout(x, y, folds, PENALTIES)
    return np.column_stack((ordinal, ranker))


def all_slopes(x, y, folds):
    raw, classifier, excess = pointwise_slopes(x, y, folds)
    ranknet, _ = fit_ranknet(x, y, folds)
    ordinal, listnet = listwise_slopes(x, y, folds).T
    return np.column_stack((raw, classifier, ranknet, excess, ordinal, listnet))


def screen_marker(task):
    root, marker = task
    x, train = read_marker(root, 1, marker)
    test, held = read_marker(root, 0, marker)
    gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
    full = np.unique(train["field"][train["fit"]]).size <= TRAINING_FIELDS
    seeds = [103] if full else SEEDS
    blocks, draws, weights = paired_resamples(held, 1, marker, len(seeds))
    panel = np.zeros((N_BOOT + 1, len(DIMENSIONS), len(ALL_METHODS)))
    with threadpool_limits(1):
        for i, seed in enumerate(seeds):
            sample, folds = field_draw(train, seed, marker, TRAINING_FIELDS)
            fluorescence = train["fluorescence"][sample]
            for j, width in enumerate(DIMENSIONS):
                slopes = all_slopes(x[sample, :width], fluorescence, folds)
                scores = test[:, :width] @ slopes
                orders = np.stack([np.lexsort((held["ids"], -s)) for s in scores.T])
                hits = shortlist_hits(gold, orders.astype(np.int32), blocks, draws)
                panel[:, j] += hits * weights[:, i, None]
    return marker, panel


def write_contrasts(panel, out):
    """Apply the simultaneous 95% critical value for each planned comparison family."""
    calibration = json.loads(
        Path(__file__).with_name("listwise_critical_values.json").read_text()
    )
    families = {
        "ListNet": ("raw", "classify10", "ordinal_ridge"),
        "Z20": ("raw", "classify10", "RankNet", "ListNet"),
    }
    rows = []
    for j, width in enumerate(DIMENSIONS):
        scores = panel[:, j]
        for target, controls in families.items():
            indexes = [ALL_METHODS.index(control) for control in controls]
            gaps = scores[:, [ALL_METHODS.index(target)]] - scores[:, indexes]
            point = gaps[0]
            step = calibration[str(width)][target] * gaps[1:].std(axis=0, ddof=1)
            for k, control in enumerate(controls):
                rows.append(
                    (
                        1,
                        TRAINING_FIELDS,
                        width,
                        target,
                        control,
                        control,
                        point[k],
                        point[k] - step[k],
                        point[k] + step[k],
                    )
                )
    columns = [
        "source",
        "fields",
        "components",
        "method",
        "comparison",
        "control",
        "gain",
        "lo",
        "hi",
    ]
    pd.DataFrame(rows, columns=columns).to_csv(
        out / "listwise_contrasts.csv", index=False, float_format="%.8g"
    )


def summarize(fits, out):
    rows = []
    for marker, panel in fits:
        for j, width in enumerate(DIMENSIONS):
            for k, method in enumerate(ALL_METHODS):
                rows.append((1, marker, TRAINING_FIELDS, width, method, panel[0, j, k]))
    scores = pd.DataFrame(
        rows, columns=["source", "marker", "fields", "components", "method", "hits"]
    )
    keys = ["source", "fields", "components", "method"]
    means = scores.groupby(keys, sort=False, as_index=False).hits.mean()
    means.to_csv(out / "listwise_yields.csv", index=False, float_format="%.8g")
    panel = np.mean([values for _, values in fits], axis=0)
    write_contrasts(panel, out)
    np.savez_compressed(
        out / "family_resamples.npz",
        hits=panel,
        fields=TRAINING_FIELDS,
        components=DIMENSIONS,
        methods=ALL_METHODS,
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
