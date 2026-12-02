"""Compare a listwise loss with squared error on the same ordinal fluorescence labels."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh

from checks.listnet import listnet_readout, relevance_levels
from checks.objective_families import (
    DIMENSIONS,
    FIELD_BUDGETS,
    METHODS,
    family_slopes,
    screen,
)
from checks.ranksvm import fit_ranksvm
from reproduce import PENALTIES, open_bundle

LISTWISE_METHODS = ("ordinal_ridge", "ListNet")
ALL_METHODS = (*METHODS, *LISTWISE_METHODS, "RankSVM", "RankSVM20")


def ordinal_slope(x, y, folds, penalties):
    """Select the ridge penalty by squared error on training-defined levels 0 to 3."""
    errors = np.zeros(len(penalties))
    for fold in [*np.unique(folds), None]:
        train = np.ones(len(x), dtype=bool) if fold is None else folds != fold
        levels = relevance_levels(y, y[train])
        center = x[train].mean(axis=0)
        mean = levels[train].mean()
        design = x[train] - center
        eig, vec = eigh(design.T @ design / train.sum(), check_finite=False)
        cov = vec.T @ (design.T @ (levels[train] - mean)) / train.sum()
        if fold is None:
            penalty = penalties[errors.argmin()]
            return vec @ (cov / (eig + penalty))
        val = (x[~train] - center) @ vec
        for j, penalty in enumerate(penalties):
            pred = val @ (cov / (eig + penalty)) + mean
            errors[j] += np.square(pred - levels[~train]).sum()
    raise ValueError("At least one source fold is required")


def listwise_slopes(x, y, folds):
    ordinal = ordinal_slope(x, y, folds, PENALTIES)
    ranker, _ = listnet_readout(x, y, folds, PENALTIES)
    return np.column_stack((ordinal, ranker))


def all_slopes(x, y, folds):
    ranksvm, _ = fit_ranksvm(x, y, folds)
    upper_ranksvm, _ = fit_ranksvm(x, y, folds, upper=True)
    return np.column_stack(
        (
            family_slopes(x, y, folds),
            listwise_slopes(x, y, folds),
            ranksvm,
            upper_ranksvm,
        )
    )


def screen_marker(task):
    return screen(task, methods=ALL_METHODS, fit=all_slopes)


def write_contrasts(panel, out):
    """Apply the simultaneous 95% critical value for each planned comparison family."""
    calibration = json.loads(
        Path(__file__).with_name("listwise_critical_values.json").read_text()
    )
    families = (
        (
            "ListNet",
            ("raw", "classify10", "ordinal_ridge"),
            2,
            "best_raw_or_classifier",
        ),
        (
            "Z20",
            ("raw", "classify10", "RankNet", "RankSVM", "ListNet"),
            5,
            "best_baseline_including_listnet",
        ),
    )
    rows = []
    for i, budget in enumerate(FIELD_BUDGETS):
        for j, width in enumerate(DIMENSIONS):
            scores = panel[:, i, j]
            for target, controls, eligible, best_name in families:
                gaps = (
                    scores[:, [ALL_METHODS.index(target)]]
                    - scores[:, [ALL_METHODS.index(c) for c in controls]]
                )
                point = gaps[0]
                step = calibration[f"{budget}/{width}"][target] * gaps[1:].std(
                    axis=0, ddof=1
                )
                lo, hi = point - step, point + step
                for k, name in enumerate(controls):
                    rows.append(
                        (1, budget, width, target, name, name, point[k], lo[k], hi[k])
                    )
                best = int(point[:eligible].argmin())
                rows.append(
                    (
                        1,
                        budget,
                        width,
                        target,
                        best_name,
                        controls[best],
                        point[best],
                        lo[:eligible].min(),
                        hi[:eligible].min(),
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


def summarize(fits, markers, out):
    rows, correlations = [], []
    for marker, budget, panel, rho in fits:
        correlations.extend(rho)
        for j, width in enumerate(DIMENSIONS):
            for k, method in enumerate(ALL_METHODS):
                rows.append((1, marker, budget, width, method, panel[0, j, k]))
    scores = pd.DataFrame(
        rows, columns=["source", "marker", "fields", "components", "method", "hits"]
    )
    keys = ["source", "fields", "components", "method"]
    means = scores.groupby(keys, sort=False, as_index=False).hits.mean()
    means.to_csv(out / "listwise_yields.csv", index=False, float_format="%.8g")
    rho = pd.DataFrame(
        correlations,
        columns=["source", "marker", "fields", "components", "method", "spearman"],
    )
    rho = (
        rho.groupby([*keys, "marker"], as_index=False)
        .spearman.mean()
        .groupby(keys, as_index=False)
        .spearman.mean()
    )
    rho.merge(means, on=keys, validate="one_to_one").to_csv(
        out / "microscopy_global.csv", index=False, float_format="%.8g"
    )
    panel = np.stack(
        [
            np.mean([values for _, b, values, _ in fits if b == budget], axis=0)
            for budget in FIELD_BUDGETS
        ],
        axis=1,
    )
    write_contrasts(panel, out)
    np.savez_compressed(
        out / "family_resamples.npz",
        hits=panel,
        fields=FIELD_BUDGETS,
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
        tasks = [
            (root, j, budget) for budget in FIELD_BUDGETS for j in range(len(markers))
        ]
        fits = list(pool.map(screen_marker, tasks))
    summarize(fits, markers, args.out)


if __name__ == "__main__":
    main()
