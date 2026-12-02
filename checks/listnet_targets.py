"""Compare top-one ListNet and MSE on source-fitted fluorescence relevance labels.

The mass-matched variants give the upper fifth the same softmax probability as
the four-grade target. The bounded excess uses the 0-to-3 grade range.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from checks.feature_crossover import COMPONENTS
from checks.listnet import loss as top_one_loss
from checks.listnet import relevance_levels
from checks.orientation.refit_controls import category_path
from checks.orientation.screen import validate, view_bank
from checks.ranknet import gate
from reproduce import (
    PENALTIES,
    SEEDS,
    family_bounds,
    field_draw,
    open_bundle,
    paired_resamples,
    read_marker,
    shortlist_hits,
)

TEACHERS = (
    "grade",
    "percentile",
    "standard_log",
    "percentile_mass",
    "standard_log_mass",
    "bounded_excess",
)
MSE_TARGETS = (*TEACHERS, "raw", "excess")
METHODS = tuple("mse_" + t for t in MSE_TARGETS) + tuple(
    "listnet_" + t for t in TEACHERS
)


def inverse_temperature(labels, upper, grade_log_odds):
    """Match the upper group's total softmax mass to the grade-based teacher."""
    if upper.all():
        return 1.0
    labels = labels - labels.max()
    if np.ptp(labels) == 0:
        raise ValueError(
            "A constant teacher cannot match a nonuniform grade distribution"
        )

    def difference(beta):
        return (
            logsumexp(beta * labels[upper])
            - logsumexp(beta * labels[~upper])
            - grade_log_odds
        )

    maximum = 1.0
    for _ in range(60):
        if difference(maximum) >= 0:
            return brentq(difference, 0.0, maximum, xtol=1e-12)
        maximum *= 2
    raise ValueError(
        "The continuous labels do not separate the upper fifth enough to match its mass"
    )


def bounded_excess(y, reference):
    """Calibrate log excess by its mean above the training cutoff."""
    cutoff = gate(reference)
    log_cut = np.log(max(cutoff, 0.001))
    positive = np.log(np.maximum(reference[reference > cutoff], 0.001)) - log_cut
    positive = positive[positive > 0]
    if not len(positive):
        return np.zeros(len(y))
    magnitude = np.maximum(0, np.log(np.maximum(y, 0.001)) - log_cut)
    return -np.expm1(-magnitude / positive.mean())


def targets(y, train):
    """Use fitting-fold measurements for all thresholds, scales and teacher temperatures."""
    reference = np.sort(y[train])
    grade = relevance_levels(y, reference)
    left = np.searchsorted(reference, y, side="left")
    right = np.searchsorted(reference, y, side="right")
    percentile = 3 * (left + right) / (2 * len(reference))
    log_y = np.log(np.maximum(y, 0.001))
    log_std = log_y[train].std()
    standardized = (
        np.zeros_like(log_y)
        if log_std == 0
        else (log_y - log_y[train].mean()) / log_std
    )
    cutoff = gate(reference)
    upper = y[train] >= cutoff
    grades = grade[train]
    odds = 0.0 if upper.all() else logsumexp(grades[upper]) - logsumexp(grades[~upper])
    beta_percentile = inverse_temperature(percentile[train], upper, odds)
    beta_log = inverse_temperature(standardized[train], upper, odds)
    scaled_percentile = percentile * beta_percentile
    scaled_log = standardized * beta_log
    excess = np.maximum(0, log_y - np.log(max(cutoff, 0.001)))
    bounded = 3 * bounded_excess(y, reference)
    values = np.column_stack(
        (
            grade,
            percentile,
            standardized,
            scaled_percentile,
            scaled_log,
            bounded,
            y,
            excess,
        )
    )
    temperatures = np.array([1, 1, 1, beta_percentile, beta_log, 1])
    return values, temperatures, upper


def fit_readouts(views, mean_features, y, folds, grade_penalties):
    """Tune on source lists; each validation cell contributes a single mean score."""
    ridge_error = np.zeros((len(PENALTIES), len(MSE_TARGETS)))
    grids = [
        grade_penalties if teacher == "grade" else PENALTIES for teacher in TEACHERS
    ]
    list_error = [np.zeros(len(grid)) for grid in grids]
    for fold in [*np.unique(folds), None]:
        final = fold is None
        train = np.ones(len(y), dtype=bool) if final else folds != fold
        labels, temperatures, upper = targets(y, train)
        design = np.vstack([view[train] for view in views])
        x_mean = design.mean(axis=0)
        x = np.ascontiguousarray(design - x_mean)
        eigen, basis = eigh(x.T @ x / len(x), check_finite=False)
        rotated = x @ basis
        response = np.tile(labels[train], (len(views), 1))
        y_mean = response.mean(axis=0)
        cross = basis.T @ (x.T @ (response - y_mean)) / len(x)
        if final:
            slopes = basis @ (
                cross
                / (
                    np.maximum(eigen[:, None], 0)
                    + PENALTIES[ridge_error.argmin(axis=0)]
                )
            )
        else:
            held = mean_features[~train] - x_mean
            held_eigen = held @ basis
            for j, alpha in enumerate(PENALTIES):
                pred = (
                    held_eigen @ (cross / (np.maximum(eigen[:, None], 0) + alpha))
                    + y_mean
                )
                ridge_error[j] += np.square(pred - labels[~train]).sum(axis=0)
        listnet = []
        for k, grid in enumerate(grids):
            teacher = softmax(response[:, k])
            indices = [list_error[k].argmin()] if final else np.argsort(-grid)
            validation = None if final else softmax(labels[~train, k])
            for j, w, _ in category_path(
                rotated,
                eigen,
                basis,
                teacher,
                top_one_loss,
                grid,
                indices,
                1.0,
                0.0,
            ):
                if final:
                    listnet.append(w)
                else:
                    score = held @ w
                    list_error[k][j] += logsumexp(score) - validation @ score
        if final:
            source_mass = softmax(labels[:, : len(TEACHERS)], axis=0)[upper].sum(axis=0)
            return np.column_stack((slopes, *listnet)), temperatures, source_mass


def fit_marker(task):
    root, view_folder, marker, budget, grade_penalties = task
    with threadpool_limits(1):
        if view_folder is None:
            mean, source = read_marker(root, 1, marker)
            test, held = read_marker(root, 0, marker)
            views = [mean]
            widths = COMPONENTS
        else:
            views, mean, source = view_bank(root, view_folder, 1, marker)
            held_views, test, held = view_bank(root, view_folder, 0, marker)
            del held_views
            widths = (128,)
        seeds = [103] if budget < 0 else SEEDS
        gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
        blocks, draws, weights = paired_resamples(held, 1, marker, len(seeds))
        hits = np.zeros((len(draws), len(widths), len(METHODS)))
        source_settings = []
        for d, seed in enumerate(seeds):
            take, folds = field_draw(
                source, int(seed), marker, None if budget < 0 else budget
            )
            fit_views = [view[take] for view in views]
            fit_mean = mean[take]
            y = source["fluorescence"][take]
            for i, width in enumerate(widths):
                slopes, temperatures, mass = fit_readouts(
                    [view[:, :width] for view in fit_views],
                    fit_mean[:, :width],
                    y,
                    folds,
                    grade_penalties,
                )
                if i == 0:
                    source_settings.append(np.stack((temperatures, mass)))
                scores = test[:, :width] @ slopes
                orders = np.stack(
                    [np.lexsort((held["ids"], -column)) for column in scores.T]
                ).astype(np.int32)
                hits[:, i] += weights[:, d, None] * shortlist_hits(
                    gold, orders, blocks, draws
                )
    return budget, hits, np.mean(source_settings, axis=0)


def summarize(fits, budgets, widths, mode, out, suffix):
    groups = [
        np.mean([values for fields, values, _ in fits if fields == budget], axis=0)
        for budget in budgets
    ]
    samples = np.concatenate(groups, axis=1)
    settings = [(fields, width) for fields in budgets for width in widths]
    source = {
        budget: np.mean([v for b, _, v in fits if b == budget], axis=0)
        for budget in budgets
    }
    # One simultaneous family for differences from the four-grade ListNet and log-excess MSE.
    rankings = samples[:, :, [METHODS.index("listnet_" + t) for t in TEACHERS]]
    controls = samples[
        :, :, [METHODS.index(k) for k in ("listnet_grade", "mse_excess")]
    ]
    gaps = (rankings[:, :, :, None] - controls[:, :, None, :]) * 100 / 96
    lower, upper = [
        bound.reshape(gaps.shape[1:])
        for bound in family_bounds(gaps.reshape(len(gaps), -1))
    ]
    rows = []
    for i, (fields, width) in enumerate(settings):
        for j, teacher in enumerate(TEACHERS):
            ms, ln = [
                samples[0, i, METHODS.index(loss + "_" + teacher)]
                for loss in ("mse", "listnet")
            ]
            row = {
                "protocol": mode,
                "fields": fields,
                "components": width,
                "teacher": teacher,
                "inverse_temperature": source[fields][0, j],
                "upper_fifth_mass_pct": 100 * source[fields][1, j],
                "mse_precision_pct": 100 * ms / 96,
                "listnet_precision_pct": 100 * ln / 96,
            }
            for k, name in enumerate(("minus_grade", "minus_excess")):
                row[name + "_pp"] = gaps[0, i, j, k]
                row[name + "_lo_pp"] = lower[i, j, k]
                row[name + "_hi_pp"] = upper[i, j, k]
            rows.append(row)
    np.savez_compressed(
        out / f"{mode}_resamples{suffix}.npz",
        hits=samples,
        methods=METHODS,
        settings=settings,
    )
    return pd.DataFrame(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument(
        "--views",
        type=Path,
        required=True,
        help="Directory of released four-orientation features.",
    )
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--jobs", type=int, default=3)
    cli.add_argument(
        "--wide-grade-grid",
        action="store_true",
        help="Recheck the four-view four-grade ListNet with two extra penalties, 0.00005 and 5.",
    )
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tables = []
    protocols = [
        ("original", None, (-1,), COMPONENTS),
        ("four_view", args.views, (16, 64, -1), (128,)),
    ]
    suffix = "_wide_grade" if args.wide_grade_grid else ""
    grade_penalties = (
        np.r_[0.00005, PENALTIES, 5.0] if args.wide_grade_grid else PENALTIES
    )
    if args.wide_grade_grid:
        protocols = [item for item in protocols if item[0] == "four_view"]
    with (
        open_bundle(args.inputs) as (root, markers),
        ProcessPoolExecutor(args.jobs) as pool,
    ):
        validate(root, args.views)
        for mode, views, budgets, widths in protocols:
            tasks = [
                (root, views, j, budget, grade_penalties)
                for budget in budgets
                for j in range(len(markers))
            ]
            fits = list(pool.map(fit_marker, tasks))
            tables.append(summarize(fits, budgets, widths, mode, args.out, suffix))
    pd.concat(tables, ignore_index=True).to_csv(
        args.out / f"listnet_targets{suffix}.csv", index=False, float_format="%.8g"
    )


if __name__ == "__main__":
    main()
