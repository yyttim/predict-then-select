"""Compare decision losses and pointwise readouts on matched four-view cell screens."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from reproduce import (
    SEEDS,
    family_bounds,
    field_draw,
    open_bundle,
    paired_resamples,
    shortlist_hits,
)
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

from checks.objective_families import targets
from checks.orientation.refit_controls import binary_loss, category_path
from checks.orientation.screen import fit as fit_ridge
from checks.orientation.screen import validate, view_bank
from checks.targets import LOGIT_GRID

from .four_view_loss import fit_decision_readouts
from .spo_budgets import constant_yield

METHODS = (
    "raw",
    "log_excess20",
    "binary10_ridge",
    "classify10",
    "ramp_topk",
    "spo_uniform",
)
FIELDS = (16, 64, -1)
CONTROLS = METHODS[:4]
DECISIONS = METHODS[4:]
DIAGNOSTICS = (
    "ramp_alpha",
    "spo_alpha",
    "spo_zero",
    "ramp_max_gap",
    "spo_max_gap",
    "ramp_max_iterations",
)


def pointwise_targets(y, reference):
    continuous, high = targets(y, reference)
    return np.column_stack((continuous, high))


def fit_logistic(views, mean, y, folds):
    """Fit the logistic loss on the four views, selecting its penalty on cell-level scores."""
    errors = np.zeros(len(LOGIT_GRID))
    for split in (*np.unique(folds), None):
        train = folds != split if split is not None else np.ones(len(y), dtype=bool)
        _, high = targets(y, y[train])
        labels = np.tile(high[train].astype(float), len(views))
        design = np.concatenate([x[train] for x in views])
        center = design.mean(axis=0)
        centered = design - center
        eig, basis = eigh(centered.T @ centered / len(design), check_finite=False)
        rotated = centered @ basis
        prevalence = labels.mean()
        n_high = high[train].sum()
        if 0 < prevalence < 1:
            bias = np.log(prevalence / (1 - prevalence))
        else:
            bias = np.log((n_high + 0.5) / (train.sum() - n_high + 0.5))
        grid = [errors.argmin()] if split is None else range(len(LOGIT_GRID))
        for i, slope, intercept in category_path(
            rotated, eig, basis, labels, binary_loss, LOGIT_GRID, grid, prevalence, bias
        ):
            if split is None:
                return slope
            score = (mean[~train] - center) @ slope + intercept
            errors[i] += (np.logaddexp(0, score) - high[~train] * score).sum()
    raise ValueError("A source sample with spatial folds is required")


def fit_marker(job):
    root, folder, index, marker, budget = job
    with threadpool_limits(1):
        source_views, source_mean, source = view_bank(root, folder, 1, index)
        held_views, candidates, held = view_bank(root, folder, 0, index)
        del held_views
        gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
        seeds = [103] if budget < 0 else SEEDS
        blocks, copies, weights = paired_resamples(held, 1, index, len(seeds))
        random_hits = constant_yield(copies @ np.bincount(blocks))
        panel = np.zeros((len(copies), len(METHODS)))
        records = []
        for i, seed in enumerate(seeds):
            take, folds = field_draw(
                source, int(seed), index, None if budget < 0 else budget
            )
            y = source["fluorescence"][take]
            views = [v[take] for v in source_views]
            mean = source_mean[take]
            decisions, *diag = fit_decision_readouts(
                views, mean, y, folds, len(candidates)
            )
            _, pointwise = fit_ridge(
                source_views,
                source_mean,
                np.flatnonzero(take),
                y,
                folds,
                pointwise_targets,
            )
            logistic = fit_logistic(views, mean, y, folds)
            scores = candidates @ np.column_stack((pointwise, logistic, decisions))
            order = np.stack(
                [np.lexsort((held["ids"], -column)) for column in scores.T]
            )
            hits = shortlist_hits(gold, order.astype(np.int32), blocks, copies).astype(
                float
            )
            hits[:, np.ptp(scores, axis=0) == 0] = random_hits[:, None]
            panel += weights[:, i, None] * hits
            records.append((marker, budget, int(seed), *hits[0], *diag))
    return budget, marker, panel, records


def budget_changes(contrasts, fields, methods):
    """How much a decision loss gained on its comparator between two field budgets."""
    columns = [
        "earlier_fields",
        "later_fields",
        "decision",
        "control",
        "change_pp",
        "lo_pp",
        "hi_pp",
    ]
    intervals = list(combinations((f for f in FIELDS if f in fields), 2))
    if not intervals:
        return pd.DataFrame(columns=columns)
    changes = np.stack(
        [
            contrasts[:, fields.index(later)] - contrasts[:, fields.index(earlier)]
            for earlier, later in intervals
        ],
        axis=1,
    )
    lower, upper = [
        bound.reshape(changes.shape[1:])
        for bound in family_bounds(changes.reshape(len(changes), -1))
    ]
    rows = [
        (earlier, later, decision, control, changes[0, i, j], lower[i, j], upper[i, j])
        for i, (earlier, later) in enumerate(intervals)
        for j, (decision, control) in enumerate(methods)
    ]
    return pd.DataFrame(rows, columns=columns)


def summarize(fits, fields, out):
    """Use a single simultaneous family for direct-minus-pointwise comparisons at all budgets."""
    panel = np.stack(
        [
            np.mean([p for b, _, p, _ in fits if b == budget], axis=0)
            for budget in fields
        ],
        axis=1,
    )
    lists = pd.DataFrame(
        [row for _, _, _, records in fits for row in records],
        columns=["marker", "fields", "seed", *METHODS, *DIAGNOSTICS],
    )
    pairs = [(decision, baseline) for decision in DECISIONS for baseline in CONTROLS]
    precision = panel * (100 / 96)
    contrast = np.stack(
        [
            precision[:, :, METHODS.index(a)] - precision[:, :, METHODS.index(b)]
            for a, b in pairs
        ],
        axis=-1,
    )
    lower, upper = [
        v.reshape(contrast.shape[1:])
        for v in family_bounds(contrast.reshape(len(panel), -1))
    ]
    records = []
    for i, budget in enumerate(fields):
        fitted = lists[lists.fields == budget]
        for j, (decision, control) in enumerate(pairs):
            records.append(
                (
                    budget,
                    decision,
                    control,
                    precision[0, i, METHODS.index(decision)],
                    precision[0, i, METHODS.index(control)],
                    contrast[0, i, j],
                    lower[i, j],
                    upper[i, j],
                    len(fitted),
                    int(fitted.spo_zero.sum()),
                )
            )
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        records,
        columns=[
            "fields",
            "decision",
            "control",
            "decision_precision_pct",
            "control_precision_pct",
            "decision_minus_control_pp",
            "lo_pp",
            "hi_pp",
            "fits",
            "certified_spo_constant",
        ],
    ).to_csv(out / "decision_controls.csv", index=False, float_format="%.8g")
    budget_changes(contrast, fields, pairs).to_csv(
        out / "decision_budget_changes.csv", index=False, float_format="%.8g"
    )
    lists.to_csv(out / "decision_lists.csv", index=False)
    np.savez_compressed(
        out / "decision_resamples.npz", hits=panel, fields=fields, methods=METHODS
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("--views", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument(
        "--fields", type=int, nargs="+", choices=FIELDS, default=list(FIELDS)
    )
    args = cli.parse_args()
    if len(set(args.fields)) != len(args.fields):
        cli.error("Each field budget should appear once")
    with open_bundle(args.inputs) as (root, markers):
        validate(root, args.views)
        tasks = [
            (root, args.views, j, m, b)
            for b in args.fields
            for j, m in enumerate(markers)
        ]
        with ProcessPoolExecutor(args.jobs) as workers:
            fits = list(workers.map(fit_marker, tasks))
    summarize(fits, args.fields, args.out)


if __name__ == "__main__":
    main()
