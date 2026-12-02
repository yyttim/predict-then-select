"""Compare full and upper-tail ordering on the four-orientation screening features."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from checks.listmle import ListLikelihood, measured_order
from checks.listnet import relevance_levels
from checks.orientation.encodings import TARGETS, encodings
from checks.orientation.screen import fit as ridge_views
from checks.orientation.screen import validate, view_bank
from checks.ranknet import PENALTIES as PAIR_PENALTIES
from checks.ranknet import PairLogistic, gate, train_path, upper_labels
from checks.ranksvm import PairSquaredHinge
from reproduce import (
    PENALTIES,
    SEEDS,
    family_bounds,
    field_draw,
    open_bundle,
    paired_resamples,
    shortlist_hits,
)

RANKERS = (
    "RankNet",
    "RankNet20",
    "RankSVM",
    "RankSVM20",
    "ListMLE",
    "ListMLE20",
    "RankNet_per_view",
    "ListNet_per_view",
)
CONTROLS = ("log_excess20", "raw", "ordinal")
BUDGETS = (16, 64, -1)


class WithinView:
    """Average the loss on four lists, each with one observation per cell."""

    def __init__(self, loss, views):
        self.base = loss
        self.views = views
        self.count = loss.count

    def __call__(self, scores):
        values, gradients = zip(
            *(self.base(row) for row in scores.reshape(self.views, -1)), strict=True
        )
        return np.mean(values), np.concatenate(gradients) / self.views


class OrderedList:
    def __init__(self, y, ids, upper):
        self.order = measured_order(y, ids)
        self.loss = ListLikelihood(y[self.order], upper)
        self.count = self.loss.count

    def __call__(self, scores):
        value, ordered_gradient = self.loss(scores[self.order])
        gradient = np.empty_like(ordered_gradient)
        gradient[self.order] = ordered_gradient
        return value, gradient


class GradeList:
    def __init__(self, grades):
        self.probabilities = softmax(grades)
        self.count = len(grades)

    def __call__(self, scores):
        partition = logsumexp(scores)
        return partition - self.probabilities @ scores, np.exp(
            scores - partition
        ) - self.probabilities


def losses(y, ids, reference, views):
    labels = np.tile(y, views)
    upper = np.tile(upper_labels(y, gate(reference)), views)
    return (
        PairLogistic(labels),
        PairLogistic(upper),
        PairSquaredHinge(labels),
        PairSquaredHinge(upper),
        WithinView(OrderedList(y, ids, False), views),
        WithinView(OrderedList(y, ids, True), views),
        WithinView(PairLogistic(y), views),
        WithinView(GradeList(relevance_levels(y, reference)), views),
    )


def fit_rankers(views, means, y, ids, folds):
    grids = (
        PAIR_PENALTIES,
        PAIR_PENALTIES,
        PAIR_PENALTIES,
        PAIR_PENALTIES,
        PENALTIES,
        PENALTIES,
        PAIR_PENALTIES,
        PENALTIES,
    )
    errors = [np.zeros(len(grid)) for grid in grids]
    for fold in [*np.unique(folds), None]:
        final = fold is None
        train = np.ones(len(y), dtype=bool) if final else folds != fold
        design = np.vstack([v[train] for v in views])
        objectives = losses(y[train], ids[train], y[train], len(views))
        if final:
            return np.column_stack(
                [
                    train_path(design, obj, [grid[err.argmin()]])[:, 0]
                    for obj, grid, err in zip(objectives, grids, errors, strict=True)
                ]
            )
        valid = losses(y[~train], ids[~train], y[train], 1)
        held = means[~train]
        for j, (objective, grid) in enumerate(zip(objectives, grids, strict=True)):
            if not valid[j].count:
                continue
            path = np.argsort(-grid)
            scores = held @ train_path(design, objective, grid[path])
            # ListNet validates each list once; pair losses and ListMLE weight by cell count.
            size = 1 if RANKERS[j] == "ListNet_per_view" else len(held)
            errors[j][path] += size * np.array([valid[j](s)[0] for s in scores.T])


def marker_screen(task):
    root, folder, marker, budget = task
    with threadpool_limits(1):
        views, source_mean, source = view_bank(root, folder, 1, marker)
        held_views, test, held = view_bank(root, folder, 0, marker)
        del held_views
        seeds = [103] if budget < 0 else SEEDS
        gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
        blocks, draws, weights = paired_resamples(held, 1, marker, len(seeds))
        hits = np.zeros((len(draws), len(RANKERS) + len(CONTROLS)))
        cols = [TARGETS.index(target) for target in CONTROLS]
        for i, seed in enumerate(seeds):
            take, folds = field_draw(
                source, int(seed), marker, None if budget < 0 else budget
            )
            y = source["fluorescence"][take]
            rankers = fit_rankers(
                [v[take] for v in views],
                source_mean[take],
                y,
                source["ids"][take],
                folds,
            )
            _, regression = ridge_views(
                views, source_mean, np.flatnonzero(take), y, folds, encodings
            )
            scores = test @ np.column_stack((rankers, regression[:, cols]))
            order = np.stack([np.lexsort((held["ids"], -s)) for s in scores.T]).astype(
                np.int32
            )
            hits += weights[:, i, None] * shortlist_hits(gold, order, blocks, draws)
    return budget, hits


def summarize(fits, out):
    panel = np.stack(
        [np.mean([v for n, v in fits if n == b], axis=0) for b in BUDGETS], axis=1
    )
    precision = 100 * panel / 96
    n = len(RANKERS)
    deltas = precision[:, :, :n, None] - precision[:, :, None, n:]
    lower, upper = [
        a.reshape(deltas.shape[1:])
        for a in family_bounds(deltas.reshape(len(panel), -1))
    ]
    rows = []
    for i, budget in enumerate(BUDGETS):
        for j, method in enumerate(RANKERS):
            row = {
                "fields": budget,
                "method": method,
                "training_lists": "per_orientation" if j >= 4 else "stacked_views",
                "precision_pct": precision[0, i, j],
            }
            for k, control in enumerate(CONTROLS):
                prefix = "minus_" + control
                row.update(
                    {
                        prefix + "_pp": deltas[0, i, j, k],
                        prefix + "_lo_pp": lower[i, j, k],
                        prefix + "_hi_pp": upper[i, j, k],
                    }
                )
            rows.append(row)
    pd.DataFrame(rows).to_csv(
        out / "ranking_controls.csv", index=False, float_format="%.8g"
    )
    np.savez_compressed(
        out / "ranking_resamples.npz",
        hits=panel,
        fields=BUDGETS,
        methods=(*RANKERS, *CONTROLS),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("views", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--jobs", type=int, default=3)
    args = cli.parse_args()
    with (
        open_bundle(args.inputs) as (root, markers),
        ProcessPoolExecutor(args.jobs) as pool,
    ):
        validate(root, args.views)
        tasks = [(root, args.views, j, b) for b in BUDGETS for j in range(len(markers))]
        fits = list(pool.map(marker_screen, tasks))
    args.out.mkdir(parents=True, exist_ok=True)
    summarize(fits, args.out)


if __name__ == "__main__":
    main()
