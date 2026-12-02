"""Refit the five published four-view controls on B and screen the cells of A."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax
from threadpoolctl import threadpool_limits

from checks.capacity import pool_cutoffs, ranked_precision
from checks.listnet import loss as listnet_loss
from checks.listnet import relevance_levels
from checks.objective_families import targets
from checks.orientation.screen import fit as fit_ridge
from checks.orientation.screen import validate, view_bank
from checks.ranknet import PENALTIES as PAIR_PENALTIES
from checks.ranknet import PairLogistic, train_path
from checks.targets import LOGIT_GRID
from reproduce import (
    N_BOOT,
    PENALTIES,
    SEEDS,
    field_draw,
    open_bundle,
    paired_resamples,
)

METHODS = ("raw", "classify10", "ListNet", "RankNet", "Z20")


def binary_loss(theta, x, y, penalty):
    w, bias = theta[:-1], theta[-1]
    score = x @ w + bias
    residual = expit(score) - y
    value = (np.logaddexp(0, score) - y * score).mean() + (penalty * w * w).sum() / 2
    return value, np.r_[x.T @ residual / len(x) + penalty * w, residual.mean()]


def category_path(
    rotated, eigen, basis, outcomes, loss, penalties, indices, prevalence, bias
):
    """Warm-start each successive penalty in the eigenbasis of the four-view design."""
    binary = loss is binary_loss
    factor = prevalence * (1 - prevalence) if binary else 1.0
    w = np.zeros(rotated.shape[1])
    for i in indices:
        if not binary or 0 < prevalence < 1:
            penalty = penalties[i]
            scale = np.sqrt(np.maximum(0, eigen) * factor + penalty)
            design = np.ascontiguousarray(rotated / scale)
            start = np.r_[w * scale, bias] if binary else w * scale
            solution = minimize(
                loss,
                start,
                args=(design, outcomes, penalty / scale**2),
                jac=True,
                method="L-BFGS-B",
                options={
                    "maxiter": 850,
                    "gtol": 1e-7 if binary else 5e-7,
                    "ftol": 1e-13,
                    "maxls": 50,
                },
            )
            if not solution.success or not np.isfinite(solution.fun):
                raise RuntimeError(
                    f"Four-view fit failed at penalty {penalty}: {solution.message}"
                )
            if binary:
                w, bias = solution.x[:-1] / scale, solution.x[-1]
            else:
                w = solution.x / scale
        yield i, basis @ w, bias


def classification_and_ranking(views, mean, y, folds):
    """Fit on the expanded views and validate one mean score per source cell."""
    logit_error = np.zeros(len(LOGIT_GRID))
    list_error = np.zeros(len(PENALTIES))
    pair_error = np.zeros(len(PAIR_PENALTIES))
    for fold in (*np.unique(folds), None):
        final = fold is None
        train = np.ones(len(y), dtype=bool) if final else folds != fold
        design = np.concatenate([v[train] for v in views])
        _, high = targets(y, y[train])
        levels = relevance_levels(y, y[train])
        binary = np.tile(high[train].astype(float), len(views))
        probabilities = softmax(np.tile(levels[train], len(views)))
        mean_x = design.mean(0)
        centered = design - mean_x
        eigen, basis = eigh(centered.T @ centered / len(design), check_finite=False)
        rotated = centered @ basis
        held = mean[~train] - mean_x
        prevalence = binary.mean()
        n_high = high[train].sum()
        bias = (
            np.log(prevalence / (1 - prevalence))
            if 0 < prevalence < 1
            else np.log((n_high + 0.5) / (train.sum() - n_high + 0.5))
        )
        logit_grid = [logit_error.argmin()] if final else range(len(LOGIT_GRID))
        for i, w, b in category_path(
            rotated,
            eigen,
            basis,
            binary,
            binary_loss,
            LOGIT_GRID,
            logit_grid,
            prevalence,
            bias,
        ):
            if final:
                logistic = w
            else:
                score = held @ w + b
                logit_error[i] += (np.logaddexp(0, score) - high[~train] * score).sum()
        list_grid = [list_error.argmin()] if final else np.argsort(-PENALTIES)
        for i, w, _ in category_path(
            rotated,
            eigen,
            basis,
            probabilities,
            listnet_loss,
            PENALTIES,
            list_grid,
            prevalence,
            0.0,
        ):
            if final:
                listnet = w
            else:
                score = held @ w
                list_error[i] += logsumexp(score) - softmax(levels[~train]) @ score
        pairs = PairLogistic(np.tile(y[train], len(views)))
        if final:
            ranknet = train_path(design, pairs, [PAIR_PENALTIES[pair_error.argmin()]])[
                :, 0
            ]
            return logistic, listnet, ranknet
        valid_pairs = PairLogistic(y[~train])
        if valid_pairs.count:
            scores = mean[~train] @ train_path(design, pairs, PAIR_PENALTIES)
            pair_error += len(held) * np.array([valid_pairs(s)[0] for s in scores.T])


def refit_marker(task):
    root, features, marker_index, marker, budget = task
    with threadpool_limits(1):
        views, mean, cells = view_bank(root, features, 1, marker_index)
        held_views, held_mean, held = view_bank(root, features, 0, marker_index)
        del held_views
        gold = np.lexsort((held["ids"], -held["fluorescence"]))
        ranks = np.argsort(gold)
        blocks, copies, weights = paired_resamples(held, 1, marker_index, len(SEEDS))
        _, boundary, remainder = pool_cutoffs(gold, blocks, copies)
        quota = np.full((len(copies), 1), 96, dtype=np.int32)
        full = budget < 0 or budget >= np.unique(cells["field"][cells["fit"]]).size
        rows = []
        panel = np.zeros((N_BOOT + 1, len(METHODS)))
        for i, seed in enumerate([103] if full else SEEDS):
            take, folds = field_draw(
                cells, int(seed), marker_index, None if full else budget
            )
            y = cells["fluorescence"][take]
            _, ridge = fit_ridge(views, mean, np.flatnonzero(take), y, folds)
            logit, listnet, ranknet = classification_and_ranking(
                [v[take] for v in views], mean[take], y, folds
            )
            scores = held_mean @ np.column_stack(
                (ridge[:, 0], logit, listnet, ranknet, ridge[:, 1])
            )
            order = np.stack([np.lexsort((held["ids"], -s)) for s in scores.T])
            precision = ranked_precision(
                blocks[order], ranks[order], copies, quota, boundary, remainder
            )
            hits = np.rint(precision[:, :, 0] * 96 / 100)
            panel += hits if full else weights[:, i, None] * hits
            rows.append((1, marker, budget, int(seed), *hits[0].astype(int)))
    return rows, panel


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument(
        "views", type=Path, help="Directory generated by checks.orientation.encode"
    )
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument(
        "--fields", type=int, nargs="+", choices=(16, 64, -1), default=[16, 64, -1]
    )
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    per_list = []
    panels = []
    with (
        open_bundle(args.inputs) as (root, markers),
        ProcessPoolExecutor(max_workers=args.jobs) as pool,
    ):
        validate(root, args.views)
        for budget in args.fields:
            tasks = [(root, args.views, j, m, budget) for j, m in enumerate(markers)]
            pieces = []
            for rows, panel in pool.map(refit_marker, tasks):
                per_list.extend(rows)
                pieces.append(panel)
            panels.append(np.mean(pieces, axis=0))
    pd.DataFrame(
        per_list, columns=["source", "marker", "fields", "seed", *METHODS]
    ).to_csv(args.out / "lists.csv", index=False)
    np.savez_compressed(
        args.out / "paired_hits.npz",
        hits=np.stack(panels, axis=1),
        methods=METHODS,
        fields=args.fields,
    )


if __name__ == "__main__":
    main()
