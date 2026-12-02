"""Estimate how much of the canonical-orientation score to retain from source fields."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, eigh
from threadpoolctl import threadpool_limits

from checks.capacity import pool_cutoffs, ranked_precision
from checks.objective_families import targets
from checks.orientation.screen import FIELDS, validate, view_bank
from reproduce import (
    N_BOOT,
    PENALTIES,
    SEEDS,
    family_bounds,
    field_draw,
    open_bundle,
    paired_resamples,
)

ARMS = ("four_view", "half_weight", "canonical", "reliability")


def ridge_paths(views, mean, ids, response, penalties):
    """Fit the original-orientation and supervised four-view ridge objectives."""
    n = len(ids)
    ymean = response.mean()
    slopes, biases = [], []
    for images, design, penalty in zip(
        ([views[0]], views), (views[0], mean), penalties, strict=True
    ):
        center = design[ids].mean(axis=0)
        gram = np.zeros((len(center), len(center)))
        for image in images:
            x = image[ids] - center
            gram += x.T @ x
        gram /= len(images) * n
        cov = (design[ids] - center).T @ (response - ymean) / n
        choices = np.atleast_1d(penalty)
        if len(choices) == 1:
            gram.flat[:: len(gram) + 1] += choices[0]
            fitted = cho_solve(cho_factor(gram), cov)[:, None]
        else:
            eig, basis = eigh(gram, check_finite=False)
            fitted = basis @ (
                (basis.T @ cov)[:, None] / (np.maximum(0, eig[:, None]) + choices)
            )
        slopes.append(fitted)
        biases.append(ymean - center @ fitted)
    return slopes, biases


def half_blocks(groups, fields, rng):
    """Allocate whole spatial blocks, balancing acquired field counts across halves."""
    _, group = np.unique(groups, return_inverse=True)
    counts = [np.unique(fields[group == i]).size for i in range(group.max() + 1)]
    if len(counts) < 2:
        raise ValueError("Split-half calibration requires at least two spatial blocks")
    loads = [(0, 0), (0, 0)]
    first = np.zeros(len(counts), dtype=bool)
    for i in rng.permutation(len(counts)):
        side = int(loads[1] < loads[0])
        first[i] = side == 0
        loads[side] = (loads[side][0] + counts[i], loads[side][1] + np.sum(group == i))
    return first[group]


def unit_slopes(weights, covariance):
    """Put the two scores on unit-variance scales using unlabelled source features."""
    p = len(weights[0])
    scaled = []
    for w, cov in zip(weights, (covariance[:p, :p], covariance[p:, p:]), strict=True):
        slope = w[:, 0]
        scale = np.sqrt(max(0.0, slope @ cov @ slope))
        scaled.append(slope / scale if scale > 1e-12 else np.zeros_like(slope))
    return scaled


def fit_score(views, mean, ids, y, groups, fields, fold, covariance, seed):
    errors = np.zeros((2, len(PENALTIES)))
    for f in np.unique(fold):
        train = fold != f
        grades = targets(y, y[train])[0][:, 1]
        w, bias = ridge_paths(
            views, mean, ids[train], grades[train], (PENALTIES, PENALTIES)
        )
        for a, x in enumerate((views[0], mean)):
            scores = x[ids[~train]] @ w[a] + bias[a]
            errors[a] += np.square(scores - grades[~train, None]).sum(axis=0)
    penalties = PENALTIES[errors.argmin(axis=1)]

    def fitted(mask):
        grades = targets(y[mask], y[mask])[0][:, 1]
        w, _ = ridge_paths(views, mean, ids[mask], grades, penalties)
        return unit_slopes(w, covariance)

    canonical, four_view = fitted(np.ones(len(y), dtype=bool))
    signal = noise = 0.0
    for k in range(4):
        left = half_blocks(
            groups, fields, np.random.default_rng([514293, int(seed), k])
        )
        c1, v1 = fitted(left)
        c2, v2 = fitted(~left)
        # Inner products of the centered score differences on the reference cells.
        d1, d2 = np.r_[c1, -v1], np.r_[c2, -v2]
        diff = d1 - d2
        signal += d1 @ covariance @ d2 / 4
        noise += max(0.0, diff @ covariance @ diff) / 16
    signal = max(0.0, signal)
    share = signal / (signal + noise) if signal + noise > 1e-14 else 0.0
    return canonical, four_view, share


def run_one(task):
    root, folder, source, j, budgets, seeds = task
    with threadpool_limits(1):
        views, mean, train = view_bank(root, folder, source, source, j)
        held_views, held_mean, held = view_bank(root, folder, source, 1 - source, j)
        original = held_views[0]
        del held_views
        ref = ~train["fit"]
        if (
            not ref.any()
            or np.intersect1d(train["block"][ref], train["block"][~ref]).size
        ):
            raise ValueError("Calibration requires disjoint unlabelled source blocks")
        reference = np.column_stack((views[0][ref], mean[ref]))
        reference -= reference.mean(axis=0)
        covariance = reference.T @ reference / len(reference)
        order = np.lexsort((held["ids"], -held["fluorescence"]))
        ranks = np.argsort(order)
        block, copies, weights = paired_resamples(held, source, j, len(seeds))
        _, edge, remainder = pool_cutoffs(order, block, copies)
        slots = np.full((len(copies), 1), 96, np.int32)
        nfields = np.unique(train["field"][~ref]).size
        totals = np.zeros((len(copies), len(budgets), len(ARMS)))
        shares = np.zeros(len(budgets))
        for k, budget in enumerate(budgets):
            full = budget < 0 or nfields <= budget
            draws = [103] if full else seeds
            for i, seed in enumerate(draws):
                take, fold = field_draw(train, int(seed), j, None if full else budget)
                ids = np.flatnonzero(take)
                wc, wi, alpha = fit_score(
                    views,
                    mean,
                    ids,
                    train["fluorescence"][ids],
                    train["block"][ids],
                    train["field"][ids],
                    fold,
                    covariance,
                    seed,
                )
                # Reference centering changes only the score intercept and leaves nominations intact.
                c, v = original @ wc, held_mean @ wi
                scores = np.column_stack((v, (c + v) / 2, c, v + alpha * (c - v)))
                nom = np.stack([np.lexsort((held["ids"], -s)) for s in scores.T])
                hits = np.rint(
                    ranked_precision(
                        block[nom], ranks[nom], copies, slots, edge, remainder
                    )[:, :, 0]
                    * 0.96
                )
                totals[:, k] += hits if full else hits * weights[:, i, None]
                shares[k] += alpha / len(draws)
    return source, totals, shares


def summarize(draw_set, budgets, scores, shares):
    differences = scores[..., [3]] - scores[..., :3]
    lo, hi = family_bounds(differences.reshape(len(scores), -1))
    names = differences.shape[1:]
    lo, hi = lo.reshape(names), hi.reshape(names)
    by_control = [
        family_bounds(differences[..., a].reshape(len(scores), -1)) for a in range(3)
    ]
    rows, comparisons = [], []
    for s in (0, 1):
        for k, b in enumerate(budgets):
            rows.append((draw_set, s, b, shares[s, k], *scores[0, s, k]))
            for a, arm in enumerate(ARMS[:3]):
                left, right = by_control[a]
                index = s * len(budgets) + k
                comparisons.append(
                    (
                        draw_set,
                        s,
                        b,
                        arm,
                        differences[0, s, k, a],
                        lo[s, k, a],
                        hi[s, k, a],
                        left[index],
                        right[index],
                    )
                )
    return rows, comparisons


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("views", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    later = 50_000_000 + np.random.default_rng(20261201).choice(
        5_000_000, size=40, replace=False
    )
    yields, effects = [], []
    with (
        open_bundle(args.inputs) as (root, markers),
        ProcessPoolExecutor(args.jobs) as pool,
    ):
        validate(root, args.views)
        for label, budgets, seeds in [
            ("original", FIELDS, SEEDS),
            ("additional", (16, 64), later),
        ]:
            counts = np.zeros((2, N_BOOT + 1, len(budgets), len(ARMS)))
            shares = np.zeros((2, len(budgets)))
            tasks = [
                (root, args.views, s, j, budgets, seeds)
                for s in (0, 1)
                for j in range(len(markers))
            ]
            for s, marker_counts, marker_shares in pool.map(run_one, tasks):
                counts[s] += marker_counts / len(markers)
                shares[s] += marker_shares / len(markers)
            rows, contrasts = summarize(
                label, budgets, counts.transpose(1, 0, 2, 3), shares
            )
            yields.extend(rows)
            effects.extend(contrasts)
    pd.DataFrame(
        yields, columns=["draw_set", "source", "fields", "mean_canonical_share", *ARMS]
    ).to_csv(args.out / "reliability_yields.csv", index=False, float_format="%.8g")
    pd.DataFrame(
        effects,
        columns=[
            "draw_set",
            "source",
            "fields",
            "control",
            "gain",
            "lo",
            "hi",
            "by_control_lo",
            "by_control_hi",
        ],
    ).to_csv(args.out / "reliability_contrasts.csv", index=False, float_format="%.8g")


if __name__ == "__main__":
    main()
