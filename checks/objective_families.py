"""Fit regression, classification and pairwise ranking on matched cell screens."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from checks.capacity import pool_cutoffs, ranked_precision
from checks.ranknet import fit_ranknet
from checks.targets import LOGIT_GRID, logistic_path
from reproduce import (
    N_BOOT,
    PENALTIES,
    SEEDS,
    family_bounds,
    field_draw,
    open_bundle,
    paired_resamples,
    read_marker,
)

DIMENSIONS = (8, 128)
FIELD_BUDGETS = (16, 64, 256, 1024, -1)
METHODS = ("raw", "classify10", "RankNet", "RankNet20", "Z20")
CONVENTIONAL = ("raw", "classify10", "RankNet")


def targets(y, reference):
    """Apply gates determined from training-side fluorescence to any sample."""
    ordered = np.sort(reference)
    cut10, cut20 = (
        ordered[-min(len(ordered), max(2, (q * len(ordered) + 99) // 100))]
        for q in (10, 20)
    )
    excess = np.maximum(0, np.log(np.maximum(y, 0.001)) - np.log(max(cut20, 0.001)))
    return np.column_stack([y, excess]), y >= cut10


def pointwise_slopes(x, y, folds):
    """Tune two squared losses and Bernoulli log loss on spatial source folds."""
    ridge_error = np.zeros((len(PENALTIES), 2))
    logistic_error = np.zeros(len(LOGIT_GRID))
    for fold in (*np.unique(folds), None):
        train = np.ones(len(x), dtype=bool) if fold is None else folds != fold
        response, binary = targets(y, y[train])
        center = x[train].mean(axis=0)
        mean = response[train].mean(axis=0)
        centered = x[train] - center
        eig, vec = eigh(centered.T @ centered / train.sum(), check_finite=False)
        covariance = vec.T @ (centered.T @ (response[train] - mean)) / train.sum()
        if fold is None:
            ridge_penalties = PENALTIES[ridge_error.argmin(axis=0)]
            ridge = vec @ (covariance / (eig[:, None] + ridge_penalties))
            logistic_penalty = LOGIT_GRID[logistic_error.argmin()]
            logistic = logistic_path(
                x, binary, [logistic_penalty], max_iterations=3000
            )[0][0]
            return ridge[:, 0], logistic, ridge[:, 1]
        validation = (x[~train] - center) @ vec
        for i, penalty in enumerate(PENALTIES):
            prediction = validation @ (covariance / (eig[:, None] + penalty)) + mean
            ridge_error[i] += np.square(prediction - response[~train]).sum(axis=0)
        fits = logistic_path(x[train], binary[train], LOGIT_GRID, max_iterations=3000)
        for i, (slope, bias) in enumerate(fits):
            score = x[~train] @ slope + bias
            logistic_error[i] += np.sum(np.logaddexp(0, score) - binary[~train] * score)


def family_slopes(x, y, folds):
    raw, logistic, graded = pointwise_slopes(x, y, folds)
    all_pairs, _ = fit_ranknet(x, y, folds)
    upper_pairs, _ = fit_ranknet(x, y, folds, upper=True)
    return np.column_stack([raw, logistic, all_pairs, upper_pairs, graded])


def screen(task, methods=METHODS, fit=family_slopes):
    root, source, marker, budget = task
    x, train = read_marker(root, source, source, marker)
    test, held = read_marker(root, source, 1 - source, marker)
    gold = np.lexsort((held["ids"], -held["fluorescence"]))
    rank = np.argsort(gold)
    block, draws, weights = paired_resamples(held, source, marker, len(SEEDS))
    _, boundary, remainder = pool_cutoffs(gold, block, draws)
    quota = np.full((N_BOOT + 1, 1), 96, dtype=np.int32)
    n_fields = len(np.unique(train["field"][train["fit"]]))
    full = budget < 0 or budget >= n_fields
    panel = np.zeros((N_BOOT + 1, len(DIMENSIONS), len(methods)))
    correlations = []
    truth_ranks = rankdata(held["fluorescence"])
    seeds = [103] if full else SEEDS
    with threadpool_limits(1):
        for i, seed in enumerate(seeds):
            sample, folds = field_draw(train, seed, marker, None if full else budget)
            y = train["fluorescence"][sample]
            for size_index, size in enumerate(DIMENSIONS):
                xx = x[sample, :size]
                slopes = fit(xx, y, folds)
                scores = test[:, :size] @ slopes
                if (budget, size) in ((16, 8), (-1, 128)):
                    for method in ("raw", "Z20"):
                        if method not in methods:
                            continue
                        prediction = scores[:, methods.index(method)]
                        rho = np.corrcoef(truth_ranks, rankdata(prediction))[0, 1]
                        correlations.append((source, marker, budget, size, method, rho))
                orders = np.stack([np.lexsort((held["ids"], -s)) for s in scores.T])
                precision = ranked_precision(
                    block[orders], rank[orders], draws, quota, boundary, remainder
                )
                hits = np.rint(precision[:, :, 0] * 96 / 100)
                panel[:, size_index] += hits if full else hits * weights[:, i, None]
    return source, marker, budget, panel, correlations


def write_resource_comparison(panel, dest):
    """Compare two readout dimensions and three source label budgets on matched panels."""
    budgets = (16, 64, -1)
    indices = [FIELD_BUDGETS.index(b) for b in budgets]
    low, high = [DIMENSIONS.index(d) for d in (8, 128)]
    raw = panel[..., METHODS.index("raw")]
    graded = panel[..., METHODS.index("Z20")]
    standard = [METHODS.index(m) for m in CONVENTIONAL]
    canonical = [*standard, METHODS.index("Z20")]
    rows = []

    def record(name, contrast, fields, values):
        lo, hi = family_bounds(values.reshape(len(values), -1))
        lo, hi = lo.reshape(2, -1), hi.reshape(2, -1)
        for s in (0, 1):
            for b, field in enumerate(fields):
                rows.append(
                    (name, contrast, s, field, values[0, s, b], lo[s, b], hi[s, b])
                )

    for name, values in (
        ("raw", raw),
        ("standard_mean", panel[..., standard].mean(axis=-1)),
        ("four_target_mean", panel[..., canonical].mean(axis=-1)),
    ):
        gain = (values[..., high] - values[..., low])[:, :, indices]
        record(name, "128_minus_8", budgets, gain)
        record(
            name,
            "dimension_gain_all_minus_limited",
            budgets[:2],
            gain[:, :, -1, None] - gain[:, :, :2],
        )
    advantage = (graded[..., high] - raw[..., high])[:, :, indices]
    record(
        "Z20_minus_raw",
        "advantage_all_minus_limited",
        budgets[:2],
        advantage[:, :, -1, None] - advantage[:, :, :2],
    )
    pd.DataFrame(
        rows,
        columns=["objective", "contrast", "source", "fields", "change", "lo", "hi"],
    ).to_csv(dest / "microscopy_resources.csv", index=False, float_format="%.8g")

    graded_minus_classification = graded - panel[..., METHODS.index("classify10")]
    limited = graded_minus_classification[:, :, indices[:2]]
    full = graded_minus_classification[:, :, indices[-1]]
    attenuation = limited - full[:, :, None, :]
    shape = attenuation.shape[1:]
    joint_lo, joint_hi = (
        v.reshape(shape) for v in family_bounds(attenuation.reshape(len(panel), -1))
    )
    rows = []
    for d, width in enumerate(DIMENSIONS):
        values = attenuation[..., d]
        lo, hi = (
            v.reshape(2, 2) for v in family_bounds(values.reshape(len(panel), -1))
        )
        for s in (0, 1):
            for b, fields in enumerate(budgets[:2]):
                rows.append(
                    (
                        s,
                        width,
                        fields,
                        limited[0, s, b, d],
                        full[0, s, d],
                        values[0, s, b],
                        lo[s, b],
                        hi[s, b],
                        joint_lo[s, b, d],
                        joint_hi[s, b, d],
                    )
                )
    pd.DataFrame(
        rows,
        columns=[
            "source",
            "components",
            "limited_fields",
            "graded_minus_classifier_limited",
            "graded_minus_classifier_all",
            "limited_minus_all",
            "lo",
            "hi",
            "joint_lo",
            "joint_hi",
        ],
    ).to_csv(
        dest / "microscopy_classifier_crossover.csv", index=False, float_format="%.8g"
    )


def summarize(panel, correlations, dest):
    """All sampling units and methods remain paired through the final contrasts."""
    dest.mkdir(parents=True, exist_ok=True)
    write_resource_comparison(panel, dest)
    graded = METHODS.index("Z20")
    others = [METHODS.index(method) for method in CONVENTIONAL]
    yields, contrasts, best = [], [], []
    for b, budget in enumerate(FIELD_BUDGETS):
        for d, size in enumerate(DIMENSIONS):
            values = panel[:, :, b, d, :]
            for s in (0, 1):
                for t, method in enumerate(METHODS):
                    yields.append((s, budget, size, method, values[0, s, t]))
            gains = values[:, :, graded, None] - values[:, :, others]
            lower, upper = family_bounds(gains.reshape(len(gains), -1))
            lower, upper = lower.reshape(2, -1), upper.reshape(2, -1)
            extended_controls = (*CONVENTIONAL, "RankNet20")
            extended = (
                values[:, :, graded, None] - values[:, :, : len(extended_controls)]
            )
            ext_lo, ext_hi = family_bounds(extended.reshape(len(extended), -1))
            ext_lo = ext_lo.reshape(2, -1)
            ext_hi = ext_hi.reshape(2, -1)
            for s in (0, 1):
                for j, control in enumerate(CONVENTIONAL):
                    contrasts.append(
                        (
                            s,
                            budget,
                            size,
                            control,
                            gains[0, s, j],
                            lower[s, j],
                            upper[s, j],
                        )
                    )
                j = int(gains[0, s].argmin())
                best.append(
                    (
                        s,
                        budget,
                        size,
                        CONVENTIONAL[j],
                        gains[0, s, j],
                        lower[s].min(),
                        upper[s].min(),
                        extended_controls[extended[0, s].argmin()],
                        extended[0, s].min(),
                        ext_lo[s].min(),
                        ext_hi[s].min(),
                    )
                )
    raw_minus_classifier = (
        panel[..., METHODS.index("raw")] - panel[..., METHODS.index("classify10")]
    )
    change = raw_minus_classifier[..., 1] - raw_minus_classifier[..., 0]
    lower, upper = family_bounds(change.reshape(len(panel), -1))
    lower, upper = lower.reshape(2, -1), upper.reshape(2, -1)
    dimension_effect = [
        (
            s,
            budget,
            *raw_minus_classifier[0, s, b],
            change[0, s, b],
            lower[s, b],
            upper[s, b],
        )
        for s in (0, 1)
        for b, budget in enumerate(FIELD_BUDGETS)
    ]
    keys = ["source", "fields", "components"]
    outputs = (
        (
            "microscopy_components",
            dimension_effect,
            [
                "source",
                "fields",
                "raw_minus_classifier_8",
                "raw_minus_classifier_128",
                "change",
                "lo",
                "hi",
            ],
        ),
        ("microscopy_yields", yields, [*keys, "method", "hits"]),
        (
            "microscopy_contrasts",
            contrasts,
            [*keys, "control", "graded_minus_control", "lo", "hi"],
        ),
        (
            "microscopy_best",
            best,
            [
                *keys,
                "best_control",
                "graded_minus_best",
                "lo",
                "hi",
                "best_with_upper_ranknet",
                "graded_minus_best_with_upper_ranknet",
                "expanded_lo",
                "expanded_hi",
            ],
        ),
    )
    global_scores = pd.DataFrame(
        correlations,
        columns=["source", "marker", "fields", "components", "method", "spearman"],
    )
    global_scores = (
        global_scores.groupby([*keys, "method", "marker"])
        .spearman.mean()
        .groupby([*keys, "method"])
        .mean()
        .reset_index()
    )
    global_scores.merge(
        pd.DataFrame(yields, columns=[*keys, "method", "hits"]),
        on=[*keys, "method"],
        validate="one_to_one",
    ).to_csv(dest / "microscopy_global.csv", index=False, float_format="%.8g")
    for name, rows, columns in outputs:
        pd.DataFrame(rows, columns=columns).to_csv(
            dest / f"{name}.csv", index=False, float_format="%.8g"
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("--out", type=Path, default=Path("objective-families"))
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    with (
        open_bundle(args.inputs) as (root, markers),
        ProcessPoolExecutor(args.jobs) as pool,
    ):
        panel = np.zeros(
            (N_BOOT + 1, 2, len(FIELD_BUDGETS), len(DIMENSIONS), len(METHODS))
        )
        tasks = [
            (root, s, j, budget)
            for budget in (-1, 16, 64, 256, 1024)
            for s in (0, 1)
            for j in range(len(markers))
        ]
        correlations = []
        for s, _, budget, counts, rho in pool.map(screen, tasks):
            correlations.extend(rho)
            panel[:, s, FIELD_BUDGETS.index(budget)] += counts / len(markers)
    summarize(panel, correlations, args.out)


if __name__ == "__main__":
    main()
