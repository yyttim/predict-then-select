"""Compare training targets on matched leave-donor-out RNA-to-protein screens."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

# The RNA pipeline is also runnable directly from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from study import MARKERS, METHODS, SEEDS, gate, high_group, hits, ridge

from checks.ranknet import fit_ranknet
from checks.targets import LOGIT_GRID, logistic_path
from reproduce import family_bounds

BUDGETS = ("100", "400", "1600", "6400", "all")
PREDICTION = ("raw", "classify10", "Z20", "binary_ridge")
RANKING = ("RankNet", "RankNet20")


def sample(donors, donor_index, draw, budget):
    """Nested source samples with the original seven-donor fold assignment."""
    seed = 0 if budget == "all" else int(SEEDS[draw])
    rng = np.random.default_rng([seed, 9341, donor_index])
    ids = (
        np.arange(len(donors))
        if budget == "all"
        else rng.choice(len(donors), 400, replace=False)
    )
    order = rng.permutation(np.unique(donors[ids]))
    if budget != "all":
        size = int(budget)
        if size <= 400:
            ids = ids[:size]
        else:
            extra_rng = np.random.default_rng([seed, 276543, donor_index])
            pool = np.setdiff1d(np.arange(len(donors)), ids)
            extra = extra_rng.choice(pool, 6000, replace=False)
            ids = np.r_[ids, extra[: size - 400]]
    folds = np.empty(len(ids), dtype=int)
    for k, group in enumerate(np.array_split(order, 3)):
        folds[np.isin(donors[ids], group)] = k
    if len(np.unique(donors[ids])) != 7:
        raise ValueError("Source sample must cover all seven donors.")
    return ids, folds


def hit_classifier(x, y, folds):
    """Tune binary cross-entropy with top-decile labels reformed in each training fold."""
    errors = np.zeros(len(LOGIT_GRID))
    for fold in np.unique(folds):
        train = folds != fold
        target = gate(y[:, None], y[train, None], 10)[0][:, 0]
        for i, (w, bias) in enumerate(
            logistic_path(x[train], target[train], LOGIT_GRID)
        ):
            score = x[~train] @ w + bias
            errors[i] += (np.logaddexp(0, score) - target[~train] * score).sum()
    alpha = LOGIT_GRID[errors.argmin()]
    b = gate(y[:, None], y[:, None], 10)[0][:, 0]
    return logistic_path(x, b, [alpha])[0][0], alpha


def fit_chunk(task):
    prepared, family, index, budget, draws = task
    donor = f"P{index + 1}"
    with np.load(prepared / "cells.npz") as obj:
        donors, protein = obj["donors"], obj["proteins"]
    held = donors == donor
    features = np.load(prepared / f"{donor}_features.npy", mmap_mode="r")
    x = features[~held].astype(float)
    test_x = features[held].astype(float)
    y = protein[~held].astype(float)
    high = [high_group(v)[0] for v in protein[held].T]
    rows = []
    with threadpool_limits(1):
        for draw in draws:
            ids, folds = sample(donors[~held], index, draw, budget)
            acquired = y[ids]
            for dim in (8, 128) if family == "prediction" else (128,):
                # The prepared arrays store the leading components last.
                train = np.ascontiguousarray(x[ids, -dim:])
                if family == "prediction":
                    weights, alphas, _ = ridge(train, acquired, folds)
                    weights = weights.reshape(dim, len(MARKERS), len(METHODS))
                for j, marker in enumerate(MARKERS):
                    if family == "prediction":
                        logistic, penalty = hit_classifier(train, acquired[:, j], folds)
                        coefs = np.column_stack(
                            [
                                weights[:, j, METHODS.index("raw")],
                                logistic,
                                weights[:, j, METHODS.index("Z20")],
                                weights[:, j, METHODS.index("B10")],
                            ]
                        )
                        penalties = [
                            alphas[j, METHODS.index("raw")],
                            penalty,
                            alphas[j, METHODS.index("Z20")],
                            alphas[j, METHODS.index("B10")],
                        ]
                        names = PREDICTION
                    else:
                        fits = [
                            fit_ranknet(train, acquired[:, j], folds, upper=upper)
                            for upper in (False, True)
                        ]
                        coefs = np.column_stack([f[0] for f in fits])
                        penalties = [f[1] for f in fits]
                        names = RANKING
                    counts = hits(test_x[:, -dim:] @ coefs, high[j])
                    for method, alpha, count in zip(
                        names, penalties, counts, strict=True
                    ):
                        rows.append(
                            (
                                donor,
                                draw,
                                budget,
                                len(ids),
                                dim,
                                marker,
                                method,
                                alpha,
                                count,
                            )
                        )
    columns = (
        "donor",
        "draw",
        "labels",
        "cells",
        "components",
        "marker",
        "method",
        "penalty",
        "hits",
    )
    return pd.DataFrame(rows, columns=columns)


def summarize(cases, out):
    curves = []
    contrasts = []
    best = []
    if cases.duplicated(
        ["donor", "draw", "labels", "components", "marker", "method"]
    ).any():
        raise ValueError(
            "Duplicate donor, draw, antigen, budget and method combination."
        )
    keys = ["components", "labels", "donor", "draw", "method"]
    groups = cases.groupby(keys).hits
    if not (groups.count() == len(MARKERS)).all():
        raise ValueError("Every donor, draw and target requires all eight antigens.")
    # Compare the two donor-averaged endpoints after each marker omission.
    endpoints = cases[
        (cases.components == 128)
        & cases.labels.isin(["400", "all"])
        & cases.method.isin(["classify10", "Z20"])
    ]
    marker_means = (
        endpoints.groupby(["labels", "donor", "marker", "method"]).hits.mean().unstack()
    )
    grade_gain = (marker_means.Z20 - marker_means.classify10).unstack("marker")
    omissions = []
    for marker in MARKERS:
        gains = grade_gain.drop(columns=marker).mean(axis=1).unstack("labels")
        starts, ends = gains["400"], gains["all"]
        omissions.append(
            (marker, starts.mean(), ends.mean(), int(((starts > 0) & (ends < 0)).sum()))
        )
    pd.DataFrame(
        omissions,
        columns=[
            "omitted_marker",
            "Z20_minus_classify10_400",
            "Z20_minus_classify10_all",
            "donors_switching_to_classification",
        ],
    ).to_csv(out / "crossover_marker_omissions.csv", index=False)
    means = groups.mean()
    donors = means.groupby(["components", "labels", "donor", "method"]).mean()
    donors.rename("hits").to_csv(out / "donors.csv")
    donor_cases = means.unstack()
    endpoint_gains = {}
    binary_reference = {}
    for dim in (8, 128):
        names = list(PREDICTION) + (list(RANKING) if dim == 128 else [])
        for budget in BUDGETS:
            table = donor_cases.loc[(dim, budget), names].sort_index()
            draws = 1 if budget == "all" else len(SEEDS)
            expected = pd.MultiIndex.from_product(
                [
                    [f"P{i}" for i in range(1, 9)],
                    [len(SEEDS)] if draws == 1 else range(draws),
                ],
                names=["donor", "draw"],
            )
            table = table.reindex(expected)
            values = table.to_numpy().reshape(8, draws, len(names))
            if not np.isfinite(values).all():
                raise ValueError("Missing or invalid screen outcomes")
            avg = values.mean(axis=(0, 1))
            rng = np.random.default_rng(19211)
            count = 4999
            donor_weights = rng.multinomial(8, np.full(8, 1 / 8), count) / 8
            bs = np.zeros((count, len(names)))
            for k in range(8):
                weights = (
                    rng.multinomial(draws, np.full(draws, 1 / draws), count) / draws
                )
                bs += donor_weights[:, k, None] * (weights @ values[k])
            for name, val in zip(names, avg, strict=True):
                curves.append((dim, budget, name, val))
            pairs = list(combinations(range(len(names)), 2))
            diff = np.array([avg[i] - avg[j] for i, j in pairs])
            reps = np.column_stack([bs[:, i] - bs[:, j] for i, j in pairs])
            low, high = family_bounds(np.vstack((diff, reps)))
            for i, (a, b) in enumerate(pairs):
                contrasts.append(
                    (dim, budget, names[a], names[b], diff[i], low[i], high[i])
                )
            if dim == 128:
                focal = [
                    (names.index("Z20"), names.index("classify10")),
                    (names.index("raw"), names.index("classify10")),
                    (names.index("Z20"), names.index("raw")),
                ]
                point = np.array([avg[i] - avg[j] for i, j in focal])
                sampled = np.column_stack([bs[:, i] - bs[:, j] for i, j in focal])
                endpoint_gains[budget] = (point, sampled)
                if budget in ("400", "all"):
                    scores = np.vstack((avg, bs))
                    q, b, c = [
                        names.index(key)
                        for key in ("Z20", "binary_ridge", "classify10")
                    ]
                    parts = np.column_stack(
                        (scores[:, q] - scores[:, b], scores[:, b] - scores[:, c])
                    )
                    np.testing.assert_allclose(
                        parts.sum(1), scores[:, q] - scores[:, c], atol=1e-12
                    )
                    binary_reference[budget] = parts
                a = names.index("Z20")
                # Whole-order RankNet is the standard ranking baseline.
                standard = ["raw", "classify10", "RankNet"]
                row = [dim, budget]
                for baseline in (standard, standard + ["binary_ridge", "RankNet20"]):
                    indices = [names.index(key) for key in baseline]
                    margin = avg[a] - avg[indices]
                    intervals = family_bounds(
                        np.vstack((margin, bs[:, a, None] - bs[:, indices]))
                    )
                    row.extend(
                        [
                            baseline[margin.argmin()],
                            margin.min(),
                            *(bound.min() for bound in intervals),
                        ]
                    )
                best.append(row)
    change_parts = binary_reference["400"] - binary_reference["all"]
    total_change = endpoint_gains["400"][1][:, 0] - endpoint_gains["all"][1][:, 0]
    np.testing.assert_allclose(change_parts[1:].sum(1), total_change, atol=1e-12)
    lo, hi = family_bounds(change_parts)
    pd.DataFrame(
        {
            "first": ["Z20", "binary_ridge"],
            "second": ["binary_ridge", "classify10"],
            "gain_400": binary_reference["400"][0],
            "gain_all": binary_reference["all"][0],
            "difference_400_minus_all": change_parts[0],
            "lo": lo,
            "hi": hi,
        }
    ).to_csv(out / "budget_decomposition.csv", index=False)
    # Each budget shares the donor weights and the full-data fit per donor.
    small_budgets = ("100", "400")
    point = np.concatenate(
        [endpoint_gains[n][0] - endpoint_gains["all"][0] for n in small_budgets]
    )
    samples = np.column_stack(
        [endpoint_gains[n][1] - endpoint_gains["all"][1] for n in small_budgets]
    )
    lo, hi = family_bounds(np.vstack((point, samples)))
    change = [
        (n, first, second)
        for n in small_budgets
        for first, second in [
            ("Z20", "classify10"),
            ("raw", "classify10"),
            ("Z20", "raw"),
        ]
    ]
    pd.DataFrame(
        [
            (*key, obs, l, h)
            for key, obs, l, h in zip(change, point, lo, hi, strict=True)
        ],
        columns=[
            "small_budget",
            "first",
            "second",
            "small_minus_full_gain",
            "lo",
            "hi",
        ],
    ).to_csv(out / "budget_change.csv", index=False)
    pd.DataFrame(curves, columns=["components", "labels", "method", "hits"]).to_csv(
        out / "curves.csv", index=False
    )
    pd.DataFrame(
        contrasts,
        columns=[
            "components",
            "labels",
            "first",
            "second",
            "first_minus_second",
            "lo",
            "hi",
        ],
    ).to_csv(out / "contrasts.csv", index=False)
    pd.DataFrame(
        best,
        columns=[
            "components",
            "labels",
            "best_standard",
            "Z20_minus_best",
            "lo",
            "hi",
            "best_with_controls",
            "Z20_minus_best_with_controls",
            "lo_with_controls",
            "hi_with_controls",
        ],
    ).to_csv(out / "best_standard.csv", index=False)


def execute(prepared, out, jobs):
    out.mkdir(parents=True, exist_ok=True)
    tasks = []
    for budget in BUDGETS:
        chunks = (
            [[len(SEEDS)]]
            if budget == "all"
            else [list(range(i, i + 5)) for i in range(0, len(SEEDS), 5)]
        )
        for index in range(8):
            for chunk in chunks:
                for family in ("prediction", "ranking"):
                    tasks.append((prepared, family, index, budget, chunk))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        cases = pd.concat(pool.map(fit_chunk, tasks), ignore_index=True)
    cases.to_csv(out / "cases.csv.gz", index=False)
    summarize(cases, out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prepared", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--jobs", default=4, type=int)
    args = cli.parse_args()
    execute(args.prepared, args.out, args.jobs)
