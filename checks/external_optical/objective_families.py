"""Fit conventional and upper-tail objectives on held brightfield sorting acquisitions."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from choose_target import folds, load_acquisition
from sklearn.linear_model import Ridge
from study import MARKERS, PENALTIES, SEEDS, TEST, TRAIN, hits_curve, temporal_blocks
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from checks.listnet import listnet_readout, relevance_levels
from checks.objective_families import CONVENTIONAL, pointwise_slopes
from checks.objective_families import METHODS as ORIGINAL_METHODS
from checks.ranknet import fit_ranknet
from checks.ranksvm import fit_ranksvm
from reproduce import N_BOOT, family_bounds

BUDGETS = (100, 400, 1600, -1)
METHODS = (*ORIGINAL_METHODS, "RankSVM", "ListNet", "ordinal_ridge")


def ordinal_ridge(x, y, folds):
    """Fit squared error on the training-side 0/1/2/3 levels used by ListNet."""
    errors = np.zeros(len(PENALTIES))
    for fold in np.unique(folds):
        train = folds != fold
        grades = relevance_levels(y, y[train])
        for i, alpha in enumerate(PENALTIES):
            model = Ridge(alpha=train.sum() * alpha, solver="cholesky").fit(
                x[train], grades[train]
            )
            errors[i] += np.square(model.predict(x[~train]) - grades[~train]).sum()
    penalty = PENALTIES[errors.argmin()]
    return (
        Ridge(alpha=len(x) * penalty, solver="cholesky")
        .fit(x, relevance_levels(y, y))
        .coef_
    )


def fit_chunk(task):
    raw, prepared, budget, marker, draws = task
    source = [load_acquisition(raw, prepared, name) for name in TRAIN]
    x = np.concatenate([features for features, _ in source])
    y = np.concatenate([response[:, marker] for _, response in source])
    run_indices = [
        np.arange(len(source[0][0])),
        np.arange(len(source[1][0])) + len(source[0][0]),
    ]
    blocks = np.concatenate(
        [
            i * 32 + temporal_blocks(len(response))
            for i, (_, response) in enumerate(source)
        ]
    )
    heads = []
    with threadpool_limits(1):
        for draw in draws:
            rng = np.random.default_rng(SEEDS[draw])
            sample = np.concatenate(
                [
                    rng.permutation(ids)[: budget // 2 if budget > 0 else None]
                    for ids in run_indices
                ]
            )
            cv = folds(blocks[sample], rng)
            xx, yy = x[sample], y[sample]
            ordinary, classifier, graded = pointwise_slopes(xx, yy, cv)
            all_pairs, _ = fit_ranknet(xx, yy, cv)
            upper_pairs, _ = fit_ranknet(xx, yy, cv, upper=True)
            svm, _ = fit_ranksvm(xx, yy, cv)
            listed, _ = listnet_readout(xx, yy, cv, PENALTIES)
            ordinal = ordinal_ridge(xx, yy, cv)
            heads.append(
                np.column_stack(
                    (
                        ordinary,
                        classifier,
                        all_pairs,
                        upper_pairs,
                        graded,
                        svm,
                        listed,
                        ordinal,
                    )
                )
            )
    return budget, marker, draws, heads


def screen(raw, prepared, out, fitted):
    scores = np.zeros((len(BUDGETS), N_BOOT + 1, len(TEST), len(METHODS)))
    weights = np.random.default_rng(8129).multinomial(
        len(SEEDS), np.full(len(SEEDS), 1 / len(SEEDS)), N_BOOT
    )
    weights = np.vstack((np.ones(len(SEEDS)), weights)) / len(SEEDS)
    rows = []
    for r, name in enumerate(TEST):
        x, y = load_acquisition(raw, prepared, name)
        ids = np.arange(len(x))
        blocks = temporal_blocks(len(x)).astype(np.int32)
        freq = np.random.default_rng(68191 + r).multinomial(
            32, np.full(32, 1 / 32), N_BOOT
        )
        freq = np.vstack((np.ones(32), freq)).astype(np.int32)
        for j, marker in enumerate(MARKERS):
            truth = np.lexsort((ids, -y[:, j])).astype(np.int32)
            truth_hits = np.zeros(len(x), bool)
            truth_hits[truth[: (len(x) + 9) // 10]] = True
            for ib, budget in enumerate(BUDGETS):
                reps = len(SEEDS) if budget > 0 else 1
                for draw in range(reps):
                    predictions = x @ fitted[budget, j, draw]
                    orders = np.stack(
                        [np.lexsort((ids, -v)) for v in predictions.T]
                    ).astype(np.int32)
                    counts = hits_curve(truth, orders, blocks, freq)
                    np.testing.assert_array_equal(
                        counts[0], truth_hits[orders[:, :96]].sum(1)
                    )
                    w = weights[:, draw, None] if reps > 1 else 1
                    scores[ib, :, r] += counts * w / len(MARKERS)
                    rows.extend(
                        (name, marker, budget, draw, m, int(counts[0, i]))
                        for i, m in enumerate(METHODS)
                    )
    cases = pd.DataFrame(
        rows, columns=["acquisition", "marker", "labels", "draw", "method", "hits"]
    )
    cases.to_csv(out / "cases.csv.gz", index=False)
    cases.groupby(["acquisition", "marker", "labels", "method"]).hits.mean().rename(
        "hits"
    ).to_csv(out / "markers.csv")
    return scores


def ranking_comparisons(scores, out):
    pairs = list(combinations(range(len(METHODS)), 2))
    rankers = [METHODS.index(k) for k in ("RankNet", "RankSVM", "ListNet")]
    pointwise = [
        METHODS.index(k) for k in ("raw", "classify10", "Z20", "ordinal_ridge")
    ]
    comparisons, best = [], []
    for b, panel in zip(BUDGETS, scores, strict=True):
        differences = np.stack(
            [panel[:, :, a] - panel[:, :, j] for a, j in pairs], axis=-1
        )
        lo, hi = family_bounds(differences.reshape(len(panel), -1))
        lo, hi = lo.reshape(differences.shape[1:]), hi.reshape(differences.shape[1:])
        grid = panel[:, :, rankers, None] - panel[:, :, None, pointwise]
        lower, upper = family_bounds(grid.reshape(len(panel), -1))
        lower, upper = lower.reshape(grid.shape[1:]), upper.reshape(grid.shape[1:])
        for r, name in enumerate(TEST):
            for i, (a, j) in enumerate(pairs):
                comparisons.append(
                    (
                        name,
                        b,
                        METHODS[a],
                        METHODS[j],
                        differences[0, r, i],
                        lo[r, i],
                        hi[r, i],
                    )
                )
            scores_here = panel[0, r]
            a = rankers[scores_here[rankers].argmax()]
            j = pointwise[scores_here[pointwise].argmax()]
            best.append(
                (
                    name,
                    b,
                    METHODS[a],
                    METHODS[j],
                    scores_here[a] - scores_here[j],
                    lower[r].min(axis=1).max(),
                    upper[r].min(axis=1).max(),
                )
            )
    change = scores[BUDGETS.index(-1)] - scores[BUDGETS.index(400)]
    rank_change = change[:, :, rankers] - change[:, :, [METHODS.index("raw")]]
    lo, hi = family_bounds(rank_change.reshape(len(change), -1))
    lo, hi = lo.reshape(rank_change.shape[1:]), hi.reshape(rank_change.shape[1:])
    rows = [
        (name, METHODS[m], rank_change[0, r, j], lo[r, j], hi[r, j])
        for r, name in enumerate(TEST)
        for j, m in enumerate(rankers)
    ]
    pd.DataFrame(
        rows,
        columns=[
            "acquisition",
            "ranker",
            "change_in_gain_vs_raw_400_to_all",
            "lo",
            "hi",
        ],
    ).to_csv(out / "ranking_budget_change.csv", index=False)
    pd.DataFrame(
        comparisons,
        columns=[
            "acquisition",
            "labels",
            "first",
            "second",
            "first_minus_second",
            "lo",
            "hi",
        ],
    ).to_csv(out / "ranking_contrasts.csv", index=False)
    pd.DataFrame(
        best,
        columns=[
            "acquisition",
            "labels",
            "best_ranker",
            "best_pointwise",
            "ranker_minus_pointwise",
            "lo",
            "hi",
        ],
    ).to_csv(out / "best_ranker.csv", index=False)


def summarize(scores, out):
    ranking_comparisons(scores, out)
    means, contrasts, best = [], [], []
    menu = [METHODS.index(m) for m in CONVENTIONAL]
    pairs = list(combinations(range(len(ORIGINAL_METHODS)), 2))
    for ib, budget in enumerate(BUDGETS):
        panel = scores[ib]
        diff = np.stack([panel[:, :, i] - panel[:, :, j] for i, j in pairs], axis=-1)
        lo, hi = family_bounds(diff.reshape(len(panel), -1))
        lo, hi = lo.reshape(diff.shape[1:]), hi.reshape(diff.shape[1:])
        dz = panel[:, :, [METHODS.index("Z20")]] - panel[:, :, menu]
        zl, zh = family_bounds(dz.reshape(len(panel), -1))
        zl, zh = zl.reshape(dz.shape[1:]), zh.reshape(dz.shape[1:])
        for r, name in enumerate(TEST):
            means.extend(
                (name, budget, m, panel[0, r, j]) for j, m in enumerate(METHODS)
            )
            for i, (a, b) in enumerate(pairs):
                contrasts.append(
                    (
                        name,
                        budget,
                        METHODS[a],
                        METHODS[b],
                        diff[0, r, i],
                        lo[r, i],
                        hi[r, i],
                    )
                )
            g = dz[0, r]
            best.append(
                (
                    name,
                    budget,
                    CONVENTIONAL[g.argmin()],
                    g.min(),
                    zl[r].min(),
                    zh[r].min(),
                )
            )
    # The same block resamples evaluate the paired change from 400 to all labels.
    change = scores[BUDGETS.index(-1)] - scores[BUDGETS.index(400)]
    alternatives = [method for method in ORIGINAL_METHODS if method != "raw"]
    compared = (
        change[:, :, [METHODS.index(key) for key in alternatives]]
        - change[:, :, [METHODS.index("raw")]]
    )
    lo, hi = family_bounds(compared.reshape(len(compared), -1))
    lo, hi = lo.reshape(compared.shape[1:]), hi.reshape(compared.shape[1:])
    changes = [
        (name, method, compared[0, r, j], lo[r, j], hi[r, j])
        for r, name in enumerate(TEST)
        for j, method in enumerate(alternatives)
    ]
    pd.DataFrame(
        changes,
        columns=[
            "acquisition",
            "method",
            "change_in_gain_vs_raw_400_to_all",
            "lo",
            "hi",
        ],
    ).to_csv(out / "budget_change.csv", index=False)
    pd.DataFrame(means, columns=["acquisition", "labels", "method", "hits"]).to_csv(
        out / "curves.csv", index=False
    )
    pd.DataFrame(
        contrasts,
        columns=[
            "acquisition",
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
            "acquisition",
            "labels",
            "best_standard",
            "Z20_minus_best",
            "lo",
            "hi",
        ],
    ).to_csv(out / "best_standard.csv", index=False)


def main(raw, prepared, out, jobs):
    out.mkdir(parents=True, exist_ok=True)
    tasks = []
    for n in BUDGETS:
        reps = len(SEEDS) if n > 0 else 1
        for j in range(len(MARKERS)):
            for start in range(0, reps, 5):
                tasks.append((raw, prepared, n, j, range(start, min(start + 5, reps))))
    fitted = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for n, j, draws, heads in pool.map(fit_chunk, tasks):
            for d, w in zip(draws, heads, strict=True):
                fitted[n, j, d] = w
    with threadpool_limits(1):
        scores = screen(raw, prepared, out, fitted)
    summarize(scores, out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("prepared", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    main(args.raw, args.prepared, args.out, args.jobs)
