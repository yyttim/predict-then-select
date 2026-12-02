"""Separate coarse gates, the number of fine grades, and their expression range."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from reproduce import (
    N_BOOT,
    SEEDS,
    field_draw,
    open_bundle,
    read_marker,
    ridge_readouts,
)
from verify_network import count_lists

N_THIN = 64
BANDS = [
    "binary20",
    "two_gate",
    "full20",
    "coarse_means",
    "shoulder_only",
    "top_only",
    "fixed_full20",
    "fixed_binary1",
    "fixed_full1",
]
THIN = ["mean_impute", "unbiased"]
REGIONS = ["coarse", "shoulder4", "extreme4", "shoulder16", "extreme16"]
CALIB = "Full source fitting fluorescence calibrates the enriched control gates; external labels never enter fitting."


def groups(y, source=None):
    ref = np.sort(y if source is None else source)
    cut = [ref[-max(2, (q * len(ref) + 99) // 100)] for q in (20, 10, 1)]
    return (
        np.searchsorted(cut, y, side="right"),
        np.maximum(np.log(y) - np.log(cut[0]), 0.0),
        cut,
    )


def fixed_solver(x, penalty):
    xc = x - x.mean(0)
    chol = cho_factor(
        xc.T @ xc + len(x) * penalty * np.eye(x.shape[1]), check_finite=False
    )
    return cho_solve(chol, xc.T, check_finite=False)


def ordinary(x, y, fold, rg):
    group, z, cut = groups(y)
    b = (group > 0).astype(float)
    ten = group >= 2
    rare = (group == 3).astype(float)
    upper = b > 0
    shoulder = group == 1
    norm = z / z[upper].mean()
    z1 = np.maximum(np.log(y) - np.log(cut[2]), 0.0)
    z1 /= z1[rare > 0].mean()
    coarse = np.where(
        ten, norm[ten].mean(), np.where(shoulder, norm[shoulder].mean(), 0.0)
    )
    top = np.where(ten, norm, coarse)
    band = np.where(shoulder, norm, coarse)
    opt, penalty = ridge_readouts(x, np.column_stack([b, b + ten, norm, rare]), fold)
    solve20 = fixed_solver(x, penalty[0])
    solve1 = fixed_solver(x, penalty[3])
    heads = np.column_stack(
        [
            opt[:, :3],
            solve20 @ np.column_stack([coarse, band, top, norm]),
            opt[:, 3],
            solve1 @ z1,
        ]
    )
    assert np.allclose(solve20 @ b, heads[:, 0])
    assert np.allclose(top + band - coarse, norm)
    assert np.isclose(norm[upper].mean(), 1.0)
    h = int(b.sum())
    m = int(rare.sum())
    # Query m random numerical readings within the wide gate. All other positives
    # remain at the binary score of one. Each perturbed target retains group sum h.
    candidates = np.flatnonzero(upper)
    slices = rg.random((N_THIN, h)).argsort(axis=1)[:, :m]
    picks = candidates[slices]
    vals = z[picks]
    means = vals.mean(1, keepdims=True)
    residuals = vals - means
    deltas = (residuals / means, residuals / z[upper].mean() * ((h - 1) / (m - 1)))
    parts = [heads]
    for delta in deltas:
        assert np.max(np.abs(delta.sum(1))) < 1e-9
        correction = np.einsum("dpm,pm->dp", solve20[:, picks], delta, optimize=False)
        parts.append(heads[:, 0, None] + correction)
    return np.column_stack(parts), (
        len(x),
        h,
        m,
        int(np.count_nonzero(z1)),
        float(penalty[0]),
    )


def enriched(x, tr, group, fields, common, seed, marker):
    rng = np.random.default_rng([20261130, 7481, int(seed), marker])
    shared = rng.permutation(common)[:16]
    others = rng.permutation(np.setdiff1d(fields, shared))[:48]
    take = tr["fit"] & np.isin(tr["field"], np.r_[shared, others])
    y, f, g, bl = (
        tr["fluorescence"][take],
        tr["field"][take],
        group[take],
        tr["block"][take],
    )
    folds = np.full(len(f), -1)
    for k, blocks in enumerate(np.array_split(rng.permutation(np.unique(bl)), 3)):
        folds[np.isin(bl, blocks)] = k
    _, penalty = ridge_readouts(x[take], g[:, None].astype(float), folds)
    solve = fixed_solver(x[take], penalty[0])
    # Select one cell from each of two disjoint high groups in each shared field.
    chosen = [
        [rng.choice(np.flatnonzero((f == v) & (g == k))) for v in shared]
        for k in (2, 3)
    ]
    labels = [g.astype(float)]
    for count in (4, 16):
        arms = [np.asarray(candidate[:count]) for candidate in chosen]
        # A tied adjacent rank in either stratum gets the same code in both.
        boundaries = np.logical_and.reduce([np.diff(np.sort(y[ix])) > 0 for ix in arms])
        common_ranks = rankdata(np.r_[0, np.cumsum(boundaries)], method="average")
        codes = (common_ranks - (count + 1) / 2) / count
        for ix in arms:
            shifts = np.empty(count)
            shifts[np.argsort(y[ix], kind="stable")] = codes
            graded = labels[0].copy()
            graded[ix] += shifts
            assert np.isclose(shifts.sum(), 0) and np.max(np.abs(shifts)) < 0.5
            labels.append(graded)
        np.testing.assert_array_equal(f[arms[0]], f[arms[1]])
        np.testing.assert_allclose(
            np.sort(labels[-1] - labels[0]), np.sort(labels[-2] - labels[0])
        )
    return solve @ np.column_stack(labels), (
        len(f),
        int((g == 2).sum()),
        int((g == 3).sum()),
        len(shared),
        len(common),
        float(penalty[0]),
    )


def fit_one(task):
    root, out, j = task
    b = 1
    x, train = read_marker(root, 1, j)
    fields = np.unique(train["field"][train["fit"]])
    gate, _, _ = groups(train["fluorescence"], train["fluorescence"][train["fit"]])
    common = np.intersect1d(
        np.unique(train["field"][train["fit"] & (gate == 2)]),
        np.unique(train["field"][train["fit"] & (gate == 3)]),
    )
    assert len(common) >= 16
    ordinary_heads, enriched_heads, sizes, panel = [], [], [], []
    with threadpool_limits(1):
        for mask in SEEDS:
            take, fold = field_draw(train, mask, j)
            rng = np.random.default_rng([502801, b, j, int(mask)])
            a, measure = ordinary(x[take], train["fluorescence"][take], fold, rng)
            e, case = enriched(x, train, gate, fields, common, mask, j)
            ordinary_heads.append(a)
            enriched_heads.append(e)
            sizes.append(measure)
            panel.append(case)
    path = out / "heads" / f"b{b}_a{j}.npz"
    arrays = {
        "ordinary": ordinary_heads,
        "enriched": enriched_heads,
        "counts": sizes,
        "panel": panel,
        "seeds": SEEDS,
    }
    if path.exists():
        with np.load(path) as f:
            for k, v in arrays.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez_compressed(path, **arrays)
    return path.name, hashlib.sha256(path.read_bytes()).hexdigest()


def scores_to_counts(scores, ids, gold, block, draws):
    # Expand the ranked prefix until every resampled list is filled.
    width = min(512, len(ids))
    while True:
        selected = np.argpartition(scores, -width, axis=0)[-width:, :].T
        order = np.stack(
            [ix[np.lexsort((ids[ix], -s[ix]))] for ix, s in zip(selected, scores.T)]
        )
        minimum = scores[order[:, -1], np.arange(scores.shape[1])]
        # At a tied cutoff the stable order by ID is essential.
        ties = (scores == minimum).sum(0) > 1
        for k in np.flatnonzero(ties):
            order[k] = np.lexsort((ids, -scores[:, k]))[:width]
        try:
            return count_lists(gold, order.astype(np.int32), block, draws)
        except ValueError:
            if width == len(ids):
                raise
            width = min(2 * width, len(ids))


def eval_one(task):
    root, out, j = task
    b = 1
    xt, test = read_marker(root, 0, j)
    ids = test["ids"]
    gold = np.lexsort((ids, -test["fluorescence"])).astype(np.int32)
    levels, block = np.unique(test["block"], return_inverse=True)
    dr = np.random.default_rng(75011 + 919 * b + j).multinomial(
        len(levels), np.full(len(levels), 1 / len(levels)), N_BOOT
    )
    draws = np.vstack((np.ones(len(levels)), dr)).astype(np.int32)
    weights = np.random.default_rng(610231 + b).multinomial(
        len(SEEDS), np.full(len(SEEDS), 1 / len(SEEDS)), N_BOOT
    )
    weights = np.vstack((np.ones(len(SEEDS)), weights)) / len(SEEDS)
    names = BANDS + THIN + REGIONS
    total = np.zeros((1 + N_BOOT, len(names)))
    records = []
    with np.load(out / "heads" / f"b{b}_a{j}.npz") as f:
        ordinary, enriched, stats, panel = (
            f["ordinary"],
            f["enriched"],
            f["counts"],
            f["panel"],
        )
    with threadpool_limits(1):
        for k, s in enumerate(SEEDS):
            scores = xt @ np.column_stack((ordinary[k], enriched[k]))
            hits = scores_to_counts(scores, ids, gold, block.astype(np.int32), draws)
            n = len(BANDS)
            means = np.column_stack(
                (
                    hits[:, :n],
                    hits[:, n : n + N_THIN].mean(1),
                    hits[:, n + N_THIN : n + 2 * N_THIN].mean(1),
                    hits[:, -len(REGIONS) :],
                )
            )
            total += weights[:, k, None] * means
            records.append([b, j, int(s), *stats[k], *panel[k], *means[0]])
    return total, records


def report(out, markers, results):
    names = BANDS + THIN + REGIONS
    marker_boot = np.stack([t for t, _ in results])
    means = marker_boot.mean(axis=0)
    cases = [v for _, records in results for v in records]
    cols = [
        "source",
        "marker_index",
        "seed",
        "ordinary_n",
        "wide_positive",
        "assayed_extreme",
        "nonzero_extreme",
        "ordinary_alpha",
        "enriched_n",
        "shoulder_cells",
        "extreme_cells",
        "selected_fields",
        "available_paired_fields",
        "enriched_alpha",
        *names,
    ]
    pd.DataFrame(cases, columns=cols).to_csv(out / "cases.csv", index=False)
    pd.DataFrame({"source": 1, "method": names, "hits": means[0]}).to_csv(
        out / "yields.csv", index=False
    )
    np.savez_compressed(out / "resamples.npz", hits=means, methods=names)


def main(args):
    out = args.out.resolve()
    (out / "heads").mkdir(exist_ok=True, parents=True)
    with open_bundle(args.inputs) as (root, markers):
        tasks = [(root, out, j) for j in range(len(markers))]
        with ProcessPoolExecutor(args.jobs) as pool:
            hashes = dict(pool.map(fit_one, tasks))
        lock = out / "head_lock.json"
        if lock.exists():
            assert json.loads(lock.read_text()) == hashes
        else:
            lock.write_text(json.dumps(hashes, indent=2))
        print("Locked", len(hashes), "source banks.", flush=True)
        with ProcessPoolExecutor(args.jobs) as pool:
            results = list(pool.map(eval_one, tasks))
        report(out, markers, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--out", type=Path, default=Path("matched_grades"))
    parser.add_argument("--jobs", type=int, default=4)
    main(parser.parse_args())
