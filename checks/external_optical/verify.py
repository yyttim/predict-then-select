"""Check raw fluorescence, source fits and top-96 hits independently of the study code."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from study import MARKERS, METHODS, PENALTIES, SEEDS, TEST, TRAIN, hits_curve


def read_assay(path):
    with h5py.File(path) as f:
        events = f["events"]
        a, b = (events[key][:].astype(float) for key in ("fl2_max", "fl3_max"))
        keep = np.empty(len(a), dtype=bool)
        for start in range(0, len(a), 512):
            sl = slice(start, start + 512)
            has_a = events["trace/fl2_raw"][sl].any(axis=1)
            has_b = events["trace/fl3_raw"][sl].any(axis=1)
            np.testing.assert_array_equal(has_a, has_b)
            keep[sl] = has_a
        np.testing.assert_array_equal(keep, (a != 0) | (b != 0))
        positions = np.stack(
            [events[k][:] for k in ("frame", "pos_x", "pos_y")], axis=1
        )
        assert len(np.unique(positions, axis=0)) == len(a)
    # Closed-form solution of both spillover equations.
    return keep, np.column_stack((a - 0.100 * b, b - 0.025 * a))[keep] / 0.9975


def labels(values):
    cols = [values]
    for q in (0.2, 0.01):
        cutoff = np.sort(values)[-int(np.ceil(q * len(values)))]
        cols += [
            values >= cutoff,
            np.maximum(np.log(np.maximum(values, 0.001) / cutoff), 0),
        ]
    return np.column_stack(cols)


def audit(inputs, out):
    results = pd.read_csv(out / "lists.csv").query("budget == 400")
    results = results.set_index(["sample", "marker", "method", "draw"]).hits
    with np.load(out / "trained_400.npz") as f:
        coef, penalty = f["coef"], f["penalties"]
    x, y = {}, {}
    for file in (*TRAIN, *TEST):
        keep, y[file] = read_assay(inputs / (file + ".rtdc"))
        np.testing.assert_array_equal(keep, np.load(out / (file + "_recorded.npy")))
        x[file] = np.load(out / (file + "_features.npy"))[keep].astype(float)
    sources = [len(y[k]) for k in TRAIN]
    source_blocks = np.concatenate(
        [32 * i + np.arange(n) * 32 // n for i, n in enumerate(sources)]
    )
    x_train = np.concatenate([x[k] for k in TRAIN])
    y_train = np.concatenate([y[k] for k in TRAIN])
    for draw in (0, 19, 39):
        rng = np.random.default_rng(SEEDS[draw])
        ix = np.r_[
            rng.permutation(sources[0])[:200],
            sources[0] + rng.permutation(sources[1])[:200],
        ]
        folds = [
            np.isin(source_blocks[ix], group)
            for group in np.array_split(
                rng.permutation(np.unique(source_blocks[ix])), 3
            )
        ]
        for j, marker in enumerate(MARKERS):
            target = labels(y_train[ix, j])
            errors = np.zeros((len(PENALTIES), 5))
            for p, lam in enumerate(PENALTIES):
                for val in folds:
                    model = Ridge(alpha=lam * sum(~val), solver="cholesky").fit(
                        x_train[ix][~val], target[~val]
                    )
                    errors[p] += (
                        (model.predict(x_train[ix][val]) - target[val]) ** 2
                    ).sum(axis=0)
            for h, method in enumerate(METHODS):
                lam = PENALTIES[errors[:, h].argmin()]
                assert lam == penalty[draw, j * 5 + h]
                model = Ridge(alpha=len(ix) * lam, solver="cholesky").fit(
                    x_train[ix], target[:, h]
                )
                np.testing.assert_allclose(
                    model.coef_, coef[draw, :, j * 5 + h], rtol=1e-8, atol=1e-9
                )
                for file in TEST:
                    value = y[file][:, j]
                    score = model.predict(x[file])
                    order = np.argsort(-score, kind="stable")
                    groups = np.arange(len(score)) * 32 // len(score)
                    truth = np.argsort(-value, kind="stable")
                    hits = np.isin(
                        order[:96], truth[: int(np.ceil(len(value) / 10))]
                    ).sum()
                    assert hits == results[file, marker, method, draw]
                    # Explicitly expand events in a block bootstrap and compare its top lists.
                    if draw == 0 and h == 0:
                        weights = np.random.default_rng(999).multinomial(
                            32, np.ones(32) / 32
                        )
                        ids = np.repeat(np.arange(len(value)), weights[groups])
                        selected = np.argsort(-score[ids], kind="stable")[:96]
                        high = np.argsort(-value[ids], kind="stable")[
                            : int(np.ceil(len(ids) / 10))
                        ]
                        reference = len(np.intersect1d(selected, high))
                        computed = hits_curve(
                            truth, order[None, :], groups, weights[None, :]
                        )
                        assert computed[0, 0] == reference
    print(
        "Verified all five raw assay files, 30 independent ridge fits and 90 held lists."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(2):
        audit(args.inputs, args.out)
