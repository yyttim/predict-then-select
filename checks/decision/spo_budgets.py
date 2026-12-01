"""Uniform-oracle binary SPO+ at nested label budgets and on all source fields."""

import argparse
import hashlib
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning, linprog
from threadpoolctl import threadpool_limits

from reproduce import (
    N_BOOT,
    SEEDS,
    family_bounds,
    open_bundle,
    paired_resamples,
    read_marker,
    shortlist_hits,
)

from .loss import ALPHAS, capacity, solve_majorant
from .spo import loss, negative_only
from .spo_study import DESIGN, WIDE
from .study import BUDGETS, METHODS, PROTOCOL, digest, freeze, set_and_folds

NAMES = ("spo_original", "spo_wide", "binary10_ridge", "quantitative20")
GRID_NAMES = NAMES[:2]
CONTROLS = NAMES[2:]


def zero_certificate(x, high, k):
    """Residual of a feasible capped convex combination; None if none is found."""
    negative = x[~high]
    if len(negative) < k:
        return None
    target = np.r_[x[high].mean(axis=0), 1.0]
    order = np.random.default_rng(830).permutation(len(negative))
    subsets = [
        order[:size] for size in np.unique(np.minimum([1536, 4096], len(negative)))
    ]
    if len(negative) > 4096:
        # Extra nearby negatives can certify a tail-group mean without solving
        # over the entire slide. Every returned mixture is checked on the
        # original coordinates and obeys the same cap as the full design.
        centered = negative - negative.mean(axis=0)
        cov = centered.T @ centered / len(centered)
        cov.flat[:: len(cov) + 1] += 1e-4
        direction = np.linalg.solve(cov, target[:-1] - negative.mean(axis=0))
        near = np.argsort(-(centered @ direction))
        subsets.extend((np.union1d(order[:700], near[:700]), order))
    for selected in subsets:
        rows = negative[selected]
        size = len(rows)
        matrix = np.vstack((rows.T, np.ones(size)))
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Unrecognized options detected",
                category=OptimizeWarning,
            )
            options = {"primal_feasibility_tolerance": 1e-9, "threads": 1}
            # HiGHS may already have a process-wide scheduler with another
            # thread count. In that case inherit it on the second attempt.
            for _ in range(2):
                result = linprog(
                    np.zeros(size),
                    A_eq=matrix,
                    b_eq=target,
                    bounds=(0, 1 / k),
                    method="highs-ipm",
                    options=options,
                )
                if result.status != 4:
                    break
                options.pop("threads", None)
        if not result.success:
            continue
        weights = np.clip(result.x, 0, 1 / k)
        # Repair the equality residual using strictly interior weights only.
        free = (weights > 1e-8 / k) & (weights < (1 - 1e-8) / k)
        if free.any():
            correction = np.linalg.lstsq(
                matrix[:, free], target - matrix @ weights, rcond=None
            )[0]
            weights[free] += correction
        error = max(
            np.max(np.abs(matrix @ weights - target)),
            -weights.min(),
            weights.max() - 1 / k,
        )
        if error <= 1e-10:
            return float(error)
    return None


def negative_face(centered_negatives, k):
    """Unit-penalty direction when every augmented winner is negative."""
    n, d = centered_negatives.shape
    empty = np.empty(0, dtype=int)
    # On this face the nonconstant part of the loss is homogeneous. Solving at
    # a smaller penalty magnifies a weak nonzero direction without changing it.
    # Strong convexity bounds its error by sqrt(2 * unit-scale dual gap).
    for penalty in (1.0, 0.001, 0.000001, 0.000000001):
        weight, _, gap = solve_majorant(
            centered_negatives,
            np.zeros(n),
            empty,
            k,
            penalty,
            np.zeros(n),
            anchor=np.zeros(d),
        )
        direction = penalty * weight
        norm = np.linalg.norm(direction)
        if norm == 0:
            continue
        delta = np.partition(centered_negatives @ (direction / norm), -k)[-k:].mean()
        error = np.sqrt(2 * penalty * gap)
        if delta < 0 and error <= 0.02 * norm:
            return direction, penalty * gap
    raise ArithmeticError(
        "Could not resolve the nonzero capped-hull separation direction"
    )


def solve_path(x, y, k, penalties):
    high = y > 0
    if not high.any() or high.all():
        return np.zeros((x.shape[1], len(penalties))), True, 0.0, 0.0
    k = min(k, int(high.sum()))
    certificate = zero_certificate(x, high, k)
    if certificate is not None:
        return np.zeros((x.shape[1], len(penalties))), True, certificate, 0.0
    weights = []
    max_gap = 0.0
    centered = x - x[high].mean(axis=0)
    terminal = negative_face(centered[~high], k) if (~high).sum() >= k else None
    for alpha in penalties:
        if terminal is not None and negative_only(x @ (terminal[0] / alpha), y, k):
            weight = terminal[0] / alpha
            gap = terminal[1] / alpha
            if gap <= 8e-6:
                weights.append(weight)
                max_gap = max(max_gap, gap)
                continue
        weight, primal, gap = solve_majorant(
            centered,
            y,
            np.empty(0, dtype=int),
            k,
            alpha,
            np.zeros(len(x)),
            anchor=np.zeros(x.shape[1]),
        )
        actual = loss(x @ weight, y, k) + alpha * (weight @ weight) / 2
        np.testing.assert_allclose(actual, primal, atol=1e-8)
        weights.append(weight)
        max_gap = max(max_gap, gap)
    return np.column_stack(weights), False, 0.0, max_gap


def budget_fit(x, y, folds, target):
    native = np.zeros(len(WIDE))
    max_residual = max_gap = 0.0
    for fold in range(3):
        train = folds != fold
        valid = ~train
        weight, _, residual, gap = solve_path(
            x[train], y[train], capacity(train.sum(), target), WIDE
        )
        k = capacity(valid.sum(), target)
        for i, score in enumerate((x[valid] @ weight).T):
            native[i] += valid.sum() * loss(score, y[valid], k)
        max_residual, max_gap = max(residual, max_residual), max(gap, max_gap)
    offset = len(WIDE) - len(ALPHAS)
    indices = [offset + np.argmin(native[offset:]), np.argmin(native)]
    alphas = tuple(WIDE[i] for i in indices)
    weight, zero, residual, gap = solve_path(
        x, y, capacity(len(y), target), sorted(set(alphas), reverse=True)
    )
    fitted_alphas = sorted(set(alphas), reverse=True)
    return weight[:, [fitted_alphas.index(a) for a in alphas]], (
        *alphas,
        zero,
        residual,
        max(residual, max_residual),
        max(gap, max_gap),
    )


def source(task):
    root, original, output, b, j, budget, first, last = task
    path = output / f"b{b}_m{j}_n{budget}_s{first}.npz"
    if path.exists():
        return path.name, digest(path)
    x, data = read_marker(root, b, b, j)
    with np.load(root / f"batch{1 - b}_rows.npz") as held:
        target = np.count_nonzero(held["marker"] == j)
    seeds = SEEDS if budget != -1 else [103]
    with np.load(original / "heads" / f"b{b}_a{j}_n{budget}.npz") as f:
        np.testing.assert_array_equal(f["seeds"], seeds)
        np.testing.assert_array_equal(f["methods"], METHODS)
        hashes, previous = f["hashes"], f["diagnostics"]
    weights, diagnostics = [], []
    with threadpool_limits(1):
        for i in range(first, last):
            take, folds = set_and_folds(data, seeds[i], j, budget)
            y, ids = data["fluorescence"][take], data["ids"][take]
            binary = (y >= np.sort(y)[-max(2, (len(y) + 9) // 10)]).astype(float)
            assert hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest() == hashes[i]
            np.testing.assert_array_equal(
                previous[i, :3], [len(y), binary.sum(), capacity(len(y), target)]
            )
            w, diag = budget_fit(x[take], binary, folds, target)
            weights.append(w)
            diagnostics.append(diag)
    temp = path.with_suffix(".partial.npz")
    np.savez_compressed(temp, weights=weights, diagnostics=diagnostics)
    temp.replace(path)
    return path.name, digest(path)


def constant_yield(pool_sizes, k=96):
    """Exact expectation under uniformly breaking a complete tie in each resampled pool."""
    sizes = np.asarray(pool_sizes)
    return np.minimum(k, sizes) * ((sizes + 9) // 10) / sizes


def evaluate(task):
    root, original, output, b, j, budget, old_grids = task
    x, rows = read_marker(root, b, 1 - b, j)
    seeds = SEEDS if budget != -1 else [103]
    block, copies, draw_weights = paired_resamples(rows, b, j, len(seeds))
    random_hits = constant_yield(copies @ np.bincount(block))
    ids = rows["ids"]
    gold = np.lexsort((ids, -rows["fluorescence"])).astype(np.int32)
    with np.load(original / "heads" / f"b{b}_a{j}_n{budget}.npz") as saved:
        controls = saved["weights"][:, :, [METHODS.index(name) for name in CONTROLS]]
        sizes = saved["diagnostics"][:, 0].astype(int)
        capacities = saved["diagnostics"][:, 2].astype(int)
    if budget == 64:
        old = []
        for folder in old_grids:
            with np.load(folder / f"b{b}_a{j}.npz") as f:
                assert not f["diagnostics"][:, 3].any()
                old.append((f["weights"][:, :, 0], f["diagnostics"][:, [0, 2]]))
        weights = np.stack([old[0][0], old[1][0]], axis=-1)
        diag = np.column_stack(
            (
                old[0][1][:, 0],
                old[1][1][:, 0],
                np.zeros(len(seeds)),
                np.full((len(seeds), 2), np.nan),
                np.maximum(old[0][1][:, 1], old[1][1][:, 1]),
            )
        )
    else:
        weights, diagnostics = [], []
        for first in range(0, len(seeds), 4):
            with np.load(output / f"b{b}_m{j}_n{budget}_s{first}.npz") as f:
                weights.extend(f["weights"])
                diagnostics.extend(f["diagnostics"])
        weights, diag = np.asarray(weights), np.asarray(diagnostics)
    total = np.zeros((N_BOOT + 1, len(NAMES)))
    records = []
    with threadpool_limits(1):
        for i, w in enumerate(np.concatenate([weights, controls], axis=2)):
            scores = x @ w
            ranks = np.array([np.lexsort((ids, -s)) for s in scores.T], dtype=np.int32)
            hits = shortlist_hits(gold, ranks, block, copies).astype(float)
            constant = np.ptp(scores, axis=0) == 0
            assert np.all(constant[:2] == bool(diag[i, 2]))
            hits[:, constant] = random_hits[:, None]
            total += hits * draw_weights[:, i, None]
            records.append(
                (
                    budget,
                    b,
                    j,
                    int(seeds[i]),
                    sizes[i],
                    capacities[i],
                    *diag[i],
                    *hits[0],
                )
            )
    return total, records


def run(inputs, original, old_grids, output, jobs):
    output.mkdir(parents=True, exist_ok=True)
    assert json.loads((original / "design.json").read_text()) == PROTOCOL
    lock = json.loads((original / "head_lock.json").read_text())
    assert lock["design"] == digest(original / "design.json")
    for name, checksum in lock["heads"].items():
        assert digest(original / "heads" / name) == checksum
    for folder, penalties in zip(old_grids, [ALPHAS, WIDE], strict=True):
        design = {**DESIGN, "penalties_in_2reward_units": penalties}
        assert json.loads((folder / "design.json").read_text()) == json.loads(
            json.dumps(design)
        )
        for name, checksum in json.loads(
            (folder / "head_lock.json").read_text()
        ).items():
            assert digest(folder / name) == checksum
    with open_bundle(inputs) as (root, markers):
        freeze(
            output / "design.json",
            {
                "input_manifest": digest(root / "manifest.json"),
                "control_heads": digest(original / "head_lock.json"),
                "nonzero_direction": "strict separation and at most 2% relative norm error from the unit-face dual gap",
                "old_heads": [digest(p / "head_lock.json") for p in old_grids],
                "budgets": list(BUDGETS),
                "penalties": list(WIDE),
                "selection": "within-source cell-weighted held native SPO+ loss, first minimum on descending grid",
                "test": "96 of all candidates, uniform expected yield for complete score ties, ID order otherwise",
                "uncertainty": "1,999 shared paired draws and held blocks, all-source model fixed",
                "family": "per grid, 4 simultaneous intervals per budget, and a separate family of 4 all-minus-64 changes",
            },
        )
        tasks = [
            (root, original, output, b, j, n, first, min(first + 4, count))
            for n, count in ((-1, 1), (256, len(SEEDS)))
            for first in range(0, count, 4)
            for b in range(2)
            for j in range(len(markers))
        ]
        with ProcessPoolExecutor(jobs) as pool:
            hashes = dict(pool.map(source, tasks))
        freeze(output / "head_lock.json", hashes)
        for name, checksum in hashes.items():
            assert digest(output / name) == checksum
        tasks = [
            (root, original, output, b, j, n, old_grids)
            for n in BUDGETS
            for b in range(2)
            for j in range(len(markers))
        ]
        with ProcessPoolExecutor(min(jobs, 4)) as pool:
            results = list(pool.map(evaluate, tasks))
    macro = (
        np.array([v for v, _ in results])
        .reshape(3, 2, len(markers), N_BOOT + 1, len(NAMES))
        .mean(axis=2)
    )
    cases = pd.DataFrame(
        [row for _, records in results for row in records],
        columns=[
            "fields",
            "source",
            "marker",
            "seed",
            "training_cells",
            "train_k",
            "alpha_original",
            "alpha_wide",
            "zero",
            "zero_residual",
            "max_residual",
            "max_gap",
            *NAMES,
        ],
    )
    cases["marker"] = cases["marker"].map(dict(enumerate(markers)))
    cases.loc[cases.zero == 0, "zero_residual"] = np.nan
    cases.to_csv(output / "decision_spo_budget_cases.csv", index=False)
    yields, differences = [], []
    for grid, method in enumerate(GRID_NAMES):
        diff = macro[:, :, :, grid, None] - macro[:, :, :, 2:]
        for i, n in enumerate(BUDGETS):
            for b in range(2):
                sub = cases[(cases.fields == n) & (cases.source == b)]
                yields.append(
                    (
                        method,
                        n,
                        b,
                        len(sub),
                        int(sub.zero.sum()),
                        *macro[i, b, 0, [grid, 2, 3]],
                    )
                )
        for setting, values in zip(
            ("64", "256", "all", "all_minus_64"),
            [*diff, diff[-1] - diff[0]],
            strict=True,
        ):
            panel = values.transpose(1, 0, 2).reshape(N_BOOT + 1, -1)
            lo, hi = family_bounds(panel)
            for b in range(2):
                for m, control in enumerate(CONTROLS):
                    i = b * len(CONTROLS) + m
                    differences.append(
                        (method, setting, b, control, panel[0, i], lo[i], hi[i])
                    )
    pd.DataFrame(
        yields,
        columns=[
            "method",
            "fields",
            "source",
            "fits",
            "certified_constant",
            "spo_hits",
            *CONTROLS,
        ],
    ).to_csv(output / "decision_spo_budget_yields.csv", index=False)
    pd.DataFrame(
        differences,
        columns=["method", "comparison", "source", "control", "delta", "lo", "hi"],
    ).to_csv(output / "decision_spo_budget_contrasts.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("inputs", "original_decision_results", "original_spo64", "wide_spo64"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(
        args.inputs,
        args.original_decision_results,
        (args.original_spo64, args.wide_spo64),
        args.out,
        args.jobs,
    )
