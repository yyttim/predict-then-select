"""Vary the number of fine labels while keeping the 20% gate and all training images fixed."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from reproduce import N_BOOT, SEEDS, family_bounds, field_draw, open_bundle, read_marker

from .study import N_THIN, fixed_solver, groups, scores_to_counts

MULTIPLES = (1, 2, 4, 8)
ARMS = ("mean_impute", "unbiased")


def fit(task):
    root, prior, out, b, j = task
    x, train = read_marker(root, b, b, j)
    source_path = prior / "heads" / f"b{b}_a{j}.npz"
    with np.load(source_path) as f:
        old = f["ordinary"]
        penalties = f["counts"][:, 4]
    coefficients, budgets = [], []
    with threadpool_limits(1):
        for k, seed in enumerate(SEEDS):
            keep, _ = field_draw(train, seed, j)
            group, z, _ = groups(train["fluorescence"][keep])
            pos = np.flatnonzero(group > 0)
            h, h1 = len(pos), int((group == 3).sum())
            solve = fixed_solver(x[keep], penalties[k])
            base = solve @ (group > 0)
            full = solve @ (z / z[pos].mean())
            np.testing.assert_allclose(base, old[k, :, 0], atol=1e-10)
            np.testing.assert_allclose(full, old[k, :, 6], atol=1e-10)
            rg = np.random.default_rng([502801, b, j, int(seed)])
            order = pos[rg.random((N_THIN, h)).argsort(axis=1)]
            each = []
            count = []
            for factor in MULTIPLES:
                m = min(h, h1 * factor)
                selected = order[:, :m]
                v = z[selected]
                avg = v.mean(axis=1, keepdims=True)
                centered = v - avg
                derived = (
                    centered / avg,
                    centered * ((h - 1) / (m - 1) / z[pos].mean()),
                )
                for arm, delta in enumerate(derived):
                    w = base[:, None] + np.einsum(
                        "dpm,pm->dp", solve[:, selected], delta
                    )
                    if factor == 1:
                        np.testing.assert_allclose(
                            w,
                            old[k, :, 9 + arm * N_THIN : 9 + (arm + 1) * N_THIN],
                            atol=1e-10,
                        )
                    each.append(w)
                count.append(m)
            coefficients.append(np.stack(each))
            budgets.append([*count, h])
    path = out / "heads" / f"b{b}_a{j}.npz"
    vals = {"weights": coefficients, "budgets": budgets}
    if path.exists():
        with np.load(path) as f:
            for key, value in vals.items():
                np.testing.assert_array_equal(f[key], value)
    else:
        np.savez_compressed(path, **vals)
    return path.name, hashlib.sha256(path.read_bytes()).hexdigest()


def assess(task):
    root, prior, out, b, j = task
    xt, test = read_marker(root, b, 1 - b, j)
    uid, y = test["ids"], test["fluorescence"]
    gold = np.lexsort((uid, -y)).astype(np.int32)
    blocks, g = np.unique(test["block"], return_inverse=True)
    dr = np.random.default_rng(75011 + 919 * b + j).multinomial(
        len(blocks), np.full(len(blocks), 1 / len(blocks)), N_BOOT
    )
    draws = np.vstack((np.ones(len(blocks)), dr)).astype(np.int32)
    sw = np.random.default_rng(610231 + b).multinomial(
        len(SEEDS), np.full(len(SEEDS), 1 / len(SEEDS)), N_BOOT
    )
    sw = np.vstack((np.ones(len(SEEDS)), sw)) / len(SEEDS)
    with np.load(prior / "heads" / f"b{b}_a{j}.npz") as f:
        old = f["ordinary"][:, :, [0, 6]]
    with np.load(out / "heads" / f"b{b}_a{j}.npz") as f:
        coef, budgets = f["weights"], f["budgets"]
    result = np.zeros((N_BOOT + 1, len(MULTIPLES) * 2 + 2))
    rows = []
    with threadpool_limits(1):
        xx = xt - xt.mean(0)
        gram = xx.T @ xx / len(xx)
        for k, seed in enumerate(SEEDS):
            ref = old[k, :, 1]
            variance = ref @ gram @ ref
            full = xt @ old[k]
            ncase = scores_to_counts(full, uid, gold, g.astype(np.int32), draws)
            result[:, 0:2] += sw[:, k, None] * ncase
            for arm_index, w in enumerate(coef[k]):
                score = xt @ w
                d = scores_to_counts(score, uid, gold, g.astype(np.int32), draws)
                mean_hits = d.mean(1)
                result[:, arm_index + 2] += sw[:, k] * mean_hits
                delta = w - ref[:, None]
                disagreement = (
                    np.mean(np.sum(delta * (gram @ delta), axis=0)) / variance
                )
                rows.append(
                    [
                        b,
                        j,
                        int(seed),
                        ARMS[arm_index % 2],
                        MULTIPLES[arm_index // 2],
                        int(budgets[k, arm_index // 2]),
                        int(budgets[k, -1]),
                        mean_hits[0],
                        ncase[0, 0],
                        ncase[0, 1],
                        disagreement,
                    ]
                )
    return result, rows


def run(args):
    out = args.out.resolve()
    prior = args.prior.resolve()
    (out / "heads").mkdir(parents=True, exist_ok=True)
    design = {
        "multiples": MULTIPLES,
        "subsets": N_THIN,
        "arms": ARMS,
        "base": "upper-20% binary, fixed source binary-CV penalty",
        "sampling": "uniform nested subsets of the wide positive group, revealing h1, 2h1, 4h1, 8h1, all grades. The same seed, observations, support and random order as the sparse endpoint in matched_grades.py.",
        "uncertainty": "paired 1,999 source-draw and held spatial block resamples, jointly cover both directions and five budgets for each estimator",
    }
    dpath = out / "design.json"
    if not dpath.exists():
        dpath.write_text(json.dumps(design, indent=2))
    assert json.loads(dpath.read_text()) == json.loads(json.dumps(design))
    with open_bundle(args.inputs) as (root, markers):
        tasks = [(root, prior, out, b, j) for b in (0, 1) for j in range(len(markers))]
        with ProcessPoolExecutor(args.jobs) as pool:
            lock = dict(pool.map(fit, tasks))
        path = out / "lock.json"
        if not path.exists():
            path.write_text(json.dumps(lock, indent=2))
        assert json.loads(path.read_text()) == lock
        with ProcessPoolExecutor(args.jobs) as pool:
            parts = list(pool.map(assess, tasks))
    case = pd.DataFrame(
        [r for _, rows in parts for r in rows],
        columns=[
            "source",
            "marker",
            "seed",
            "arm",
            "multiple",
            "revealed",
            "wide_cells",
            "hits",
            "binary",
            "full",
            "score_mse_over_full_variance",
        ],
    )
    case.to_csv(out / "cases.csv", index=False)
    vals = (
        np.stack([v for v, _ in parts]).reshape(2, len(markers), N_BOOT + 1, -1).mean(1)
    )
    rows = []
    for arm_id, arm in enumerate(ARMS):
        d = np.column_stack(
            [
                vals[b, :, col] - vals[b, :, 0]
                for b in (0, 1)
                for col in [*range(2 + arm_id, vals.shape[2], 2), 1]
            ]
        )
        lo, hi = family_bounds(d)
        for k, (b, m) in enumerate((b, m) for b in (0, 1) for m in (*MULTIPLES, "all")):
            sub = case[(case.source == b) & (case.arm == arm)]
            if m == "all":
                size = sub.wide_cells.median()
                mse = 0.0
            else:
                sub = sub[sub.multiple == m]
                size = sub.revealed.median()
                mse = sub.score_mse_over_full_variance.mean()
            rows.append(
                [b, arm, m, size, vals[b, 0, 0] + d[0, k], d[0, k], lo[k], hi[k], mse]
            )
    res = pd.DataFrame(
        rows,
        columns=[
            "source",
            "arm",
            "multiple",
            "median_graded",
            "hits",
            "gain",
            "lo",
            "hi",
            "relative_score_mse",
        ],
    )
    original = pd.read_csv(prior / "contrasts.csv").query("family=='thin'")
    for record in res[res.multiple == 1].itertuples():
        check = original.query(
            "source==@record.source and target==@record.arm and control=='binary20'"
        )
        np.testing.assert_allclose(record.gain, check.gain.item(), atol=1e-10)
    res.to_csv(out / "curve.csv", index=False)
    print(res.round(2).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prior", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=4)
    run(p.parse_args())
