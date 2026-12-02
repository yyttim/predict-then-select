"""Compare a native precision-at-k objective with prediction objectives on the same acquisitions."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from checks.targets import logistic_readout
from reproduce import (
    N_BOOT,
    SEEDS,
    open_bundle,
    read_marker,
    ridge_readouts,
    shortlist_hits,
)

from .loss import ALPHAS, choose, initializer, ramp_loss

BUDGETS = (64, 256, -1)
METHODS = (
    "ramp_topk",
    "raw",
    "binary10_ridge",
    "binary10_logistic",
    "quantitative20",
    "initializer",
)
PROTOCOL = {
    "basis": "same 128 source-trained optical features and all eight markers",
    "decision": "Kar, Narasimhan & Jain (2015) equation 4, number of list errors divided by capacity; + alpha/2 ||w||^2",
    "train_capacity": "max(1, floor(96*n_labelled/n_candidates+0.5)); min with number of positives when required",
    "solve": "CCCP from fixed binary ridge (0.05); exact Clarabel convex majorants, duality gap <=8e-6; report local stationary fit",
    "penalty_grid": list(ALPHAS),
    "methods": list(METHODS),
    "selection": "minimize the held-source ramp loss in three spatial folds; all comparison models select their own standard validation risk",
    "evaluation": "96 slots in full opposite marker pool; success upper measured tenth; IDs break ties",
    "budgets": list(BUDGETS),
    "source_draws": "40 pre-existing seed IDs shared across 64/256, one all-fields model",
    "uncertainty": "1,999 paired resamples of source draws and screening-slide blocks; equal marker weights",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(path, value):
    if path.exists():
        assert json.loads(path.read_text()) == value
    else:
        tmp = path.with_suffix(".partial")
        tmp.write_text(json.dumps(value, indent=2) + "\n")
        tmp.replace(path)


def set_and_folds(tr, seed, j, budget):
    rng = np.random.default_rng(int(seed) + 551 * j)
    fields = np.unique(tr["field"][tr["fit"]])
    ordered = rng.permutation(fields)
    take = tr["fit"] & np.isin(
        tr["field"], ordered if budget == -1 else ordered[:budget]
    )
    g = tr["block"][take]
    f = np.empty(len(g), int)
    for k, part in enumerate(np.array_split(rng.permutation(np.unique(g)), 3)):
        f[np.isin(g, part)] = k
    return take, f


def source(job):
    directory, root, j, budget = job
    b = 1
    path = directory / "heads" / f"b{b}_a{j}_n{budget}.npz"
    if path.exists():
        return path.name, digest(path)
    features, tr = read_marker(root, 1, j)
    with np.load(root / "batch0_rows.npz") as external:
        ntarget = int((external["marker"] == j).sum())
    masks = SEEDS if budget > 0 else [103]
    heads, diag, hashes = [], [], []
    with threadpool_limits(1):
        for m in masks:
            take, fold = set_and_folds(tr, m, j, budget)
            x = features[take]
            y = tr["fluorescence"][take]
            n = len(y)
            hashes.append(
                hashlib.sha256(
                    np.array(tr["ids"][take], dtype="<i8").tobytes()
                ).hexdigest()
            )
            ordered = np.sort(y)
            binary = (y >= ordered[-max(2, (n + 9) // 10)]).astype(float)
            excess = np.maximum(np.log(y) - np.log(ordered[-max(2, (n + 4) // 5)]), 0.0)
            ridge, _alpha = ridge_readouts(
                x, np.column_stack((y, binary, excess)), fold
            )
            logit = logistic_readout(x, binary, fold, max_iterations=5000)
            w, lam, k, err = choose(x, binary, fold, ntarget)
            initial = initializer(x, binary)
            heads.append(
                np.column_stack(
                    [w, ridge[:, 0], ridge[:, 1], logit, ridge[:, 2], initial]
                )
            )
            value = ramp_loss(x @ w, binary, k)
            start = ramp_loss(x @ initial, binary, k)
            assert (
                value + 0.5 * lam * w @ w
                <= start + 0.5 * lam * initial @ initial + 3e-5
            )
            diag.append(
                (n, int(binary.sum()), k, lam, *err, np.linalg.norm(w), value, start)
            )
    tmp = path.with_suffix(".temp.npz")
    np.savez_compressed(
        tmp,
        weights=heads,
        methods=METHODS,
        seeds=masks,
        diagnostics=diag,
        hashes=hashes,
    )
    tmp.replace(path)
    print("fitted", b, j, budget, len(masks), flush=True)
    return path.name, digest(path)


def evaluate_job(job):
    directory, root, j, budget = job
    b = 1
    x, held = read_marker(root, 0, j)
    ids, y, spatial = held["ids"], held["fluorescence"], held["block"]
    gkeys, g = np.unique(spatial, return_inverse=True)
    gold = np.lexsort((ids, -y)).astype(np.int32)
    rng = np.random.default_rng(75011 + 919 * b + j)
    boot = rng.multinomial(len(gkeys), np.full(len(gkeys), 1 / len(gkeys)), size=N_BOOT)
    draws = np.vstack([np.ones(len(gkeys)), boot]).astype(np.int32)
    path = directory / "heads" / f"b{b}_a{j}_n{budget}.npz"
    with np.load(path) as f:
        weights = f["weights"]
        masks = f["seeds"]
        diag = f["diagnostics"]
        np.testing.assert_array_equal(f["methods"], METHODS)
    n = len(masks)
    weights_boot = np.random.default_rng(610231 + b).multinomial(
        n, np.full(n, 1 / n), size=N_BOOT
    )
    weights_boot = np.vstack([np.ones(n), weights_boot]) / n
    total = np.zeros((N_BOOT + 1, len(METHODS)))
    individual = []
    with threadpool_limits(1):
        for h, (m, w) in enumerate(zip(masks, weights, strict=True)):
            score = x @ w
            orders = np.stack([np.lexsort((ids, -s)) for s in score.T]).astype(np.int32)
            v = shortlist_hits(gold, orders, g.astype(np.int32), draws)
            total += weights_boot[:, h, None] * v
            high = np.zeros(len(ids), bool)
            high[gold[: (len(ids) + 9) // 10]] = True
            np.testing.assert_array_equal(v[0], high[orders[:, :96]].sum(axis=1))
            individual.append((int(m), *v[0], *diag[h]))
    return (b, j, budget), total, individual


def run(inputs, directory, jobs):
    directory.mkdir(exist_ok=True, parents=True)
    (directory / "heads").mkdir(exist_ok=True)
    freeze(directory / "design.json", PROTOCOL)
    with open_bundle(inputs) as (root, markers):
        tasks = [
            (directory, root, j, budget)
            for budget in BUDGETS
            for j in range(len(markers))
        ]
        with ProcessPoolExecutor(jobs) as pool:
            hashes = dict(pool.map(source, tasks))
        freeze(
            directory / "head_lock.json",
            {"design": digest(directory / "design.json"), "heads": hashes},
        )
        for name, h in hashes.items():
            assert digest(directory / "heads" / name) == h
        all_scores = np.zeros((len(BUDGETS), len(markers), N_BOOT + 1, len(METHODS)))
        rows = []
        with ProcessPoolExecutor(min(jobs, 4)) as pool:
            for (_, j, budget), scores, individual in pool.map(evaluate_job, tasks):
                all_scores[BUDGETS.index(budget), j] = scores
                rows.extend((1, markers[j], budget, *r) for r in individual)
    cases = pd.DataFrame(
        rows,
        columns=[
            "source",
            "marker",
            "fields",
            "seed",
            *METHODS,
            "training_cells",
            "positive",
            "train_k",
            "penalty",
            "max_cccp_iters",
            "max_qp_gap",
            "slope_norm",
            "source_loss",
            "initial_source_loss",
        ],
    )
    cases.to_csv(directory / "cases.csv", index=False)
    macro = all_scores.mean(axis=1)
    pd.DataFrame(
        [(budget, 1, *macro[k, 0]) for k, budget in enumerate(BUDGETS)],
        columns=["fields", "source", *METHODS],
    ).to_csv(directory / "means.csv", index=False)
    np.savez_compressed(
        directory / "boot.npz", macro=macro, methods=METHODS, budgets=BUDGETS
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("--out", type=Path, default=Path("decision-results"))
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    run(a.inputs, a.out, a.jobs)
