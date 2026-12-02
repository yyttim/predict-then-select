"""A globally solved direct-decision comparator on the primary 64-field screen."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from reproduce import (
    N_BOOT,
    SEEDS,
    open_bundle,
    paired_resamples,
    read_marker,
    shortlist_hits,
)

from .loss import ALPHAS, capacity
from .spo import choose
from .study import METHODS, PROTOCOL, digest, freeze, set_and_folds

CONTROLS = ("binary10_ridge", "ramp_topk", "quantitative20")
NAMES = ("spo_uniform", "spo_uniform_cv_hits", *CONTROLS)
WIDE = (1000.0, 100.0, 10.0, *ALPHAS)
DESIGN = {
    "fields": 64,
    "seeds": list(map(int, SEEDS)),
    "penalties_in_2reward_units": ALPHAS,
    "oracle": "uniform mean over all binary-reward-optimal k-positive shortlists",
    "cv": "primary within-source spatial-fold average native loss weighted by cell count",
    "sensitivity": "maximum total source-held hits; ties by native loss then larger penalty",
    "pairing": "same source rows, folds, released fixed features and 96-slot test pool as ramp",
}


def source(task):
    root, original, output, j, penalties = task
    b = 1
    x, data = read_marker(root, 1, j)
    with np.load(root / "batch0_rows.npz") as held_rows:
        target = int((held_rows["marker"] == j).sum())
    with np.load(original / "heads" / f"b{b}_a{j}_n64.npz") as reference:
        np.testing.assert_array_equal(reference["seeds"], SEEDS)
        np.testing.assert_array_equal(reference["methods"], METHODS)
        checks = reference["hashes"]
        original_diag = reference["diagnostics"]
        ci = [METHODS.index(name) for name in CONTROLS]
        controls = reference["weights"][:, :, ci]
    fitted, diagnostics = [], []
    for i, seed in enumerate(SEEDS):
        take, folds = set_and_folds(data, seed, j, 64)
        y, ids = data["fluorescence"][take], data["ids"][take]
        binary = (y >= np.sort(y)[-max(2, (len(y) + 9) // 10)]).astype(float)
        assert hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest() == checks[i]
        np.testing.assert_array_equal(
            original_diag[i, :3], (len(y), binary.sum(), capacity(len(y), target))
        )
        with threadpool_limits(1):
            w, diag = choose(x[take], binary, ids, folds, target, penalties)
        fitted.append(np.column_stack([w, controls[i]]))
        diagnostics.append(diag)
    path = output / f"b{b}_a{j}.npz"
    np.savez_compressed(path, weights=fitted, diagnostics=diagnostics)
    print("fitted", b, j, flush=True)
    return path.name, digest(path)


def evaluate(task):
    root, _, output, j, _ = task
    b = 1
    x, rows = read_marker(root, 0, j)
    ids = rows["ids"]
    gold = np.lexsort((ids, -rows["fluorescence"])).astype(np.int32)
    truth = np.zeros(len(ids), dtype=bool)
    truth[gold[: (len(gold) + 9) // 10]] = True
    blocks, copies, seed_weights = paired_resamples(rows, b, j, len(SEEDS))
    total = np.zeros((N_BOOT + 1, len(NAMES)))
    cases = []
    with np.load(output / f"b{b}_a{j}.npz") as head, threadpool_limits(1):
        for i, (w, diag) in enumerate(
            zip(head["weights"], head["diagnostics"], strict=True)
        ):
            ranks = np.stack([np.lexsort((ids, -s)) for s in (x @ w).T]).astype(
                np.int32
            )
            hits = shortlist_hits(gold, ranks, blocks, copies)
            np.testing.assert_array_equal(hits[0], truth[ranks[:, :96]].sum(axis=1))
            total += hits * seed_weights[:, i, None]
            cases.append((int(SEEDS[i]), *hits[0], *diag))
    return total, cases


def run(inputs, original, output, jobs, wide):
    output.mkdir(exist_ok=True, parents=True)
    assert json.loads((original / "design.json").read_text()) == PROTOCOL
    lock = json.loads((original / "head_lock.json").read_text())
    assert lock["design"] == digest(original / "design.json")
    for name, checksum in lock["heads"].items():
        if name.endswith("_n64.npz"):
            assert checksum == digest(original / "heads" / name)
    penalties = WIDE if wide else ALPHAS
    design = {**DESIGN, "penalties_in_2reward_units": penalties}
    freeze(output / "design.json", json.loads(json.dumps(design)))
    with open_bundle(inputs) as (root, markers):
        tasks = [(root, original, output, j, penalties) for j in range(len(markers))]
        with ProcessPoolExecutor(jobs) as pool:
            hashes = dict(pool.map(source, tasks))
        freeze(output / "head_lock.json", hashes)
        for name, checksum in hashes.items():
            assert checksum == digest(output / name)
        with ProcessPoolExecutor(min(jobs, 4)) as pool:
            results = list(pool.map(evaluate, tasks))
    total = np.stack([r[0] for r in results])
    means = total.mean(axis=0)
    cases = [
        (1, marker, *row)
        for marker, (_, records) in zip(markers, results, strict=True)
        for row in records
    ]
    columns = [
        "source",
        "marker",
        "seed",
        *NAMES,
        "alpha_primary",
        "alpha_cv_hits",
        "max_qp_gap",
        "zero_primary",
        "zero_cv_hits",
        "norm_primary",
        "widest_plateau",
    ]
    pd.DataFrame(cases, columns=columns).to_csv(output / "cases.csv", index=False)
    rows = [(1, "mean", *means[0])]
    rows.extend((1, name, *total[j, 0]) for j, name in enumerate(markers))
    pd.DataFrame(rows, columns=["source", "marker", *NAMES]).to_csv(
        output / "yields.csv", index=False
    )
    np.savez_compressed(output / "resamples.npz", hits=means, methods=NAMES)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("decision_results", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--wide", action="store_true", help="extend the regularization grid"
    )
    args = parser.parse_args()
    run(args.inputs, args.decision_results, args.out, args.jobs, args.wide)
