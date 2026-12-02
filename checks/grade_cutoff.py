"""Sweep the training gate while keeping the held top tenth and 96 places fixed."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

from checks.capacity import pool_cutoffs, ranked_precision
from reproduce import (
    PENALTIES,
    SEEDS,
    field_draw,
    open_bundle,
    paired_resamples,
    read_marker,
)

GATES = np.array([1, 2, 3, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100])
SETTINGS = ((64, 128), (-1, 128), (16, 8))


def targets(y, reference):
    sorted_y = np.sort(reference)
    n = len(reference)
    upper_counts = np.minimum(n, np.maximum(2, (GATES * n + 99) // 100))
    cutoffs = sorted_y[-upper_counts]
    binary = y[:, None] >= cutoffs
    excess = np.maximum(
        0, np.log(np.maximum(y[:, None], 0.001)) - np.log(np.maximum(cutoffs, 0.001))
    )
    return np.column_stack((binary, excess, y))


def slopes(x, y, folds):
    """Choose each squared-loss penalty using cutoffs estimated inside its training fold."""
    errors = np.zeros((len(PENALTIES), 2 * len(GATES) + 1))
    for split in (*np.unique(folds), None):
        take = np.ones(len(y), bool) if split is None else folds != split
        z = targets(y, y[take])
        cx, cz = x[take].mean(0), z[take].mean(0)
        design = x[take] - cx
        eig, vec = eigh(design.T @ design / len(design), check_finite=False)
        cov = vec.T @ (design.T @ (z[take] - cz)) / len(design)
        if split is None:
            return vec @ (cov / (eig[:, None] + PENALTIES[errors.argmin(0)]))
        left = (x[~take] - cx) @ vec
        for i, alpha in enumerate(PENALTIES):
            diff = left @ (cov / (eig[:, None] + alpha)) + cz - z[~take]
            errors[i] += np.square(diff).sum(0)


def validation_precision(x, y, ids, blocks, folds, seed, source, marker, pool_size):
    precision = []
    graded = slice(len(GATES), 2 * len(GATES))
    for h in np.unique(folds):
        train = folds != h
        inner = np.zeros(train.sum(), dtype=int)
        groups = blocks[train]
        rng = np.random.default_rng([11817, int(seed), source, marker, int(h)])
        for f, part in enumerate(np.array_split(rng.permutation(np.unique(groups)), 3)):
            inner[np.isin(groups, part)] = f
        w = slopes(x[train], y[train], inner)[:, graded]
        scores = x[~train] @ w
        truth = y[~train]
        keys = ids[~train]
        high = np.zeros(len(truth), bool)
        high[np.lexsort((keys, -truth))[: (len(truth) + 9) // 10]] = True
        slots = max(1, int(np.ceil(len(truth) * 96 / pool_size)))
        precision.append(
            [
                high[np.lexsort((keys, -s))[:slots]].mean()
                if np.ptp(s)
                else high.mean()
                for s in scores.T
            ]
        )
    return np.mean(precision, axis=0)


def screen(task):
    root, marker, fields, width = task
    source = 1
    x, train = read_marker(root, 1, marker)
    z, held = read_marker(root, 0, marker)
    x = np.ascontiguousarray(x[:, :width])
    z = np.ascontiguousarray(z[:, :width])
    full = fields < 0
    seeds = [103] if full else SEEDS
    block, draws, weights = paired_resamples(held, source, marker, len(seeds))
    order = np.lexsort((held["ids"], -held["fluorescence"]))
    truth_rank = np.argsort(order)
    _, boundary, remainder = pool_cutoffs(order, block, draws)
    quota = np.full((len(draws), 1), 96, dtype=np.int32)
    n = draws @ np.bincount(block)
    tied_hits = 96 * ((n + 9) // 10) / n
    counts = np.empty((len(seeds), len(draws), 2 * len(GATES) + 1), dtype=np.float32)
    source_precision = []
    with threadpool_limits(1):
        for i, seed in enumerate(seeds):
            take, folds = field_draw(train, int(seed), marker, None if full else fields)
            xx, yy = x[take], train["fluorescence"][take]
            source_precision.append(
                validation_precision(
                    xx,
                    yy,
                    train["ids"][take],
                    train["block"][take],
                    folds,
                    seed,
                    source,
                    marker,
                    len(z),
                )
            )
            scores = z @ slopes(xx, yy, folds)
            orders = np.stack([np.lexsort((held["ids"], -s)) for s in scores.T])
            hits = np.rint(
                ranked_precision(
                    block[orders], truth_rank[orders], draws, quota, boundary, remainder
                )[:, :, 0]
                * 0.96
            )
            constant = np.ptp(scores, axis=0) == 0
            hits[:, constant] = tied_hits[:, None]
            counts[i] = hits
    return source, marker, np.array(source_precision), counts, weights


def summarize(fits, fields, width, markers):
    fits = sorted(fits, key=lambda f: f[1])
    precision = np.mean([f[2] for f in fits], axis=0)
    per_draw = np.mean([f[3] for f in fits], axis=0, dtype=np.float64)
    weights = fits[0][4]
    hits = np.einsum("bd,dbc->bc", weights, per_draw)
    n = len(GATES)
    ref_index = list(GATES).index(20)
    binary, graded, raw = hits[:, :n], hits[:, n : 2 * n], hits[:, -1]
    reference = graded[:, ref_index]
    curves = [
        (
            1,
            fields,
            width,
            q,
            binary[0, j],
            graded[0, j],
            raw[0],
            precision[:, j].mean(),
        )
        for j, q in enumerate(GATES)
    ]
    settings = json.loads(
        (
            Path(__file__).resolve().parents[1] / "data/cutoff_critical_values.json"
        ).read_text()
    )[f"{fields}/{width}"]
    contrasts = []
    for label, diffs in (
        ("graded_minus_20", graded - reference[:, None]),
        ("graded_minus_binary", graded - binary),
        ("graded_minus_raw", graded - raw[:, None]),
    ):
        margin = settings[label] * diffs[1:].std(0, ddof=1)
        for j, q in enumerate(GATES):
            contrasts.append(
                (
                    1,
                    fields,
                    width,
                    q,
                    label,
                    diffs[0, j],
                    diffs[0, j] - margin[j],
                    diffs[0, j] + margin[j],
                )
            )
    best = precision.argmax(axis=1)
    chosen = per_draw[np.arange(len(best)), :, n + best]
    selected = np.einsum("bd,db->b", weights, chosen)
    gap = selected - reference
    margin = settings["source_choice"] * gap[1:].std(ddof=1)
    choices = [
        (
            1,
            fields,
            width,
            selected[0],
            reference[0],
            gap[0],
            gap[0] - margin,
            gap[0] + margin,
        )
    ]
    draw_rows = [
        (
            1,
            fields,
            width,
            103 if fields < 0 else int(SEEDS[i]),
            GATES[j],
            precision[i, j],
            chosen[i, 0],
            per_draw[i, 0, n + ref_index],
        )
        for i, j in enumerate(best)
    ]
    marker_rows = []
    for _, j, _, count, _ in fits:
        v = count[:, 0].mean(0)
        for k, q in enumerate(GATES):
            marker_rows.append((1, markers[j], fields, width, q, v[k], v[n + k], v[-1]))
    ymax = graded[0].max()
    gate = "|".join(map(str, GATES[np.isclose(graded[0], ymax)]))
    delta = graded - reference[:, None]
    upper = delta[0] + settings["graded_minus_20"] * delta[1:].std(0, ddof=1)
    grid = [
        (1, fields, width, gate, ymax, reference[0], ymax - reference[0], upper.max())
    ]
    return (curves, contrasts, choices, draw_rows, marker_rows, grid), hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    schema = {
        "curves": "source fields components upper_percent binary_hits graded_hits raw_hits source_precision",
        "contrasts": "source fields components upper_percent contrast estimate lo hi",
        "selection": "source fields components selected_hits fixed20_hits selected_minus_20 lo hi",
        "selection_draws": "source fields components seed selected_percent source_precision selected_hits fixed20_hits",
        "markers": "source marker fields components upper_percent binary_hits graded_hits raw_hits",
        "grid_regret": "source fields components best_grid_percent best_hits fixed20_hits best_minus_20 simultaneous_upper",
    }
    tables = {k: [] for k in schema}
    with (
        open_bundle(args.inputs) as (root, markers),
        ProcessPoolExecutor(args.jobs) as pool,
    ):
        for fields, width in SETTINGS:
            tasks = [(root, j, fields, width) for j in range(len(markers))]
            rows, hits = summarize(
                list(pool.map(screen, tasks)), fields, width, markers
            )
            for dest, records in zip(tables.values(), rows, strict=True):
                dest.extend(records)
            np.savez_compressed(
                args.out / f"resamples_{fields}_{width}.npz",
                hits=hits,
                upper_percent=GATES,
            )
    for name, rows in tables.items():
        pd.DataFrame(rows, columns=schema[name].split()).to_csv(
            args.out / f"{name}.csv", index=False, float_format="%.8g"
        )


if __name__ == "__main__":
    main()
