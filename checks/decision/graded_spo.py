"""Test an upper-fifth quantitative payoff in the same SPO+ shortlist model."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from reproduce import (
    CUTOFFS,
    N_BOOT,
    SEEDS,
    family_bounds,
    fluorescence_targets,
    open_bundle,
    paired_resamples,
    read_marker,
    shortlist_hits,
)

from .loss import ALPHAS, capacity, solve_majorant
from .spo import capped_hull_contains
from .spo_study import NAMES as BINARY_METHODS
from .spo_study import WIDE
from .study import digest, freeze, set_and_folds

METHODS = (
    "graded_spo_original",
    "graded_spo_wide",
    "graded_spo_extended",
    "binary_spo_wide",
    "binary_ridge",
    "graded_ridge",
)
REFERENCE = {
    "binary_spo_wide": "spo_uniform",
    "binary_ridge": "binary10_ridge",
    "graded_ridge": "quantitative20",
}


def oracle(y, k):
    cut = np.partition(y, -k)[-k]
    above, tied = y > cut, y == cut
    return (above + tied * ((k - above.sum()) / tied.sum())) / k


def loss(s, y, k):
    weights = oracle(y, k)
    return np.partition(s - y, -k)[-k:].mean() + weights @ (y - s)


def payoff(y):
    labels = fluorescence_targets(y)
    col = 1 + 2 * CUTOFFS.index(20)
    membership, excess = labels[:, col : col + 2].T
    mean_excess = excess[membership.astype(bool)].mean()
    return excess / mean_excess if mean_excess > 0 else np.zeros_like(excess)


def fit(x, y, k, alpha):
    weights = oracle(y, k)
    anchor = weights @ x
    # Fit v = scale*w to preserve the score direction at large penalties.
    scale = max(1.0, alpha)
    v, primal, gap = solve_majorant(
        x,
        scale * y,
        np.flatnonzero(weights),
        k,
        alpha / scale,
        np.zeros(len(x)),
        anchor=anchor,
    )
    if np.linalg.norm(v) < 1e-4 and capped_hull_contains(x[y == y.min()], anchor, k):
        v.fill(0)
    w = v / scale
    np.testing.assert_allclose(
        loss(x @ w, y, k) + alpha * (w @ w) / 2,
        (primal - 1) / scale + weights @ y,
        atol=2e-6,
    )
    return w, gap / scale


def terminal_threshold(x, y, k, direction):
    low = y == y.min()
    if low.sum() < k:
        raise ValueError("Too few minimum-payoff rows for the terminal-face check")
    if low.all():
        return 0.0
    score = x @ direction
    last = np.partition(score[low], -k)[-k]
    return max(0.0, np.max((score[~low] - last) / (y[~low] - y.min())))


def terminal_fit(x, y, k):
    # Once the k loss-augmented winners all have minimum payoff, alpha*w
    # solves the same unit-penalty problem for every larger regularizer.
    low = y == y.min()
    if low.sum() < k:
        raise ValueError("Expected at least k minimum-payoff training rows")
    anchor = oracle(y, k) @ x
    v, _, gap = solve_majorant(
        x[low],
        np.ones(low.sum()),
        np.array([], dtype=int),
        k,
        1.0,
        np.zeros(low.sum()),
        anchor=anchor,
    )
    if np.linalg.norm(v) < 1e-4 and capped_hull_contains(x[low], anchor, k):
        v.fill(0)
    return v, terminal_threshold(x, y, k, v), gap


def choose(x, y, fold, pool):
    pieces = []
    terminal_max = 0.0
    for f in range(3):
        tr, va = fold != f, fold == f
        xt, xv, yt, yv = x[tr], x[va], y[tr], y[va]
        kt, kv = capacity(len(xt), pool), capacity(len(xv), pool)
        direction, threshold, gap = terminal_fit(xt, yt, kt)
        terminal_max = max(
            terminal_max, threshold, terminal_threshold(xv, yv, kv, direction)
        )
        pieces.append((xt, yt, kt, xv, yv, kv, direction, threshold, gap))
    k = capacity(len(x), pool)
    full_direction, full_threshold, full_gap = terminal_fit(x, y, k)
    terminal_max = max(terminal_max, full_threshold)
    max_exponent = max(4, int(np.ceil(np.log10(max(1.0, terminal_max + 1)))))
    grid = tuple(10.0**v for v in range(max_exponent, 3, -1)) + WIDE
    errors = np.zeros(len(grid))
    worst = 0.0
    for xt, yt, kt, xv, yv, kv, direction, threshold, gap_terminal in pieces:
        for j, alpha in enumerate(grid):
            if alpha >= max(1.0, threshold):
                w, gap = direction / alpha, gap_terminal / alpha
            else:
                w, gap = fit(xt, yt, kt, alpha)
            errors[j] += len(yv) * loss(xv @ w, yv, kv)
            worst = max(worst, gap)
    chosen = [
        candidates[errors[-len(candidates) :].argmin()]
        for candidates in (ALPHAS, WIDE, grid)
    ]
    heads = {}
    for alpha in set(chosen):
        if alpha >= max(1.0, full_threshold):
            heads[alpha], gap = full_direction / alpha, full_gap / alpha
        else:
            heads[alpha], gap = fit(x, y, k, alpha)
        worst = max(worst, gap)
    return np.column_stack([heads[a] for a in chosen]), [
        *chosen,
        worst,
        terminal_max,
        grid[0],
    ]


def train_source(task):
    root, ref, out, b, j = task
    name = f"b{b}_a{j}.npz"
    x, data = read_marker(root, b, b, j)
    with np.load(root / f"batch{1 - b}_rows.npz") as rows:
        pool = int((rows["marker"] == j).sum())
    heads, checks = [], []
    with np.load(ref / name) as baseline, threadpool_limits(1):
        control = baseline["weights"]
        columns = [BINARY_METHODS.index(method) for method in REFERENCE.values()]
        for i, seed in enumerate(SEEDS):
            use, fold = set_and_folds(data, seed, j, 64)
            w, diag = choose(
                x[use], payoff(data["fluorescence"][use].astype(float)), fold, pool
            )
            heads.append(np.column_stack([w, control[i][:, columns]]))
            checks.append(diag)
    np.savez_compressed(out / name, weights=heads, diagnostics=checks)
    print("Fitted", b, j, flush=True)
    return name, digest(out / name)


def evaluate(task):
    root, _, out, b, j = task
    x, data = read_marker(root, b, 1 - b, j)
    ids = data["ids"]
    truth = np.lexsort((ids, -data["fluorescence"])).astype(np.int32)
    block, copies, frequency = paired_resamples(data, b, j, len(SEEDS))
    sizes = copies @ np.bincount(block)
    chance = 96 * ((sizes + 9) // 10) / sizes
    total = np.zeros((N_BOOT + 1, len(METHODS)))
    cases = []
    with np.load(out / f"b{b}_a{j}.npz") as saved, threadpool_limits(1):
        for i, (w, diag) in enumerate(
            zip(saved["weights"], saved["diagnostics"], strict=True)
        ):
            s = x @ w
            ranks = np.stack([np.lexsort((ids, -v)) for v in s.T]).astype(np.int32)
            hits = shortlist_hits(truth, ranks, block, copies).astype(float)
            constant = np.ptp(s, axis=0) == 0
            hits[:, constant] = chance[:, None]
            total += frequency[:, i, None] * hits
            cases.append((int(SEEDS[i]), *hits[0], *diag, *constant[:3]))
    return total, cases


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("binary_spo_wide", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    out, ref = args.out, args.binary_spo_wide
    out.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((ref / "design.json").read_text())
    if (
        protocol["penalties_in_2reward_units"] != list(WIDE)
        or protocol["seeds"] != list(SEEDS)
        or protocol["fields"] != 64
    ):
        raise ValueError("Expected matching wide-grid binary SPO+ fits")
    for name, sha in json.loads((ref / "head_lock.json").read_text()).items():
        if digest(ref / name) != sha:
            raise ValueError(f"Changed binary reference {name}")
    with open_bundle(args.inputs) as (root, markers):
        freeze(
            out / "design.json",
            {
                "payoff": "upper-fifth log excess, mean one among gate-positive cells",
                "grid": list(WIDE),
                "extended_grid": "add decades through the terminal face of every source fold and its validation scores",
                "outcome": "96 candidates per held preparation, evaluated against the measured top decile",
                "fields": 64,
                "feature_manifest": digest(root / "manifest.json"),
                "binary_reference": digest(ref / "head_lock.json"),
                "seeds": list(map(int, SEEDS)),
            },
        )
        tasks = [(root, ref, out, b, j) for b in (0, 1) for j in range(len(markers))]
        lock = out / "head_lock.json"
        if lock.exists():
            hashes = json.loads(lock.read_text())
        else:
            with ProcessPoolExecutor(args.jobs) as ex:
                hashes = dict(ex.map(train_source, tasks))
            freeze(lock, hashes)
        expected = {f"b{b}_a{j}.npz" for _, _, _, b, j in tasks}
        if set(hashes) != expected or any(
            sha != digest(out / name) for name, sha in hashes.items()
        ):
            raise ValueError("Changed or incomplete graded model bank")
        with ProcessPoolExecutor(min(args.jobs, 4)) as ex:
            results = list(ex.map(evaluate, tasks))
    means = (
        np.stack([v[0] for v in results])
        .reshape(2, len(markers), N_BOOT + 1, -1)
        .mean(1)
    )
    records = [
        (b, markers[j], *rec)
        for (_, _, _, b, j), (_, entries) in zip(tasks, results, strict=True)
        for rec in entries
    ]
    cols = [
        "source",
        "marker",
        "seed",
        *METHODS,
        "alpha_original",
        "alpha_wide",
        "alpha_extended",
        "max_gap",
        "terminal_threshold",
        "largest_penalty",
        "flat_original",
        "flat_wide",
        "flat_extended",
    ]
    cases = pd.DataFrame(records, columns=cols)
    index = ["source", "marker", "seed"]
    previous = pd.read_csv(ref / "cases.csv").set_index(index).sort_index()
    current = cases.set_index(index).sort_index()
    pd.testing.assert_index_equal(current.index, previous.index)
    np.testing.assert_allclose(
        current[list(REFERENCE)], previous[list(REFERENCE.values())], atol=1e-8
    )
    cases.to_csv(out / "cases.csv", index=False)
    rows = [(b, name, means[b, 0, i]) for b in (0, 1) for i, name in enumerate(METHODS)]
    pd.DataFrame(rows, columns=["source", "method", "hits96"]).to_csv(
        out / "yields.csv", index=False
    )
    pairs = [
        (b, i, j) for b in (0, 1) for i, j in ((1, 3), (1, 4), (1, 5), (0, 5), (2, 5))
    ]
    delta = np.column_stack([means[b, :, i] - means[b, :, j] for b, i, j in pairs])
    lo, hi = family_bounds(delta)
    rows = [
        (b, METHODS[i], METHODS[j], delta[0, c], lo[c], hi[c])
        for c, (b, i, j) in enumerate(pairs)
    ]
    pd.DataFrame(
        rows, columns=["source", "target", "control", "gain", "lo", "hi"]
    ).to_csv(out / "contrasts.csv", index=False)


if __name__ == "__main__":
    main()
