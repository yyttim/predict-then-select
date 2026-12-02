"""Sweep the training gate while keeping the held top tenth and 96 places fixed."""

import argparse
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
    family_bounds,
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
    root, source, marker, fields, width = task
    x, train = read_marker(root, source, source, marker)
    z, held = read_marker(root, source, 1 - source, marker)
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


def bounds(x):
    lo, hi = family_bounds(x.reshape(len(x), -1))
    return lo.reshape(x.shape[1:]), hi.reshape(x.shape[1:])


def summarize(fits, fields, components, markers):
    curves, comparisons, choices, draw_rows, counts_rows = [], [], [], [], []
    n = len(GATES)
    idx = list(GATES).index(20)
    by_source = []
    validation = []
    for s in (0, 1):
        per_source = sorted([r for r in fits if r[0] == s], key=lambda r: r[1])
        assert [r[1] for r in per_source] == list(range(len(markers)))
        # Every marker in a source draw uses a single cutoff chosen across markers.
        v = np.mean([r[2] for r in per_source], axis=0)
        w = per_source[0][4]
        h = np.mean([r[3] for r in per_source], axis=0, dtype=np.float64)
        totals = np.einsum("bd,dbc->bc", w, h)
        best = v.argmax(axis=1)
        selected = h[np.arange(len(best)), :, n + best]
        totals = np.column_stack((totals, np.einsum("bd,db->b", w, selected)))
        by_source.append(totals)
        validation.append(v.mean(0))
        for i, choice in enumerate(best):
            draw_rows.append(
                (
                    s,
                    fields,
                    components,
                    103 if fields < 0 else int(SEEDS[i]),
                    GATES[choice],
                    v[i, choice],
                    h[i, 0, n + choice],
                    h[i, 0, n + idx],
                )
            )
        for _, j, _, count, _ in per_source:
            local = count[:, 0].mean(0)
            for q, gate in enumerate(GATES):
                counts_rows.append(
                    (
                        s,
                        markers[j],
                        fields,
                        components,
                        gate,
                        local[q],
                        local[n + q],
                        local[-1],
                    )
                )
    panel = np.stack(by_source, axis=1)
    graded = panel[:, :, n : 2 * n]
    binary = panel[:, :, :n]
    raw = panel[:, :, -2]
    reference = graded[:, :, idx : idx + 1]
    for name, diff in (
        ("graded_minus_20", graded - reference),
        ("graded_minus_binary", graded - binary),
        ("graded_minus_raw", graded - raw[:, :, None]),
    ):
        lower, upper = bounds(diff)
        for s in (0, 1):
            for k, q in enumerate(GATES):
                comparisons.append(
                    (
                        s,
                        fields,
                        components,
                        q,
                        name,
                        diff[0, s, k],
                        lower[s, k],
                        upper[s, k],
                    )
                )
    selection_diff = panel[:, :, -1] - reference[:, :, 0]
    lower, upper = bounds(selection_diff)
    for s in (0, 1):
        for k, q in enumerate(GATES):
            curves.append(
                (
                    s,
                    fields,
                    components,
                    q,
                    binary[0, s, k],
                    graded[0, s, k],
                    raw[0, s],
                    validation[s][k],
                )
            )
        choices.append(
            (
                s,
                fields,
                components,
                panel[0, s, -1],
                reference[0, s, 0],
                selection_diff[0, s],
                lower[s],
                upper[s],
            )
        )
    upper = bounds(graded - reference)[1]
    grid_limits = []
    for s in (0, 1):
        achieved = graded[0, s]
        best = GATES[np.isclose(achieved, achieved.max())]
        grid_limits.append(
            (
                s,
                fields,
                components,
                "|".join(map(str, best)),
                achieved.max(),
                reference[0, s, 0],
                achieved.max() - reference[0, s, 0],
                upper[s].max(),
            )
        )
    return curves, comparisons, choices, draw_rows, counts_rows, grid_limits


def plot(table, directory, source=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame = pd.read_csv(table)
    frame = frame[(frame.fields == 64) & (frame.components == 128)]
    sources = (0, 1) if source is None else (source,)
    size = (7.4, 3.05) if source is None else (5.5, 2.48)
    fig, axes = plt.subplots(1, len(sources), figsize=size, sharey=True, squeeze=False)
    for ax, side in zip(axes[0], sources, strict=True):
        arm = frame[frame.source == side].sort_values("upper_percent")
        ax.axvline(20, color="#9ba6a4", linewidth=0.8, zorder=0)
        ax.plot(
            arm.upper_percent,
            arm.graded_hits,
            "o-",
            color="#116872",
            markersize=3.5,
            linewidth=1.8,
            label="Graded regression",
        )
        ax.plot(
            arm.upper_percent,
            arm.binary_hits,
            "s-",
            color="#ae654d",
            markerfacecolor="white",
            markersize=3.2,
            linewidth=1.2,
            label="Binary ridge",
        )
        ax.axhline(
            arm.raw_hits.iloc[0],
            color="#50585a",
            linestyle="--",
            linewidth=1.1,
            label="Ordinary regression",
        )
        ax.set_xscale("log")
        ax.set_xticks(
            [1, 5, 10, 20, 50, 100], labels=["1", "5", "10", "20", "50", "100"]
        )
        ax.minorticks_off()
        ax.set_ylim(7, 51)
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#8e9695")
        ax.tick_params(length=3, labelsize=9)
        ax.grid(axis="y", color="#e4e8e7", linewidth=0.6)
        ax.set_axisbelow(True)
        if source is None:
            ax.set_title(
                ("A to B", "B to A")[side], loc="left", fontsize=11, fontweight="bold"
            )
        ax.set_xlabel("Upper fraction of training cells (%)", fontsize=9.5)
    axes[0, 0].set_ylabel("Hits per 96 selections", fontsize=9.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.105, right=0.975, bottom=0.21, top=0.79, wspace=0.15)
    directory.mkdir(exist_ok=True, parents=True)
    fig.savefig(directory / "graded-cutoff-sweep.pdf", metadata={"CreationDate": None})
    fig.savefig(directory / "graded-cutoff-sweep.png", dpi=200)
    plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "inputs", type=Path, help="Feature bundle, or result directory with --plot-only"
    )
    cli.add_argument("--out", type=Path, default=Path("grade-cutoff"))
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument(
        "--figures", type=Path, help="Write the 64-field PDF and PNG figure here"
    )
    cli.add_argument("--plot-only", action="store_true")
    args = cli.parse_args()
    if args.plot_only:
        plot(args.inputs / "curves.csv", args.figures or Path("figures"))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    tables = {
        "curves.csv": (
            "source fields components upper_percent binary_hits graded_hits raw_hits source_precision",
            [],
        ),
        "contrasts.csv": (
            "source fields components upper_percent contrast estimate lo hi",
            [],
        ),
        "selection.csv": (
            "source fields components selected_hits fixed20_hits selected_minus_20 lo hi",
            [],
        ),
        "selection_draws.csv": (
            "source fields components seed selected_percent source_precision selected_hits fixed20_hits",
            [],
        ),
        "markers.csv": (
            "source marker fields components upper_percent binary_hits graded_hits raw_hits",
            [],
        ),
        "grid_regret.csv": (
            "source fields components best_grid_percent best_hits fixed20_hits best_minus_20 simultaneous_upper",
            [],
        ),
    }
    with (
        open_bundle(args.inputs) as (root, markers),
        ProcessPoolExecutor(max_workers=args.jobs) as pool,
    ):
        for fields, width in SETTINGS:
            tasks = [
                (root, s, j, fields, width) for s in (0, 1) for j in range(len(markers))
            ]
            fits = list(pool.map(screen, tasks))
            for (name, (columns, past)), rows in zip(
                tables.items(), summarize(fits, fields, width, markers), strict=True
            ):
                past.extend(rows)
                pd.DataFrame(past, columns=columns.split()).to_csv(
                    args.out / name, index=False, float_format="%.8g"
                )
            del fits
            print(f"Finished {fields} fields, {width} components", flush=True)
    if args.figures:
        plot(args.out / "curves.csv", args.figures)


if __name__ == "__main__":
    main()
