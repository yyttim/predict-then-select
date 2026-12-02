"""Compare rankings from full-order and upper-fifth training across image feature counts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from checks.feature_crossover import COMPONENTS, contraction_bounds, intervals
from checks.listmle import listmle_readout
from checks.listnet import listnet_readout
from checks.ranknet import fit_ranknet
from checks.ranksvm import fit_ranksvm
from reproduce import (
    PENALTIES,
    field_draw,
    open_bundle,
    paired_resamples,
    read_marker,
    ridge_readouts,
    shortlist_hits,
)

RANKERS = (
    "RankNet",
    "RankNet20",
    "RankSVM",
    "RankSVM20",
    "ListMLE",
    "ListMLE20",
    "ListNet",
)


def scores_for_marker(task):
    root, source, marker = task
    x, train = read_marker(root, source, source, marker)
    held_x, held = read_marker(root, source, 1 - source, marker)
    take, folds = field_draw(train, 103, marker, fields=None)
    labels, ids = train["fluorescence"][take], train["ids"][take]
    gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
    blocks, draws, _ = paired_resamples(held, source, marker, 1)
    results = []
    with threadpool_limits(1):
        for size in COMPONENTS:
            features = np.ascontiguousarray(x[take, :size])
            raw, _ = ridge_readouts(features, labels[:, None], folds)
            slopes = [raw]
            for ranker in (fit_ranknet, fit_ranksvm):
                for upper in (False, True):
                    w, _ = ranker(features, labels, folds, upper=upper)
                    slopes.append(w)
            for upper in (False, True):
                w, _ = listmle_readout(features, labels, ids, folds, upper=upper)
                slopes.append(w)
            w, _ = listnet_readout(features, labels, folds, PENALTIES)
            slopes.append(w)
            predictions = held_x[:, :size] @ np.column_stack(slopes)
            orders = np.stack([np.lexsort((held["ids"], -s)) for s in predictions.T])
            results.append(shortlist_hits(gold, orders.astype(np.int32), blocks, draws))
    return np.stack(results, axis=1)


def summarize(panel, out):
    out.mkdir(parents=True, exist_ok=True)
    gaps = panel[..., 1:] - panel[..., :1]
    lo, hi = intervals(gaps)
    rows = [
        (
            s,
            size,
            ranker,
            panel[0, s, j, 0],
            panel[0, s, j, k + 1],
            gaps[0, s, j, k],
            lo[s, j, k],
            hi[s, j, k],
        )
        for s in range(2)
        for j, size in enumerate(COMPONENTS)
        for k, ranker in enumerate(RANKERS)
    ]
    pd.DataFrame(
        rows,
        columns=[
            "source",
            "components",
            "ranker",
            "raw_hits",
            "ranker_hits",
            "ranker_minus_raw",
            "lo",
            "hi",
        ],
    ).to_csv(out / "rank_losses.csv", index=False, float_format="%.8g")
    shift = gaps[:, :, 0] - gaps[:, :, -1]
    lo, hi = intervals(shift)
    rows = [
        (
            s,
            ranker,
            gaps[0, s, 0, k],
            gaps[0, s, -1, k],
            shift[0, s, k],
            lo[s, k],
            hi[s, k],
        )
        for s in range(2)
        for k, ranker in enumerate(RANKERS)
    ]
    pd.DataFrame(
        rows,
        columns=[
            "source",
            "ranker",
            "gap_at_8",
            "gap_at_128",
            "eight_minus_128",
            "lo",
            "hi",
        ],
    ).to_csv(out / "rank_loss_changes.csv", index=False, float_format="%.8g")
    lo, hi = contraction_bounds(gaps)
    rows = []
    for s in range(2):
        for j, size in enumerate((64, 96)):
            for k, ranker in enumerate(RANKERS):
                small = gaps[0, s, 0, k]
                larger = gaps[0, s, COMPONENTS.index(size), k]
                rows.append(
                    (
                        s,
                        size,
                        ranker,
                        small,
                        larger,
                        abs(small) - abs(larger),
                        lo[s, j, k],
                        hi[s, j, k],
                    )
                )
    pd.DataFrame(
        rows,
        columns=[
            "source",
            "higher_components",
            "ranker",
            "gap_at_8",
            "gap_at_higher",
            "absolute_gap_reduction",
            "lo",
            "hi",
        ],
    ).to_csv(out / "rank_loss_contractions.csv", index=False, float_format="%.8g")


def draw_curves(table, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    styles = {
        "RankNet": ("#A15431", "o", "-"),
        "RankSVM": ("#4e6086", "s", "--"),
        "ListMLE": ("#816286", "^", "-."),
        "ListNet": ("#116872", "D", "-"),
    }
    with plt.rc_context(
        {"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42}
    ):
        fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.0), sharex=True, sharey="row")
        fig.subplots_adjust(
            left=0.13, right=0.98, bottom=0.13, top=0.83, hspace=0.4, wspace=0.15
        )
        for source, direction in enumerate(("A to B", "B to A")):
            for row, title in enumerate(("Full order", "Upper-range targets")):
                ax = axes[row, source]
                for name, (color, symbol, line) in styles.items():
                    if name == "ListNet" and row == 0:
                        continue
                    label = name + "20" if row == 1 and name != "ListNet" else name
                    curve = table[
                        (table.source == source) & (table.ranker == label)
                    ].sort_values("components")
                    ax.plot(
                        curve.components,
                        curve.ranker_minus_raw,
                        marker=symbol,
                        linestyle=line,
                        color=color,
                        markersize=4.1,
                        linewidth=1.5,
                        markerfacecolor="white"
                        if name in ("RankSVM", "ListMLE")
                        else color,
                    )
                ax.axhline(0, color="#606d70", linewidth=0.9)
                ax.set_title(
                    f"{direction}   ·   {title}",
                    loc="left",
                    fontsize=9,
                    weight="semibold",
                )
                ax.set_xscale("log", base=2)
                ax.set_xticks(COMPONENTS, [str(d) for d in COMPONENTS])
                ax.set_yticks([-20, -10, 0] if row == 0 else [-5, 0, 5, 10])
                ax.set_ylim((-23, 2) if row == 0 else (-6, 14))
                ax.grid(axis="y", color="#dce2e3", linewidth=0.6)
                ax.spines[["top", "right"]].set_visible(False)
                ax.spines[["left", "bottom"]].set_color("#9aa2a4")
                ax.tick_params(length=2.5, labelsize=7.7)
                ax.set_axisbelow(True)
        handles = [
            Line2D(
                [], [], color=c, marker=symbol, linestyle=line, label=name, markersize=4
            )
            for name, (c, symbol, line) in styles.items()
        ]
        fig.legend(
            handles=handles,
            loc="upper center",
            ncol=4,
            frameon=False,
            columnspacing=1.6,
        )
        fig.text(
            0.027,
            0.49,
            "Extra hits per 96 over ordinary regression",
            rotation=90,
            va="center",
        )
        fig.text(0.55, 0.025, "Available image components", ha="center")
        destination.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            destination / "ranker-feature-curves.pdf", metadata={"CreationDate": None}
        )
        fig.savefig(destination / "ranker-feature-curves.png", dpi=200)
        plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--figures", type=Path, help="Also plot the feature curves")
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    with (
        open_bundle(args.inputs) as (root, markers),
        ProcessPoolExecutor(max_workers=args.jobs) as pool,
    ):
        tasks = [(root, s, j) for s in (0, 1) for j in range(len(markers))]
        data = np.stack(list(pool.map(scores_for_marker, tasks)))
    panel = (
        data.reshape(2, len(markers), *data.shape[1:])
        .mean(axis=1)
        .transpose(1, 0, 2, 3)
    )
    summarize(panel, args.out)
    if args.figures:
        draw_curves(pd.read_csv(args.out / "rank_losses.csv"), args.figures)


if __name__ == "__main__":
    main()
