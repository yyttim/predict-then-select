"""Rebuild the report figures and training-size plot from the study tables."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

TEAL = "#116872"
RUST = "#A15431"
INK = "#29363B"
GRID = "#E0E4E5"
GREY = "#647077"
WIDTH = 5.50
TRANSFERS = [(0, "A to B", TEAL, "o", TEAL), (1, "B to A", RUST, "s", "white")]


def save(fig, dest, name, **options):
    fig.savefig(
        dest / f"{name}.pdf", format="pdf", metadata={"CreationDate": None}, **options
    )
    fig.savefig(dest / f"{name}.png", dpi=200, **options)
    plt.close(fig)


def guide(ax, axis):
    ax.grid(axis=axis, color=GRID, linewidth=0.55)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=2.4, width=0.55, pad=3)


def legend(fig, handles, labels):
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.54, 1.005),
        ncol=len(labels),
        handlelength=1.8,
        columnspacing=1.6,
        handletextpad=0.45,
        borderaxespad=0.18,
    )


def direction_key(fig):
    handles = [
        Line2D(
            [],
            [],
            ls="none",
            marker=symbol,
            color=color,
            mfc=fill,
            markersize=3.7,
            markeredgewidth=1,
        )
        for _, _, color, symbol, fill in TRANSFERS
    ]
    legend(fig, handles, [label for _, label, _, _, _ in TRANSFERS])


def training(data, dest):
    curve = pd.read_csv(data / "cutoff_curve.csv")
    baselines = pd.read_csv(data / "baselines.csv")
    cutoffs = [20, 10, 5, 3, 2, 1]
    fig, (gate, benchmark) = plt.subplots(
        1,
        2,
        figsize=(WIDTH, 2.54),
        sharey=True,
        gridspec_kw={"width_ratios": [1.53, 1]},
    )
    fig.subplots_adjust(left=0.088, right=0.985, bottom=0.235, top=0.755, wspace=0.15)
    for source, _, color, symbol, fill in TRANSFERS:
        arm = curve[curve.source == source].set_index("upper_percent").loc[cutoffs]
        ref = (
            baselines[baselines.source == source]
            .set_index("control")
            .loc[["raw fluorescence", "top-decile binary"]]
        )
        offset = (-0.08, 0.08)[source]
        for ax, values in ((gate, arm), (benchmark, ref)):
            ax.errorbar(
                np.arange(len(values)) + offset,
                values.gain,
                yerr=np.stack((values.gain - values.lo, values.hi - values.gain)),
                fmt=symbol + ("-" if ax is gate else ""),
                color=color,
                markerfacecolor=fill,
                capsize=2.2,
                elinewidth=0.9,
                lw=1.25,
            )
    gate.set_xticks(range(len(cutoffs)), [f"{q}%" for q in cutoffs])
    gate.set_xlabel("Upper fraction in training")
    gate.set_title("Grading vs. the same binary gate", loc="left")
    gate.set_ylabel("Extra hits per 96")
    gate.set_xlim(-0.4, len(cutoffs) - 0.6)
    benchmark.set_xticks([0, 1], ["Raw\nregression", "Top-decile\nbinary"])
    benchmark.set_title("Upper-fifth grading vs.", loc="left")
    benchmark.set_xlim(-0.55, 1.55)
    for ax in (gate, benchmark):
        ax.set_ylim(-8.8, 8.8)
        ax.set_yticks([-8, -4, 0, 4, 8])
        ax.axhline(0, color=GREY, lw=0.85)
        guide(ax, "y")
    direction_key(fig)
    save(fig, dest, "training-targets")


def pairing(data, dest, source=None):
    frame = pd.read_csv(data / "grade_permutation.csv")
    frame = frame[frame.shuffle_scope == "all positive cells"]
    comparisons = [
        "shuffled_minus_binary",
        "observed_minus_shuffled",
        "observed_minus_binary",
    ]
    panels = (20, 1) if source is None else (None,)
    fig, axes = plt.subplots(
        1, len(panels), figsize=(WIDTH, 2.22), sharex=True, sharey=True, squeeze=False
    )
    fig.subplots_adjust(left=0.25, right=0.98, bottom=0.23, top=0.75, wspace=0.15)
    for ax, percent in zip(axes[0], panels, strict=True):
        for index, (_, _, color, symbol, fill) in enumerate(TRANSFERS):
            side = index if source is None else source
            gate = percent if source is None else (20, 1)[index]
            arm = frame[(frame.source == side) & (frame.upper_percent == gate)]
            arm = arm.set_index("comparison").loc[comparisons]
            gain = arm.hits_per_96
            ax.errorbar(
                gain,
                np.array([2, 1, 0]) + (0.12, -0.12)[index],
                xerr=np.stack((gain - arm.lo, arm.hi - gain)),
                fmt=symbol,
                color=color,
                markerfacecolor=fill,
                capsize=2.2,
                elinewidth=1.0,
                label=f"Upper {gate}%",
            )
        if percent is not None:
            ax.set_title(f"Upper {percent}% in training", loc="left")
        ax.set_ylim(-0.52, 2.52)
        ax.set_xlim(-8.3, 12.7)
        ax.set_xticks([-8, -4, 0, 4, 8, 12])
        ax.axvline(0, color=GREY, lw=0.85)
        guide(ax, "x")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0, 0].set_yticks(
        [2, 1, 0], ["Shuffled − binary", "Paired − shuffled", "Paired − binary"]
    )
    fig.text(0.62, 0.022, "Change in hits per 96", ha="center")
    if source is None:
        direction_key(fig)
    else:
        legend(fig, *axes[0, 0].get_legend_handles_labels())
    save(fig, dest, "pairing")


def markers(data, dest):
    frame = pd.read_csv(data / "markers.csv")
    order = ["CD3", "CD14", "CD16", "CD19", "CD45", "CD56", "CD123", "HLA-DR"]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.85))
    fig.subplots_adjust(left=0.139, right=0.987, top=0.84, bottom=0.185)
    levels = np.arange(len(order))[::-1]
    for source, _, color, symbol, fill in TRANSFERS:
        arm = frame.loc[frame.source == source].set_index("marker").loc[order]
        x = arm.change.to_numpy()
        err = np.stack((x - arm.lo.to_numpy(), arm.hi.to_numpy() - x))
        ax.errorbar(
            x,
            levels + (0.145, -0.145)[source],
            xerr=err,
            fmt=symbol,
            color=color,
            markerfacecolor=fill,
            capsize=2.25,
            elinewidth=1.05,
            zorder=3,
        )
    ax.set_yticks(levels, order)
    ax.set_ylim(-0.65, len(order) - 0.35)
    ax.set_xlim(-13, 46.5)
    ax.set_xticks([-10, 0, 10, 20, 30, 40])
    ax.set_xlabel("Gain at 20% minus gain at 1% (hits per 96)")
    ax.spines["left"].set_visible(False)
    guide(ax, "x")
    ax.tick_params(axis="y", length=0)
    ax.axvline(0, color=GREY, lw=0.85)
    direction_key(fig)
    save(fig, dest, "markers")


def gate_transfer(data, dest):
    optical = pd.read_csv(data / "gate_transfer" / "curves.csv")
    panels = (
        ("BSCCM, A to B", optical[optical.source == 0]),
        ("BSCCM, B to A", optical[optical.source == 1]),
    )
    cutoffs = [20, 10, 5, 3, 2, 1]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.06), sharey=True)
    fig.subplots_adjust(left=0.127, right=0.982, bottom=0.25, top=0.738, wspace=0.19)
    for ax, (title, frame) in zip(axes, panels, strict=True):
        curve = frame.set_index("upper_percent").loc[cutoffs]
        ax.axhline(0, color=GREY, lw=0.8)
        ax.plot(
            range(len(cutoffs)),
            curve.source_gain_pp,
            "s--",
            color=GREY,
            mfc="white",
            lw=1.15,
            label="Source validation",
        )
        ax.plot(
            range(len(cutoffs)),
            curve.held_gain_pp,
            "o-",
            color=TEAL,
            lw=1.45,
            label="Held screen",
        )
        ax.set_title(title, loc="left")
        ax.set_xticks(range(len(cutoffs)), cutoffs)
        ax.set_xlim(-0.27, len(cutoffs) - 0.73)
        guide(ax, "y")
    axes[0].set_ylim(-8.2, 8.2)
    axes[0].set_yticks([-8, -4, 0, 4, 8])
    axes[0].set_ylabel("Gain in precision\n(percentage points)")
    fig.text(0.55, 0.04, "Upper fraction of training cells (%)", ha="center")
    legend(fig, *axes[0].get_legend_handles_labels())
    save(fig, dest, "gate-transfer")


def training_size(data_dir, dest):
    data = pd.read_csv(data_dir / "training_size.csv", dtype={"training_fields": str})
    sizes = ["64", "256", "1024", "all"]
    fig, ax = plt.subplots(figsize=(6.55, 3.55))
    x = np.arange(len(sizes))
    ax.axhline(0, color="#5E646A", lw=0.85)
    for source, (dx, color, symbol) in enumerate(
        ((-0.045, "#126671", "o"), (0.045, "#A55432", "s"))
    ):
        v = data[data.source == source].set_index("training_fields").loc[sizes]
        errors = np.stack((v.change - v.lo, v.hi - v.change))
        ax.errorbar(
            x + dx,
            v.change,
            yerr=errors,
            fmt=symbol + "-",
            color=color,
            elinewidth=1,
            capsize=3,
            label=("Train on A, screen B", "Train on B, screen A")[source],
        )
    ax.set_xticks(x, ["64", "256", "1,024", "All fields"])
    ax.set_xlim(-0.24, 3.24)
    ax.set_ylabel(
        "Gain from retaining intensity\nat 20% minus the gain at 1% (hits per 96)"
    )
    ax.set_xlabel("Labeled source fields per marker")
    ax.grid(axis="y", color="#E4E5E6", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    fig.subplots_adjust(left=0.145, right=0.975, top=0.82, bottom=0.21)
    save(fig, dest, "training-size", bbox_inches="tight", pad_inches=0.12)


def objective_families(tables, dest):
    data = pd.read_csv(tables / "objective_families/listwise_yields.csv")
    fields = [16, 64, 256, 1024, -1]
    styles = [
        ("raw", "Ordinary regression", INK, "D", "-"),
        ("classify10", "Hit classification", "#526995", "s", "--"),
        ("RankNet", "Pairwise RankNet", RUST, "^", "-."),
        ("ListNet", "Listwise ListNet", TEAL, "o", "-"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 3.30), sharey=True, sharex=True)
    fig.subplots_adjust(
        left=0.092, right=0.985, top=0.79, bottom=0.145, hspace=0.48, wspace=0.17
    )
    for row, components in enumerate((8, 128)):
        for source, direction in enumerate(("A to B", "B to A")):
            ax = axes[row, source]
            frame = data[(data.components == components) & (data.source == source)]
            yields = frame.pivot(index="fields", columns="method", values="hits").loc[
                fields
            ]
            for method, label, color, symbol, line in styles:
                ax.plot(
                    range(5),
                    yields[method],
                    marker=symbol,
                    color=color,
                    linestyle=line,
                    label=label,
                    markersize=3.5,
                    lw=1.3,
                    markerfacecolor=color if method in ("ListNet", "raw") else "white",
                )
            ax.set_title(f"{direction}, {components} features", loc="left")
            ax.set_xticks(range(5), ["16", "64", "256", "1,024", "All"])
            ax.set_yticks((20, 30, 40, 50, 60))
            ax.set_ylim(19, 63)
            guide(ax, "y")
    fig.text(
        0.019, 0.46, "Hits per 96 selections", rotation=90, ha="center", va="center"
    )
    fig.text(0.55, 0.025, "Labeled source fields per marker", ha="center")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.54, 1.005),
        ncol=2,
        frameon=False,
        columnspacing=1.6,
        handlelength=2.1,
    )
    save(fig, dest, "objective-families")


def screening_gap(tables, dest, source=1):
    """Compare feature counts at a fixed full-label budget and fixed list size."""
    directory = tables / "feature_crossover"
    table = pd.read_csv(directory / "yields.csv")
    values = table[table.source == source].pivot(
        index="components", columns="method", values="hits"
    )
    rankers = pd.read_csv(directory / "rank_losses.csv")
    gains = rankers[rankers.source == source].pivot(
        index="components", columns="ranker", values="ranker_minus_raw"
    )
    x = np.log2(values.index.to_numpy())
    fig, (level, gap) = plt.subplots(1, 2, figsize=(WIDTH, 2.45))
    fig.subplots_adjust(left=0.083, right=0.984, top=0.71, bottom=0.23, wspace=0.29)
    groups = [
        (
            level,
            values,
            [
                ("raw", "Regression", INK, "D", "-"),
                ("classify10", "Classification", "#526995", "s", "--"),
                ("RankNet", "RankNet", RUST, "^", "-."),
                ("ListNet", "ListNet", TEAL, "o", "-"),
            ],
        ),
        (
            gap,
            gains,
            [
                ("ListNet", "ListNet", TEAL, "o", "-"),
                ("ListMLE20", "ListMLE 20%", "#765c86", "D", "--"),
                ("RankNet20", "RankNet 20%", RUST, "^", "-."),
                ("RankSVM20", "RankSVM 20%", "#526995", "s", ":"),
            ],
        ),
    ]
    for ax, frame, styles in groups:
        for method, label, color, marker, line in styles:
            ax.plot(
                x,
                frame.loc[values.index, method],
                marker=marker,
                color=color,
                linestyle=line,
                label=label,
                markersize=3.2,
                lw=1.25,
                markerfacecolor=color if method in ("raw", "ListNet") else "white",
            )
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.13),
            ncol=2,
            fontsize=6.9,
            handlelength=1.35,
            columnspacing=0.8,
            handletextpad=0.4,
        )
        ax.set_xticks(x, values.index)
        ax.tick_params(axis="x", labelsize=7)
        ax.set_xlim(x[0] - 0.15, x[-1] + 0.14)
        guide(ax, "y")
    level.set_ylabel("Hits per 96")
    direction = ("A to B", "B to A")[source]
    level.set_title(f"{direction}, all labeled fields", loc="left")
    level.set_ylim(18, max(60, values.max().max() + 1))
    level.set_yticks([20, 30, 40, 50, 60])
    gap.axhline(0, color=GREY, lw=0.85, linestyle="--")
    displayed = gains[["ListNet", "ListMLE20", "RankNet20", "RankSVM20"]]
    gap.set_ylim(
        min(-5.2, displayed.min().min() - 0.4), max(13.8, displayed.max().max() + 0.4)
    )
    gap.set_yticks([-4, 0, 4, 8, 12])
    gap.set_title("Extra hits over regression", loc="left")
    fig.text(0.54, 0.025, "Image components (log scale)", ha="center")
    save(fig, dest, "screening-gap")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("tables", nargs="?", type=Path, default=root / "data")
    parser.add_argument("figures", nargs="?", type=Path)
    parser.add_argument(
        "--source",
        choices=("A", "B"),
        help="Plot the four report figures for one training isolation",
    )
    args = parser.parse_args()
    if args.figures is None:
        args.figures = root / "figures"
        if args.source is not None:
            args.figures /= "paper" if args.source == "B" else "source-A"
    args.figures.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 1.9,
            "lines.markersize": 4.8,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "savefig.dpi": 200,
        }
    ):
        if args.source is None:
            training_size(args.tables, args.figures)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.titleweight": "semibold",
            "axes.titlepad": 4,
            "axes.labelsize": 8,
            "axes.labelpad": 4,
            "axes.edgecolor": "#879197",
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "axes.labelcolor": INK,
            "lines.linewidth": 1.65,
            "lines.markersize": 3.8,
            "lines.markeredgewidth": 0.95,
            "legend.frameon": False,
            "legend.fontsize": 7.9,
            "pdf.fonttype": 42,
        }
    )
    if args.source is not None:
        from checks.channels.plot_pairing import figure as pairing_strength
        from checks.grade_cutoff import plot as cutoff_sweep

        source = ("A", "B").index(args.source)
        screening_gap(args.tables, args.figures, source)
        cutoff_sweep(args.tables / "grade_cutoff/curves.csv", args.figures, source)
        pairing(args.tables, args.figures, source)
        pairing_strength(
            args.tables / "grade_channel/partial_pairing.csv", args.figures, source
        )
        return
    training(args.tables, args.figures)
    pairing(args.tables, args.figures)
    markers(args.tables, args.figures)
    if (args.tables / "objective_families/listwise_yields.csv").is_file():
        objective_families(args.tables, args.figures)
    gate_transfer(args.tables, args.figures)
    if (args.tables / "feature_crossover/rank_losses.csv").is_file():
        screening_gap(args.tables, args.figures)


if __name__ == "__main__":
    main()
