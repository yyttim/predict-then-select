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
    frame = pd.read_csv(data / "cutoff_curve.csv")
    cutoffs = [20, 10, 5, 3, 2, 1]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.32), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.092, right=0.988, bottom=0.225, top=0.755, wspace=0.125)
    for source, ax in enumerate(axes):
        arm = frame.loc[frame.source == source].set_index("upper_percent").loc[cutoffs]
        ax.plot(
            cutoffs,
            arm.quantitative_hits,
            "o-",
            color=TEAL,
            label="Quantitative target",
        )
        ax.plot(
            cutoffs,
            arm.binary_hits,
            "s-",
            color=RUST,
            mfc="white",
            label="Binary target",
        )
        ax.axhline(
            arm.raw_hits.iloc[0],
            color=GREY,
            lw=1.25,
            ls=(0, (4, 2.4)),
            label="Raw regression",
        )
        ax.set_xscale("log")
        ax.set_xlim(24.0, 0.84)
        ax.set_xticks(cutoffs, [f"{q}%" for q in cutoffs], minor=False)
        ax.tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
        ax.set_ylim(33, 49)
        ax.set_yticks([34, 38, 42, 46])
        ax.set_title(("Train A, screen B", "Train B, screen A")[source], loc="left")
        guide(ax, "y")
    axes[0].set_ylabel("High-expression cells per 96")
    fig.text(0.54, 0.022, "Upper fraction of training cells", ha="center", va="bottom")
    handles, labels = axes[0].get_legend_handles_labels()
    legend(fig, handles, labels)
    save(fig, dest, "training-targets")


def pairing(data, dest):
    frame = pd.read_csv(data / "grade_permutation.csv")
    frame = frame.loc[frame.comparison == "observed_minus_shuffled"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.26), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.125, right=0.986, bottom=0.225, top=0.755, wspace=0.14)
    scopes = [
        ("all positive cells", "Shuffle across all fields"),
        ("within training field", "Shuffle within each field"),
    ]
    for ax, (scope, label) in zip(axes, scopes):
        for source, _, color, symbol, fill in TRANSFERS:
            arm = frame.loc[(frame.source == source) & (frame.shuffle_scope == scope)]
            arm = arm.set_index("upper_percent").loc[[20, 1]]
            y = arm.hits_per_96.to_numpy()
            err = np.stack((y - arm.lo.to_numpy(), arm.hi.to_numpy() - y))
            dx = (-0.085, 0.085)[source]
            ax.errorbar(
                np.array([0.0, 1.0]) + dx,
                y,
                yerr=err,
                fmt=symbol,
                color=color,
                markerfacecolor=fill,
                capsize=3.0,
                elinewidth=1.15,
                zorder=3,
            )
        ax.set_xlim(-0.45, 1.45)
        ax.set_xticks([0.0, 1.0], ["20%", "1%"])
        ax.set_ylim(-3.7, 12.8)
        ax.set_yticks([0, 4, 8, 12])
        ax.axhline(0, color=GREY, lw=0.85)
        ax.set_title(label, loc="left")
        guide(ax, "y")
    axes[0].set_ylabel("Hits gained by correct pairing")
    fig.text(0.55, 0.023, "Upper fraction of training cells", ha="center", va="bottom")
    direction_key(fig)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("tables", nargs="?", type=Path, default=root / "data")
    parser.add_argument("figures", nargs="?", type=Path, default=root / "figures")
    args = parser.parse_args()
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
    training(args.tables, args.figures)
    pairing(args.tables, args.figures)
    markers(args.tables, args.figures)


if __name__ == "__main__":
    main()
