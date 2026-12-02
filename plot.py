"""Rebuild the four report figures from the study tables."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TEAL = "#116872"
RUST = "#A15431"
INK = "#29363B"
GRID = "#E0E4E5"
GREY = "#647077"
WIDTH = 5.50
PERCENT_PER_HIT = 100 / 96


def save(fig, dest, name):
    fig.savefig(dest / f"{name}.pdf", format="pdf", metadata={"CreationDate": None})
    fig.savefig(dest / f"{name}.png", dpi=200)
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


def screening_gap(tables, dest):
    """Compare feature counts at a fixed full-label budget and fixed list size."""
    directory = tables / "feature_crossover"
    table = pd.read_csv(directory / "yields.csv")
    values = (
        table.pivot(index="components", columns="method", values="hits")
        * PERCENT_PER_HIT
    )
    rankers = pd.read_csv(directory / "rank_losses.csv")
    gains = (
        rankers.pivot(index="components", columns="ranker", values="ranker_minus_raw")
        * PERCENT_PER_HIT
    )
    x = np.log2(values.index.to_numpy())
    fig, (level, gap) = plt.subplots(1, 2, figsize=(WIDTH, 2.45))
    fig.subplots_adjust(left=0.083, right=0.984, top=0.71, bottom=0.23, wspace=0.29)
    groups = [
        (
            level,
            values,
            [
                ("raw", "Raw-intensity MSE", INK, "D", "-"),
                ("classify10", "Logistic classifier", "#526995", "s", "--"),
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
    level.set_ylabel("Precision@96 (%)")
    level.set_title("All labeled training fields", loc="left")
    level.set_ylim(18, max(60, values.max().max() + 1))
    level.set_yticks([20, 30, 40, 50, 60])
    gap.axhline(0, color=GREY, lw=0.85, linestyle="--")
    displayed = gains[["ListNet", "ListMLE20", "RankNet20", "RankSVM20"]]
    gap.set_ylim(
        min(-5.2, displayed.min().min() - 0.4), max(13.8, displayed.max().max() + 0.4)
    )
    gap.set_yticks([-4, 0, 4, 8, 12])
    gap.set_title("Gain over raw-intensity MSE (pp)", loc="left")
    fig.text(0.54, 0.025, "Image components (log scale)", ha="center")
    save(fig, dest, "screening-gap")


def cutoff_sweep(table, dest):
    frame = pd.read_csv(table)
    arm = frame.query("fields == 64 and components == 128").sort_values("upper_percent")
    fig, ax = plt.subplots(figsize=(5.5, 2.48))
    ax.axvline(20, color="#9ba6a4", linewidth=0.8, zorder=0)
    ax.plot(
        arm.upper_percent,
        arm.graded_hits * PERCENT_PER_HIT,
        "o-",
        color="#116872",
        markersize=3.5,
        linewidth=1.8,
        label="Log-excess MSE",
    )
    ax.plot(
        arm.upper_percent,
        arm.binary_hits * PERCENT_PER_HIT,
        "s-",
        color="#ae654d",
        markerfacecolor="white",
        markersize=3.2,
        linewidth=1.2,
        label="Binary-target MSE",
    )
    ax.axhline(
        arm.raw_hits.iloc[0] * PERCENT_PER_HIT,
        color="#50585a",
        linestyle="--",
        linewidth=1.1,
        label="Raw-intensity MSE",
    )
    ax.set_xscale("log")
    ax.set_xticks([1, 5, 10, 20, 50, 100], labels=["1", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    ax.set_ylim(7, 51)
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#8e9695")
    ax.tick_params(length=3, labelsize=9)
    ax.grid(axis="y", color="#e4e8e7", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Upper fraction of training cells (%)", fontsize=9.5)
    ax.set_ylabel("Precision@96 (%)", fontsize=9.5)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8.5)
    fig.subplots_adjust(left=0.105, right=0.975, bottom=0.21, top=0.79, wspace=0.15)
    save(fig, dest, "graded-cutoff-sweep")


def pairing(tables, dest):
    frame = pd.read_csv(tables / "grade_permutation.csv")
    frame = frame[frame.shuffle_scope == "all positive cells"]
    comparisons = [
        "shuffled_minus_binary",
        "observed_minus_shuffled",
        "observed_minus_binary",
    ]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.22))
    fig.subplots_adjust(left=0.28, right=0.98, bottom=0.23, top=0.75, wspace=0.15)
    for gate, color, marker, fill, offset in [
        (20, TEAL, "o", TEAL, 0.12),
        (1, RUST, "s", "white", -0.12),
    ]:
        arm = (
            frame[frame.upper_percent == gate].set_index("comparison").loc[comparisons]
        )
        gain = arm.hits_per_96 * PERCENT_PER_HIT
        ax.errorbar(
            gain,
            np.array([2, 1, 0]) + offset,
            xerr=np.stack((arm.hits_per_96 - arm.lo, arm.hi - arm.hits_per_96))
            * PERCENT_PER_HIT,
            fmt=marker,
            color=color,
            markerfacecolor=fill,
            capsize=2.2,
            elinewidth=1.0,
            label=f"Upper {gate}%",
        )
    ax.set_ylim(-0.52, 2.52)
    ax.set_xlim(-8.6, 13.2)
    ax.set_xticks([-8, -4, 0, 4, 8, 12])
    ax.axvline(0, color=GREY, lw=0.85)
    guide(ax, "x")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_yticks(
        [2, 1, 0], ["Shuffled − membership", "Paired − shuffled", "Paired − membership"]
    )
    fig.text(0.62, 0.022, "Change in Precision@96 (percentage points)", ha="center")
    legend(fig, *ax.get_legend_handles_labels())
    save(fig, dest, "pairing")


def pairing_strength(table, output):
    data = pd.read_csv(table)
    curves = data.set_index(["upper_percent", "rho"])
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.45), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.128, right=0.985, bottom=0.24, top=0.77, wspace=0.13)
    for ax, cutoff in zip(axes, (20, 1)):
        arm = curves.loc[cutoff].sort_index()
        ax.plot(
            arm.index,
            arm.mean_score_minus_binary * PERCENT_PER_HIT,
            "o-",
            color=TEAL,
            label="Shrink grades on the correct cells",
        )
        ax.plot(
            arm.index,
            arm.partial_minus_binary * PERCENT_PER_HIT,
            "s--",
            color=RUST,
            markerfacecolor="white",
            label="Reassign some grades",
        )
        ax.axhline(0, color=GREY, lw=0.8)
        ax.set_title(f"Upper {cutoff}% in training", loc="left", color=INK)
        ax.set_xlim(-0.05, 1.05)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".50", ".75", "1"])
        ax.set_ylim(-5.6, 6.6)
        ax.set_yticks([-4, -2, 0, 2, 4, 6])
        guide(ax, "y")
    axes[0].set_ylabel("Gain in Precision@96 vs.\nbinary-target MSE (pp)")
    fig.text(
        0.54,
        0.035,
        "Fraction of the grade deviation retained in expectation, " + r"$\alpha$",
        ha="center",
    )
    handles, labels = axes[0].get_legend_handles_labels()
    legend(fig, handles, labels)
    save(fig, output, "pairing-strength")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("tables", nargs="?", type=Path, default=root / "data")
    parser.add_argument("figures", nargs="?", type=Path, default=root / "figures/paper")
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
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
    screening_gap(args.tables, args.figures)
    cutoff_sweep(args.tables / "grade_cutoff/curves.csv", args.figures)
    pairing(args.tables, args.figures)
    pairing_strength(args.tables / "grade_channel/partial_pairing.csv", args.figures)


if __name__ == "__main__":
    main()
