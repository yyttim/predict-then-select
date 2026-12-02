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
    """Compare every readout with raw-intensity MSE on the same cells at each width."""
    directory = tables / "feature_crossover"
    rankers = pd.read_csv(directory / "rank_losses.csv")
    gains = rankers.pivot(index="components", columns="ranker", values="ranker_minus_raw")

    levels = pd.read_csv(directory / "yields.csv").pivot(
        index="components", columns="method", values="hits"
    )
    effects = pd.read_csv(directory / "encoding_and_loss.csv")
    grade_effect = effects[effects.contrast == "ordinal_ridge_minus_raw"].set_index("components")
    gains["Four-grade MSE"] = grade_effect.hits
    gains["Logistic classifier"] = levels.classify10 - levels.raw
    gains *= PERCENT_PER_HIT

    x = np.log2(gains.index.to_numpy())
    fig, ax = plt.subplots(figsize=(WIDTH, 3.12))
    fig.subplots_adjust(left=0.136, right=0.974, top=0.77, bottom=0.16)
    families = [
        ("RankNet", RUST, "^", 4.4),
        ("RankSVM", "#526995", "s", 3.1),
        ("ListMLE", "#765c86", "D", 3.7),
    ]
    legend_groups = []
    for suffix, title, style, anchor in [
        ("", "Full order", "--", 0.12),
        ("20", "Upper-fifth order", "-", 0.39),
    ]:
        handles = []
        for name, color, marker, size in families:
            line, = ax.plot(
                x, gains[name + suffix], label=name, color=color, linestyle=style,
                marker=marker, markersize=size, lw=1.15,
                markerfacecolor=color if suffix else "none",
            )
            handles.append(line)
        legend_groups.append((title, handles, anchor))

    handles = []
    for name, label, color, marker, style in [
        ("ListNet", "ListNet (four grades)", TEAL, "o", "-"),
        ("Four-grade MSE", "Four-grade MSE", INK, "P", "-"),
        ("Logistic classifier", "Logistic classifier", "#727B7F", "x", ":"),
    ]:
        line, = ax.plot(
            x, gains[name], label=label, color=color, linestyle=style,
            marker=marker, markersize=3.4, lw=1.4,
        )
        handles.append(line)
    legend_groups.append(("Graded or binary labels", handles, 0.68))
    for title, handles, anchor in legend_groups:
        fig.legend(
            handles=handles, title=title, loc="upper left", alignment="left",
            bbox_to_anchor=(anchor, 0.99), borderaxespad=0, labelspacing=0.19,
            title_fontsize=8.1, fontsize=7.5, handlelength=1.9, handletextpad=0.55,
        )

    guide(ax, "y")
    ax.axhline(0, color=GREY, lw=0.9, zorder=1, label="Raw-intensity MSE")
    ax.annotate("Raw-intensity MSE", (x[0] + 0.08, 0), xytext=(0, 3),
                textcoords="offset points", fontsize=7.1, color=GREY)
    ax.set_xticks(x, gains.index)
    ax.set_xlim(x[0] - 0.12, x[-1] + 0.12)
    ax.set_ylim(min(-11.5, gains.min().min() - 1), max(13.5, gains.max().max() + 1))
    ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=7, steps=[1, 2, 4, 8, 10]))
    ax.set_xlabel("Image components (log scale)")
    ax.set_ylabel("Precision@96 gain over\nraw-intensity MSE (pp)")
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
