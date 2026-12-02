"""Plot held-list yield under partial reassignment and deterministic grade weighting."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from plot import GREY, INK, RUST, TEAL, WIDTH, guide, legend, save


def figure(table, output, source=None):
    data = pd.read_csv(table)
    if source is not None:
        data = data.loc[data.source == source]
    curves = data.groupby(["upper_percent", "rho"])[
        ["partial_minus_binary", "mean_score_minus_binary"]
    ].mean()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.45), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.098, right=0.985, bottom=0.24, top=0.77, wspace=0.13)
    for ax, cutoff in zip(axes, (20, 1)):
        arm = curves.loc[cutoff].sort_index()
        ax.plot(
            arm.index,
            arm.mean_score_minus_binary,
            "o-",
            color=TEAL,
            label="Shrink grades on the correct cells",
        )
        ax.plot(
            arm.index,
            arm.partial_minus_binary,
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
    axes[0].set_ylabel("Extra hits per 96 over binary")
    fig.text(
        0.54,
        0.035,
        "Fraction of the grade deviation retained in expectation, " + r"$\rho$",
        ha="center",
    )
    handles, labels = axes[0].get_legend_handles_labels()
    legend(fig, handles, labels)
    output.mkdir(parents=True, exist_ok=True)
    save(fig, output, "pairing-strength")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "table",
        nargs="?",
        type=Path,
        default=root / "data/grade_channel/partial_pairing.csv",
    )
    parser.add_argument("output", nargs="?", type=Path, default=root / "figures")
    args = parser.parse_args()
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.titleweight": "semibold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#879197",
            "axes.linewidth": 0.6,
            "lines.linewidth": 1.55,
            "lines.markersize": 3.7,
            "legend.frameon": False,
            "legend.fontsize": 7.6,
            "pdf.fonttype": 42,
        }
    ):
        figure(args.table, args.output)
