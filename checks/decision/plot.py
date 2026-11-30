"""Plot the three learning curves from the decision comparison."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(frame, output):
    plt.rcParams.update({"font.size": 8.5, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.55), sharey=True)
    styles = (
        ("quantitative20", "Upper-20% intensity", "#12696b", "o", "-"),
        ("binary10_ridge", "Top-decile binary", "#53616B", "s", "--"),
        ("ramp_topk", "Precision-at-k ramp", "#a55535", "^", "-"),
    )
    for b, ax in enumerate(axes):
        rows = frame[frame.source == b].set_index("fields").loc[[64, 256, -1]]
        for method, name, color, marker, linestyle in styles:
            ax.plot(
                np.arange(3),
                rows[method],
                label=name,
                color=color,
                marker=marker,
                markersize=4,
                linewidth=1.45,
                linestyle=linestyle,
            )
        ax.set_title(("Train A, screen B", "Train B, screen A")[b], fontsize=9)
        ax.set_xticks([0, 1, 2], ["64", "256", "All"])
        ax.set_xlim(-0.12, 2.12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#d9dddc", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("High cells per 96")
    axes[0].set_yticks([35, 40, 45, 50, 55, 60])
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.22, top=0.76, wspace=0.15)
    fig.text(0.52, 0.035, "Labeled source fields per marker", ha="center")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=7.6)
    fig.savefig(output, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("means", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    plot(pd.read_csv(args.means), args.output)
