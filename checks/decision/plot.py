"""Compare predictive and direct-training targets as the source label budget varies."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(frame, output, spo=None):
    plt.rcParams.update({"font.size": 8.5, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.7), sharey=True)
    styles = [
        ("quantitative20", "Graded ridge (20%)", "#12696b", "o", "-"),
        ("binary10_ridge", "Binary ridge", "#53616B", "s", "--"),
        ("ramp_topk", "Precision-at-k ramp", "#a55535", "^", "-"),
    ]
    if spo is not None:
        selected = spo.loc[
            spo.method == "spo_original", ["source", "fields", "spo_hits"]
        ]
        frame = frame.merge(
            selected, on=["source", "fields"], how="left", validate="one_to_one"
        )
        if frame.spo_hits.isna().any():
            raise ValueError("Missing SPO+ budget or transfer direction")
        styles.append(("spo_hits", "Binary SPO+", "#6d5485", "D", ":"))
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
    axes[0].set_ylabel("Hits per 96")
    axes[0].set_yticks(
        [10, 20, 30, 40, 50, 60] if spo is not None else [35, 40, 45, 50, 55, 60]
    )
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.20, top=0.73, wspace=0.18)
    fig.text(0.52, 0.035, "Labeled source fields per marker", ha="center")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=7.6)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("means", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--spo",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "data/decision_spo_budget_yields.csv",
    )
    args = cli.parse_args()
    plot(pd.read_csv(args.means), args.output, pd.read_csv(args.spo))
