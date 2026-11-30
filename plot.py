"""Rebuild the study figures from the accompanying tables."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
TEAL, RUST, SLATE = "#126671", "#A55432", "#626976"
ARM = {0: "Train on A, screen B", 1: "Train on B, screen A"}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(
            FIGURES / f"{name}.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.12
        )
    plt.close(fig)


def cutoff_curve():
    curve = pd.read_csv(DATA / "cutoff_curve.csv")
    cutoffs = sorted(curve.upper_percent.unique(), reverse=True)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.58), sharey=True)
    for source, ax in enumerate(axes):
        data = curve[curve.source == source].set_index("upper_percent").loc[cutoffs]
        ax.plot(
            cutoffs,
            data.quantitative_hits,
            color=TEAL,
            marker="o",
            label="Log intensity above cutoff",
        )
        ax.plot(
            cutoffs,
            data.binary_hits,
            color=RUST,
            marker="s",
            label="Binary above / below cutoff",
        )
        ax.axhline(
            data.raw_hits.iloc[0],
            lw=1.2,
            ls="--",
            color=SLATE,
            label="Raw fluorescence regression",
        )
        ax.set_xscale("log")
        ax.set_xlim(24, 0.84)
        ax.set_xticks(cutoffs, [f"{q}%" for q in cutoffs])
        ax.tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
        ax.set_title(ARM[source], loc="left", fontweight="bold", fontsize=11)
        ax.set_xlabel("Upper fraction used to define the training label")
        ax.grid(axis="y", color="#DEDFE1", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("High-expression cells per 96 selected")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        fontsize=8.2,
        columnspacing=1.4,
    )
    fig.subplots_adjust(left=0.089, right=0.989, top=0.81, bottom=0.23, wspace=0.14)
    fig.text(
        0.089,
        0.043,
        "A hit is always in the measured top tenth. Points average eight markers and 40 draws of 64 labeled fields.",
        fontsize=8,
        color="#414853",
    )
    save(fig, "training-targets")


def marker_effects():
    markers = pd.read_csv(DATA / "markers.csv")
    order = ["CD3", "CD14", "CD16", "CD19", "CD45", "CD56", "CD123", "HLA-DR"]
    fig, ax = plt.subplots(figsize=(7.45, 4.15))
    pos = np.arange(len(order))[::-1]
    ax.axvline(0, color="#535B64", lw=1.1)
    for source, (offset, color, shape) in enumerate(
        ((0.13, TEAL, "o"), (-0.13, RUST, "s"))
    ):
        d = markers[markers.source == source].set_index("marker").loc[order]
        errors = np.stack((d.change - d.lo, d.hi - d.change))
        ax.errorbar(
            d.change,
            pos + offset,
            xerr=errors,
            fmt=shape,
            ms=4.2,
            color=color,
            capsize=2,
            elinewidth=1.25,
            label=ARM[source],
        )
    ax.set_yticks(pos, order)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#E4E5E6", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel(
        "Gain from retaining intensity at 20% minus the gain at 1% (hits per 96)"
    )
    ax.legend(loc="lower right", fontsize=8.5)
    fig.subplots_adjust(left=0.115, right=0.98, top=0.98, bottom=0.22)
    fig.text(
        0.08,
        0.025,
        "Above zero, retaining intensity helps more at 20% than at 1%. Intervals jointly cover all 16 estimates.",
        fontsize=8,
        color="#414853",
    )
    save(fig, "markers")


def training_size():
    data = pd.read_csv(DATA / "training_size.csv", dtype={"training_fields": str})
    sizes = ["64", "256", "1024", "all"]
    fig, ax = plt.subplots(figsize=(6.55, 3.55))
    x = np.arange(len(sizes))
    ax.axhline(0, color="#5E646A", lw=0.85)
    for source, (dx, color, symbol) in enumerate(
        ((-0.045, TEAL, "o"), (0.045, RUST, "s"))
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
            label=ARM[source],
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
    save(fig, "training-size")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 1.9,
            "lines.markersize": 4.8,
            "legend.frameon": False,
            "pdf.fonttype": 42,
        }
    )
    cutoff_curve()
    marker_effects()
    training_size()
