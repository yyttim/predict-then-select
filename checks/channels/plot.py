"""Plot the BSCCM grade-budget experiment and the two-stratum prediction."""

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


def figure(data, output, dose=None, simulation=None):
    doses = pd.read_csv(
        dose or data / "graded_support" / "thinning_curve.csv", dtype={"multiple": str}
    )
    simulated = pd.read_csv(simulation or data / "grade_channel" / "summary.csv")
    section = simulated.query("upper_fraction == .2 and n_per_type == 64").sort_values(
        "association"
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(5.5, 2.22))
    fig.subplots_adjust(left=0.10, right=0.984, top=0.84, bottom=0.24, wspace=0.43)

    order = ["1", "2", "4", "8", "all"]
    for name, title, color, style, marker in (
        ("mean_impute", "Mean fill", TEAL, "-", "o"),
        ("unbiased", "Unbiased", RUST, "--", "s"),
    ):
        selected = doses.loc[doses.arm == name].groupby("multiple").gain
        assert (selected.count() == 2).all()
        values = selected.mean().loc[order]
        left.plot(
            range(5),
            values,
            color=color,
            linestyle=style,
            marker=marker,
            markerfacecolor=color if name == "mean_impute" else "white",
            label=title,
        )
    left.set_title("A   Measured fluorescence", loc="left")
    left.set_xticks(range(5), ["1×", "2×", "4×", "8×", "All"])
    left.set_xlim(-0.18, 4.18)
    left.set_xlabel("Grades revealed")
    left.set_ylabel("Extra hits per 96")
    left.set_ylim(-8.7, 7.25)
    left.set_yticks([-8, -4, 0, 4])

    np.testing.assert_array_equal(section.association, [0, 0.25, 0.5, 0.75, 1])
    right.plot(
        section.association, 100 * section.delta_correct, color=TEAL, label="Exact"
    )
    right.plot(
        section.association,
        100 * section.simulated_delta_correct,
        color=RUST,
        linestyle="none",
        marker="o",
        markerfacecolor="white",
        markeredgewidth=1.05,
        label="Simulation",
    )
    right.set_title("B   Controlled image strata", loc="left")
    right.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".50", ".75", "1"])
    right.set_xlim(-0.04, 1.04)
    right.set_xlabel("Within-group association")
    right.set_ylabel("Gain in correct choice (pp)")
    right.set_ylim(-9.5, 10.5)
    right.set_yticks([-8, -4, 0, 4, 8])

    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E0E4E5", linewidth=0.5)
        ax.axhline(0, color="#647077", linewidth=0.75, zorder=1)
        ax.tick_params(length=2.4, width=0.55, pad=2.4)
        ax.legend(
            loc="upper left",
            handlelength=1.6,
            labelspacing=0.30,
            handletextpad=0.45,
            borderaxespad=0.32,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"CreationDate": None})
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data")
    parser.add_argument("--dose", type=Path, help="Grade-budget curve CSV")
    parser.add_argument(
        "--simulation", type=Path, help="Two-group simulation summary CSV"
    )
    parser.add_argument(
        "--output", type=Path, default=root / "figures/grade-support.pdf"
    )
    args = parser.parse_args()
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.titleweight": "semibold",
            "axes.titlepad": 5,
            "axes.labelsize": 8,
            "axes.labelpad": 3,
            "axes.edgecolor": "#879197",
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "axes.labelcolor": INK,
            "lines.linewidth": 1.55,
            "lines.markersize": 3.55,
            "lines.markeredgewidth": 0.8,
            "legend.frameon": False,
            "legend.fontsize": 7.4,
            "pdf.fonttype": 42,
        }
    ):
        figure(args.data, args.output, args.dose, args.simulation)


if __name__ == "__main__":
    main()
