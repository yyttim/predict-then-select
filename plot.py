"""Rebuild the report figures from the study tables and CD3 training example."""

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


def ranking_precision_figure(precision, dpi=100):
    """Compare absolute screening precision across measured feature counts."""
    fig, ax = plt.subplots(figsize=(5.5, 3.75), dpi=dpi)
    if "Raw MSE" in precision and "MSE" not in precision:
        precision = precision.rename(columns={"Raw MSE": "MSE"})
    if "Ours" in precision and "Upper-tail MSE" not in precision:
        precision = precision.rename(columns={"Ours": "Upper-tail MSE"})
    adjusted = "Field-adjusted (ours)" in precision.columns
    fig.subplots_adjust(left=0.105, right=0.978, bottom=0.138, top=0.855 if adjusted else 0.924)
    x = np.log2(precision.index.to_numpy())
    # Draw the proposed readout last so it stays visible near the four-grade fit.
    styles = [
        ("RankNet", "#AD6541", "^", "-", 1.2, 3.4, "white"),
        ("Logistic", "#A24D89", "x", "-", 1.15, 3.8, "#A24D89"),
        ("ListNet", "#3278A5", "D", "-", 1.2, 3.1, "white"),
        ("ListMLE", "#907122", "v", "-", 1.2, 3.3, "white"),
        ("Four-grade MSE", "#94762A", "o", "--", 1.2, 3.6, "white"),
        ("MSE", "#303B3D", "s", "-", 1.35, 2.9, "#303B3D"),
        ("Upper-tail MSE", "#577F80", "v", "--", 1.35, 3.4, "white"),
        ("Field-adjusted (ours)", "#00736F", "o", "-", 2.05, 3.9, "#00736F"),
    ]
    handles = {}
    for name, color, marker, style, weight, size, fill in styles:
        if name not in precision.columns:
            continue
        line, = ax.plot(x, precision[name], color=color, marker=marker, linestyle=style,
                        linewidth=weight, markersize=size, markerfacecolor=fill,
                        markeredgewidth=0.9, label=name)
        handles[name] = line
    ax.set_xlim(x[0] - 0.13, x[-1] + 0.12)
    ax.set_ylim(20, 62)
    ax.set_xticks(x, labels=precision.index)
    ax.set_yticks([20, 30, 40, 50, 60])
    ax.set_xlabel("Number of principal components (log scale)", fontsize=8.5)
    ax.set_ylabel("Mean Precision@96 (%)", fontsize=8.5)
    ax.tick_params(labelsize=7.6, length=2.6, pad=2.7)
    ax.grid(axis="y", color="#E2E6E7", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#939EA0")
        ax.spines[spine].set_linewidth(0.65)

    order = [name for name in ("Field-adjusted (ours)", "Upper-tail MSE", "MSE", "Four-grade MSE",
                               "ListNet", "ListMLE", "RankNet", "Logistic") if name in handles]
    key = ax.legend([handles[name] for name in order], order, loc="lower center", ncol=3 if adjusted else len(order),
                    bbox_to_anchor=(0.5, 1.01), frameon=False, borderaxespad=0.12,
                    fontsize=7.55, handlelength=1.55, handletextpad=0.38, columnspacing=0.78)
    key.get_texts()[0].set_fontweight("bold")
    key.get_texts()[0].set_color(handles[order[0]].get_color())
    return fig, ax


def standard_width(tables, dest):
    """Compare standard training objectives before introducing either target change."""
    frame = pd.read_csv(tables / "feature_crossover/extended_yields.csv")
    hits = frame.pivot(index="components", columns="method", values="hits")
    names = {"raw": "MSE", "classify10": "Logistic", "RankNet": "RankNet",
             "ListNet": "ListNet", "ListMLE": "ListMLE"}
    precision = hits.loc[:256, list(names)].rename(columns=names) * PERCENT_PER_HIT
    fig, ax = ranking_precision_figure(precision)
    fig.set_size_inches(WIDTH, 2.97)
    fig.subplots_adjust(left=0.106, right=0.979, bottom=0.17, top=0.867)
    ax.set_ylim(20, 60)
    save(fig, dest, "standard-width")


def screening_gap(tables, dest):
    directory = tables / "feature_crossover"
    extension = directory / "extended_yields.csv"
    if extension.exists():
        labels = {"Z20": "Upper-tail MSE", "raw": "MSE", "ordinal_ridge": "Four-grade MSE",
                  "ListNet": "ListNet", "RankNet": "RankNet", "classify10": "Logistic"}
        hits = pd.read_csv(extension).pivot(index="components", columns="method", values="hits")
        if "field_upper_tail" in hits:
            del labels["Z20"]
            if "ListMLE" in hits:
                del labels["ordinal_ridge"]
                labels["ListMLE"] = "ListMLE"
            labels["field_upper_tail"] = "Field-adjusted (ours)"
        precision = hits[list(labels)].rename(columns=labels) * PERCENT_PER_HIT
    else:
        hits = pd.read_csv(directory / "yields.csv").pivot(index="components", columns="method", values="hits")
        grades = pd.read_csv(directory / "encoding_and_loss.csv").query("contrast == 'ordinal_ridge_minus_raw'").set_index("components")
        upper_tail = pd.read_csv(directory / "upper_tail.csv").set_index("components")["hits"]
        precision = pd.DataFrame({"Upper-tail MSE": upper_tail, "MSE": hits["raw"], "Four-grade MSE": hits["raw"] + grades["hits"],
                                  "ListNet": hits["ListNet"], "RankNet": hits["RankNet"], "Logistic": hits["classify10"]}) * PERCENT_PER_HIT
    fig, _ = ranking_precision_figure(precision)
    save(fig, dest, "screening-gap")


def cutoff_sweep(table, dest):
    """Show the gate sweep and matched grading effects at the same training budget."""
    frame = pd.read_csv(table)
    sweep = frame.query("fields == 64 and components == 128").sort_values("upper_percent")
    feature_table = table.parents[1] / "feature_crossover/gate_by_features.csv"
    effects = pd.read_csv(feature_table).sort_values("components")

    fig, (gates, widths) = plt.subplots(1, 2, figsize=(WIDTH, 2.62))
    fig.subplots_adjust(left=0.085, right=0.98, top=0.78, bottom=0.22, wspace=0.42)
    gates.axvline(20, color="#9ba6a4", linewidth=0.7, zorder=0)
    gates.plot(sweep.upper_percent, sweep.graded_hits * PERCENT_PER_HIT, "o-",
               color=TEAL, markersize=2.9, lw=1.3, label="Log-excess MSE")
    gates.plot(sweep.upper_percent, sweep.binary_hits * PERCENT_PER_HIT, "s-",
               color=RUST, markerfacecolor="white", markersize=2.6, lw=1.0,
               label="Binary-target MSE")
    gates.axhline(sweep.raw_hits.iloc[0] * PERCENT_PER_HIT, color=GREY,
                  linestyle="--", lw=0.9, label="Raw-intensity MSE")
    selected = sweep.loc[sweep.upper_percent == 20, "graded_hits"].item() * PERCENT_PER_HIT
    gates.plot(20, selected, "o", ms=6.7, mfc="none", mec=TEAL, mew=0.95, zorder=4)
    gates.annotate("20% gate", (20, selected), xytext=(13, 6.8), textcoords="offset points",
                   fontsize=6.9, fontweight="semibold", color=TEAL, ha="left", va="bottom",
                   arrowprops={"arrowstyle": "-", "color": TEAL, "lw": 0.65, "shrinkB": 3.5})
    gates.set_xscale("log")
    gates.set_xticks([1, 5, 20, 100], labels=["1", "5", "20", "100"])
    gates.minorticks_off()
    gates.set_ylim(6, 55)
    gates.set_yticks([10, 20, 30, 40, 50])
    gates.set_xlabel("Upper fraction of training cells (%)")
    gates.set_ylabel("Precision@96 (%)")
    gates.set_title("Vary the training cutoff", loc="left")
    guide(gates, "y")

    x = np.log2(effects.components)
    for gate, label, color, fmt in [(20, "Upper 20%", TEAL, "o-"), (1, "Upper 1%", RUST, "s--")]:
        mean = effects[f"gain{gate}_pp"]
        low, high = effects[f"gain{gate}_lo_pp"], effects[f"gain{gate}_hi_pp"]
        widths.errorbar(x, mean, yerr=[mean - low, high - mean], fmt=fmt,
                        color=color, markersize=3.1, lw=1.1, elinewidth=0.8,
                        capsize=2, markerfacecolor=color if gate == 20 else "white", label=label)
    widths.axhline(0, color=GREY, lw=0.75)
    widths.set_xticks(x, effects.components)
    widths.tick_params(axis="x", labelsize=6.8)
    widths.set_xlim(x.min() - 0.18, x.max() + 0.18)
    widths.set_yticks([-8, -4, 0, 4, 8])
    widths.set_xlabel("Image components (log scale)")
    widths.set_ylabel("Excess minus binary (pp)")
    widths.set_title("Vary the feature count", loc="left")
    guide(widths, "y")
    gates.legend(loc="lower left", bbox_to_anchor=(0.0, 1.16), fontsize=6.4, ncol=2,
                 labelspacing=0.1, columnspacing=0.6, handlelength=1, borderaxespad=0)
    widths.legend(loc="lower center", bbox_to_anchor=(0.5, 1.16), fontsize=6.7, ncol=2,
                  columnspacing=0.7, handlelength=1.2, borderaxespad=0)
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


def grade_resolution(tables, dest):
    """Illustrate band calibration in one source draw and measure its shortlist effect."""
    from checks.calibrated_bands import band_targets

    example = Path(__file__).resolve().parent / "notebooks/cd3_screen.npz"
    with np.load(example) as cells:
        fluorescence = cells["train_y"]
    targets, member = band_targets(fluorescence, 20, levels=(4,))
    order = np.argsort(fluorescence[member])
    ratio = fluorescence[member][order] / fluorescence[member].min()
    grouped, exact = targets[member][order].T

    results = pd.read_csv(tables / "graded_support/calibrated_bands.csv")
    levels = ["1", "2", "4", "8", "16", "exact"]
    positions = np.array([0, 1, 2, 3, 4, 5.5])
    fig, (labels, gains) = plt.subplots(1, 2, figsize=(WIDTH, 2.55))
    fig.subplots_adjust(left=0.091, right=0.982, top=0.76, bottom=0.21, wspace=0.48)

    x = np.r_[0.5, ratio]
    labels.axvline(1, color=GRID, linewidth=0.8, zorder=0)
    labels.plot(x, np.r_[0, exact], color=INK, linewidth=1.25, label="Exact reading")
    labels.step(x, np.r_[0, grouped], where="post", color=TEAL, linewidth=1.55,
                linestyle="--", label="Four bands")
    labels.set_xscale("log", base=2)
    labels.set_xticks([0.5, 1, 2, 4, 8, 16], ["0.5", "1", "2", "4", "8", "16"])
    labels.minorticks_off()
    labels.set_xlim(0.5, ratio.max() * 1.03)
    labels.set_ylim(-0.045, 2.0)
    labels.set_yticks([0, 1, 2])
    labels.set_title("CD3 training labels", loc="left")
    labels.set_xlabel("Fluorescence / cutoff (log scale)")
    labels.set_ylabel("Normalized label")
    guide(labels, "y")

    gains.axhline(0, color=GREY, linewidth=0.75)
    for gate, label, color, marker, linestyle, fill in [
        (20, "Upper 20%", TEAL, "o", "-", TEAL),
        (1, "Upper 1%", RUST, "s", "--", "none"),
    ]:
        arm = results.loc[results.upper_percent == gate].set_index("resolution").loc[levels]
        mean = arm.gain_over_one.to_numpy()
        gains.plot(positions[:-1], mean[:-1], color=color, linewidth=1.1,
                   linestyle=linestyle)
        gains.errorbar(positions, mean, yerr=[mean - arm.lo_hits, arm.hi_hits - mean],
                       fmt=marker, color=color, markerfacecolor=fill,
                       markersize=3.4, elinewidth=0.8, capsize=2, label=label)
    gains.set_title("Eight-marker screen", loc="left")
    gains.set_xticks(positions, ["1", "2", "4", "8", "16", "Exact"])
    gains.set_xlim(-0.32, 6)
    gains.set_ylim(-8.5, 8.6)
    gains.set_yticks([-8, -4, 0, 4, 8])
    gains.set_xlabel("Bands above the cutoff")
    gains.set_ylabel("Extra hits per 96")
    guide(gains, "y")
    for axis in (labels, gains):
        axis.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.14), ncol=2,
                    fontsize=7.0, columnspacing=0.8, handlelength=1.45,
                    handletextpad=0.42, borderaxespad=0)
    save(fig, dest, "grade-resolution")


def nested_resolution(tables, dest):
    """Hold the upper-fifth cutoff and binary-fit penalty fixed in each comparison."""
    table = pd.read_csv(tables / "graded_support/label_resolution.csv", dtype={"bands_above_gate": str})
    bands = [1, 2, 3, 4, 8, 16]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.42), sharey=True)
    fig.subplots_adjust(left=0.106, right=0.986, bottom=0.207, top=0.79, wspace=0.17)
    for ax, dimension, title in zip(axes, [8, 128],
                                    ["8 features, all training fields", "128 features, 64 fields per marker"]):
        scores = table.loc[table.components == dimension].set_index("bands_above_gate").precision_pct
        ax.set_xscale("log", base=2)
        ax.set_xticks(bands, labels=bands)
        ax.set_xlim(.91, 17.6)
        ax.set_ylim(32, 52)
        ax.set_yticks([35, 40, 45, 50])
        ax.set_title(title, loc="left", fontsize=8.2, pad=5)
        ref = ax.axhline(scores.at["exact"], color=GREY, linestyle=(0, (4, 2)), linewidth=1.0)
        trace, = ax.plot(bands, scores.loc[list(map(str, bands))], "-o", color=TEAL,
                         linewidth=1.7, markersize=3.3)
        ax.set_xlabel("Bands above the cutoff")
        ax.minorticks_off()
        guide(ax, "y")
    axes[0].set_ylabel("Mean Precision@96 (%)")
    fig.legend([trace, ref], ["Calibrated bands", "Exact log excess"], loc="upper center",
               ncol=2, frameon=False, borderaxespad=0.15, columnspacing=1.8, handlelength=2.1)
    save(fig, dest, "grade-resolution")


def ordinal_levels(tables, dest):
    data = pd.read_csv(tables / "graded_support/ordinal_levels.csv")
    fig, ax = plt.subplots(figsize=(WIDTH, 2.48))
    fig.subplots_adjust(left=.115, right=.98, bottom=.22, top=.94)
    ax.plot(data.total_levels, data.precision_pct, "-o", color=TEAL, lw=1.5, ms=3.2)
    ax.set(xlim=(1.7, 16.3), ylim=(30, 45), xticks=np.arange(2, 17, 2), yticks=[30, 35, 40, 45],
           xlabel="Total number of label levels", ylabel="Mean Precision@96 (%)")
    guide(ax, "y")
    save(fig, dest, "ordinal-levels")


BENCHMARK_LINES = (
    ("field_upper_tail", "Field-adjusted (ours)", "#00736F", "-", "o"),
    ("raw", "MSE", "#303B3D", "-", "s"),
    ("ListMLE", "ListMLE", "#907122", "-", "v"),
    ("ListNet", "ListNet", "#3278A5", "-", "D"),
    ("RankNet", "RankNet", "#AD6541", "-", "^"),
    ("classify10", "Logistic", "#A24D89", "-", "x"),
)
ABLATION_LINES = (
    ("field_upper_tail", "Both (ours)", "#00736F", "-", "o"),
    ("raw_adjusted", "Field correction only", "#A24D89", "-", "D"),
    ("raw_fully_centered", "Field correction only ($B_f=1$)", "#3278A5", "-", "v"),
    ("Z20", "Upper-tail only", "#B77B10", "-", "^"),
    ("raw", "MSE", "#303B3D", "-", "s"),
)


def screening_curves(precision, styles, dest, name, *, feature_width=False):
    """Plot measured widths or shortlist prefixes on a shared precision scale."""
    fig, ax = plt.subplots(figsize=(WIDTH, 2.96))
    fig.subplots_adjust(left=0.107, right=0.978, bottom=0.19, top=0.80)
    x = precision.index.to_numpy()
    if feature_width:
        ax.set_xscale("log", base=2)
        ax.set_xlim(7.4, 695)
        ax.set_xticks(x, labels=x)
        ax.set_xlabel("Number of principal components (log scale)")
        ax.set_ylim(27, 62)
        ax.set_yticks([30, 40, 50, 60])
        markers = None
    else:
        ax.set_xlim(0, x[-1] + 3)
        ax.set_xticks([1, 48, 96, 192, 288, 384])
        ax.set_xlabel("Cells selected per slide ($k$)")
        bottom = 40 if name == "field-ablation" else 30
        ax.set_ylim(bottom, 60)
        ax.set_yticks(np.arange(bottom, 61, 5))
        ax.axvline(96, color="#9DA9AA", linestyle=(0, (2, 2)), linewidth=0.75, zorder=1)
        markers = [precision.index.get_loc(96)]
    handles = {}
    for key, label, color, line, marker in reversed(styles):
        is_final = key == "field_upper_tail"
        handles[key], = ax.plot(x, precision[key], label=label, color=color,
                                linewidth=1.65 if is_final else 1.12, linestyle=line,
                                marker=marker, markevery=markers, markersize=3.8 if is_final else 3.3,
                                markerfacecolor=color if is_final or marker == "s" else "white",
                                markeredgewidth=0.85)
    ax.set_ylabel("Mean Precision@96 (%)" if feature_width else "Mean Precision@$k$ (%)")
    guide(ax, "y")
    ax.tick_params(labelsize=7.5)
    ordered = [handles[entry[0]] for entry in styles]
    key = ax.legend(handles=ordered, loc="lower center", bbox_to_anchor=(0.5, 1.03),
                    ncol=3 if len(styles) >= 5 else 2, frameon=False, fontsize=7.8,
                    handlelength=1.85, columnspacing=1.45, handletextpad=0.45,
                    borderaxespad=0.1)
    key.get_texts()[0].set_color("#00736F")
    key.get_texts()[0].set_fontweight("bold")
    save(fig, dest, name)


def field_benchmark(directory, dest):
    precision = pd.read_csv(directory / "shortlist_curve.csv").set_index("k")
    screening_curves(precision, BENCHMARK_LINES, dest, "field-benchmark")


def field_ablation(directory, dest):
    precision = pd.read_csv(directory / "shortlist_curve.csv").set_index("k")
    styles = [entry for entry in ABLATION_LINES if entry[0] in precision]
    screening_curves(precision, styles, dest, "field-ablation")


def field_ablation_width(directory, dest):
    hits = pd.read_csv(directory / "field_ablation_curve.csv").set_index("components")
    precision = hits.rename(columns={"upper_tail": "Z20", "adjusted": "field_upper_tail"}) * PERCENT_PER_HIT
    styles = [entry for entry in ABLATION_LINES if entry[0] in precision]
    screening_curves(precision, styles, dest, "field-ablation-width", feature_width=True)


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
    if (args.tables / "feature_crossover/extended_yields.csv").is_file():
        standard_width(args.tables, args.figures)
    cutoff_sweep(args.tables / "grade_cutoff/curves.csv", args.figures)
    pairing(args.tables, args.figures)
    if (args.tables / "graded_support/label_resolution.csv").is_file():
        nested_resolution(args.tables, args.figures)
    else:
        grade_resolution(args.tables, args.figures)
    if (args.tables / "graded_support/ordinal_levels.csv").is_file():
        ordinal_levels(args.tables, args.figures)
    field_dir = args.tables / "field_adjustment"
    if (field_dir / "shortlist_curve.csv").is_file():
        field_benchmark(field_dir, args.figures)
        field_ablation(field_dir, args.figures)
    width_dir = args.tables / "feature_crossover"
    if (width_dir / "field_ablation_curve.csv").is_file():
        field_ablation_width(width_dir, args.figures)


if __name__ == "__main__":
    main()
