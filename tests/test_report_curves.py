import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot


def test_shortlist_exchanges_recover_the_paired_yield_differences():
    directory = Path(__file__).resolve().parents[1] / "data/feature_crossover"
    swaps = pd.read_csv(directory / "shortlist_exchanges.csv")
    estimates = pd.read_csv(directory / "encoding_and_loss.csv").set_index(["components", "contrast"])
    assert not swaps.duplicated(["marker", "components", "method", "reference"]).any()
    assert (swaps.cells_exchanged.between(0, 96)).all()
    for column in ("hits_entering", "hits_leaving"):
        assert swaps[column].between(0, swaps.cells_exchanged).all()
    for (size, method, reference), group in swaps.groupby(["components", "method", "reference"]):
        assert group.marker.nunique() == 8
        contrast = f"{method}_minus_{reference}"
        observed = (group.hits_entering - group.hits_leaving).mean()
        assert observed == estimates.loc[(size, contrast), "hits"]
    assert len(swaps) == 8 * len(estimates)


def test_plot_precision_uses_the_screening_quota(tmp_path, monkeypatch):
    tables = Path(__file__).resolve().parents[1] / "data"
    rendered = {}
    monkeypatch.setattr(
        plot, "save", lambda fig, dest, name: rendered.update({name: fig})
    )
    factor = 100 / 96
    try:
        plot.screening_gap(tables, tmp_path)
        (axis,) = rendered["screening-gap"].axes
        directory = tables / "feature_crossover"
        levels = pd.read_csv(directory / "yields.csv").pivot(index="components", columns="method", values="hits")
        grades = pd.read_csv(directory / "encoding_and_loss.csv").query("contrast == 'ordinal_ridge_minus_raw'").set_index("components")
        upper = pd.read_csv(directory / "upper_tail.csv").set_index("components").hits
        expected = pd.DataFrame({"Upper-tail MSE": upper, "Raw MSE": levels.raw, "Four-grade MSE": levels.raw + grades.hits,
                                 "ListNet": levels.ListNet, "RankNet": levels.RankNet, "Logistic": levels.classify10}) * factor
        expanded = pd.read_csv(directory / "extended_yields.csv").pivot(index="components", columns="method", values="hits")
        labels = {"Z20": "Upper-tail MSE", "raw": "Raw MSE", "ordinal_ridge": "Four-grade MSE",
                  "ListNet": "ListNet", "RankNet": "RankNet", "classify10": "Logistic"}
        labels["field_upper_tail"] = "Field-adjusted (ours)"
        full_expected = expanded[list(labels)].rename(columns=labels) * factor
        pd.testing.assert_frame_equal(full_expected.loc[expected.index, expected.columns], expected, check_names=False)
        assert full_expected.index.tolist() == [8, 16, 32, 64, 96, 128, 192, 256, 384, 512, 640]
        expected = full_expected.drop(columns="Upper-tail MSE")
        curves = {line.get_label(): line for line in axis.lines}
        assert set(curves) == set(expected.columns) and len(curves) == 6
        x = np.log2(expected.index)
        for name, line in curves.items():
            np.testing.assert_allclose(line.get_xdata(), x)
            np.testing.assert_allclose(line.get_ydata(), expected[name])
        assert curves["Field-adjusted (ours)"].get_linewidth() > max(line.get_linewidth() for name, line in curves.items() if name != "Field-adjusted (ours)")
        assert axis.get_ylim() == (20, 62)
        np.testing.assert_array_equal(axis.get_yticks(), [20, 30, 40, 50, 60])
        assert [t.get_text() for t in axis.get_legend().get_texts()] == [
            "Field-adjusted (ours)", "Raw MSE", "Four-grade MSE", "ListNet", "RankNet", "Logistic"
        ]
        assert not axis.texts and not axis.child_axes

        plot.cutoff_sweep(tables / "grade_cutoff/curves.csv", tmp_path)
        axis, feature_axis = rendered["graded-cutoff-sweep"].axes
        cutoff = pd.read_csv(tables / "grade_cutoff/curves.csv")
        arm = cutoff.query("fields == 64 and components == 128").sort_values(
            "upper_percent"
        )
        for label, column in (
            ("Log-excess MSE", "graded_hits"),
            ("Binary-target MSE", "binary_hits"),
        ):
            line = next(line for line in axis.lines if line.get_label() == label)
            np.testing.assert_allclose(line.get_ydata(), factor * arm[column])

        marked = axis.lines[-1]
        chosen = arm.loc[arm.upper_percent == 20, "graded_hits"].item()
        np.testing.assert_allclose(marked.get_xdata(), [20])
        np.testing.assert_allclose(marked.get_ydata(), [factor * chosen])
        assert [t.get_text() for t in axis.texts] == ["20% gate"]

        width_effects = pd.read_csv(tables / "feature_crossover/gate_by_features.csv")
        for bars, gate in zip(feature_axis.containers, (20, 1), strict=True):
            points, _, (intervals,) = bars.lines
            np.testing.assert_allclose(points.get_xdata(orig=False), np.log2(width_effects.components))
            np.testing.assert_allclose(points.get_ydata(orig=False), width_effects[f"gain{gate}_pp"])
            bounds = width_effects[[f"gain{gate}_lo_pp", f"gain{gate}_hi_pp"]]
            np.testing.assert_allclose(np.asarray(intervals.get_segments())[:, :, 1], bounds)

        plot.pairing(tables, tmp_path)
        (axis,) = rendered["pairing"].axes
        estimates = pd.read_csv(tables / "grade_permutation.csv")
        order = [
            "shuffled_minus_binary",
            "observed_minus_shuffled",
            "observed_minus_binary",
        ]
        for bars, gate in zip(axis.containers, (20, 1), strict=True):
            arm = estimates.query(
                "upper_percent == @gate and shuffle_scope == 'all positive cells'"
            )
            arm = arm.set_index("comparison").loc[order]
            markers, _, (errors,) = bars.lines
            np.testing.assert_allclose(
                markers.get_xdata().astype(float), factor * arm.hits_per_96
            )
            endpoints = np.asarray(errors.get_segments())[:, :, 0]
            np.testing.assert_allclose(endpoints, factor * arm[["lo", "hi"]])
    finally:
        for figure in rendered.values():
            plt.close(figure)


def test_band_resolution_figure_matches_training_labels_and_held_results(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    rendered = {}
    monkeypatch.setattr(plot, "save", lambda fig, dest, name: rendered.update({name: fig}))
    plot.grade_resolution(root / "data", tmp_path)
    fig = rendered["grade-resolution"]
    try:
        labels, gains = fig.axes
        with np.load(root / "notebooks/cd3_screen.npz") as cells:
            y = np.sort(cells["train_y"].astype(float))
        members = y[y >= y[-int(np.ceil(0.20 * len(y)))]]
        ratio = members / members[0]
        excess = np.log(ratio)
        excess /= excess.mean()
        bins = 4 * np.searchsorted(members, members, side="left") // len(members)
        means = np.bincount(bins, weights=excess) / np.bincount(bins)
        curves = {line.get_label(): line for line in labels.lines}
        np.testing.assert_allclose(curves["Exact reading"].get_xdata(), np.r_[0.5, ratio])
        np.testing.assert_allclose(curves["Exact reading"].get_ydata(), np.r_[0.0, excess])
        np.testing.assert_allclose(curves["Four bands"].get_ydata(), np.r_[0.0, means[bins]])
        assert curves["Four bands"].get_drawstyle() == "steps-post"

        data = pd.read_csv(root / "data/graded_support/calibrated_bands.csv")
        for bars, gate in zip(gains.containers, [20, 1], strict=True):
            arm = data.loc[data.upper_percent == gate].set_index("resolution")
            arm = arm.loc[["1", "2", "4", "8", "16", "exact"]]
            points, _, (intervals,) = bars.lines
            expected = arm.hits_per_96 - arm.at["1", "hits_per_96"]
            np.testing.assert_allclose(points.get_ydata(), expected, atol=1e-8)
            np.testing.assert_allclose(
                np.asarray(intervals.get_segments())[:, :, 1],
                arm[["lo_hits", "hi_hits"]],
            )
    finally:
        plt.close(fig)


def test_plot_command_writes_all_paper_figures(tmp_path, monkeypatch):
    tables = Path(__file__).resolve().parents[1] / "data"
    monkeypatch.setattr(sys, "argv", ["plot.py", str(tables), str(tmp_path)])
    plot.main()
    figures = {"screening-gap", "graded-cutoff-sweep", "pairing", "grade-resolution",
               "field-benchmark", "field-ablation"}
    assert {path.name for path in tmp_path.iterdir()} == {
        f"{figure}.{ext}" for figure in figures for ext in ("pdf", "png")
    }

def test_field_benchmark_and_ablation_are_distinct_figures(tmp_path, monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "data/field_adjustment"
    charts = {}
    monkeypatch.setattr(plot, "save", lambda fig, dest, name: charts.update({name: fig}))
    try:
        plot.field_benchmark(directory, tmp_path)
        plot.field_ablation(directory, tmp_path)

        reference = pd.read_csv(directory / "contrasts.csv").query("panel == 'objective'").set_index("baseline")
        axis = charts["field-benchmark"].axes[0]
        np.testing.assert_array_equal([t.get_text() for t in axis.get_yticklabels()],
                                      ["Field-adjusted upper-tail", "Four-grade MSE", "ListNet", "Raw MSE",
                                       "Logistic", "RankNet"])
        baseline = reference.loc[["ordinal_ridge", "ListNet", "raw", "classify10", "RankNet"], "baseline_hits"]
        np.testing.assert_allclose([line.get_xdata()[0] for line in axis.lines],
                                   [reference.at["raw", "adjusted_hits"], *baseline])

        controls = pd.read_csv(directory / "controls.csv").query("draw_set == 'original'").set_index(
            ["method", "comparator"]
        )
        raw = controls.loc[("raw_adjusted", "raw")]
        upper = controls.loc[("adjusted", "upper_tail")]
        axis = charts["field-ablation"].axes[0]
        assert [t.get_text() for t in axis.get_xticklabels()] == ["Raw fluorescence", "Upper-tail log excess"]
        before, after = axis.lines
        np.testing.assert_allclose(before.get_ydata(), [raw.comparator_hits, upper.comparator_hits])
        np.testing.assert_allclose(after.get_ydata(), [raw.method_hits, upper.method_hits])
    finally:
        for fig in charts.values():
            plt.close(fig)
