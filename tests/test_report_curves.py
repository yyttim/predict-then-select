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
        expected = pd.DataFrame({"Upper-tail MSE": upper, "MSE": levels.raw, "Four-grade MSE": levels.raw + grades.hits,
                                 "ListNet": levels.ListNet, "RankNet": levels.RankNet, "Logistic": levels.classify10}) * factor
        expanded = pd.read_csv(directory / "extended_yields.csv").pivot(index="components", columns="method", values="hits")
        labels = {"Z20": "Upper-tail MSE", "raw": "MSE", "ordinal_ridge": "Four-grade MSE",
                  "ListNet": "ListNet", "RankNet": "RankNet", "classify10": "Logistic"}
        labels["field_upper_tail"] = "Field-adjusted (ours)"
        labels["ListMLE"] = "ListMLE"
        full_expected = expanded[list(labels)].rename(columns=labels) * factor
        pd.testing.assert_frame_equal(full_expected.loc[expected.index, expected.columns], expected, check_names=False)
        assert full_expected.index.tolist() == [8, 16, 32, 64, 96, 128, 192, 256, 384, 512, 640]
        expected = full_expected.drop(columns=["Upper-tail MSE", "Four-grade MSE"])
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
            "Field-adjusted (ours)", "MSE", "ListNet", "ListMLE", "RankNet", "Logistic"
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
    figures = {"standard-width", "screening-gap", "graded-cutoff-sweep", "pairing", "grade-resolution",
               "ordinal-levels", "field-benchmark", "field-ablation", "field-ablation-width"}
    assert {path.name for path in tmp_path.iterdir()} == {
        f"{figure}.{ext}" for figure in figures for ext in ("pdf", "png")
    }

def test_quota_figures_trace_every_selected_prefix(tmp_path, monkeypatch):
    tables = Path(__file__).resolve().parents[1] / "data/field_adjustment"
    data = pd.read_csv(tables / "shortlist_curve.csv").set_index("k")
    charts = {}
    monkeypatch.setattr(plot, "save", lambda fig, dest, name: charts.update({name: fig}))
    plotted = {
        "field-benchmark": {"Field-adjusted (ours)": "field_upper_tail",
                            "MSE": "raw", "Logistic": "classify10", "ListNet": "ListNet",
                            "ListMLE": "ListMLE", "RankNet": "RankNet"},
        "field-ablation": {"Both (ours)": "field_upper_tail", "Upper-tail only": "Z20",
                           "MSE": "raw", "Field correction only": "raw_adjusted",
                           "Field correction only ($B_f=1$)": "raw_fully_centered"},
    }
    try:
        plot.field_benchmark(tables, tmp_path)
        plot.field_ablation(tables, tmp_path)
        for name, fig in charts.items():
            axis = fig.axes[0]
            reference, *curves = axis.lines
            np.testing.assert_array_equal(reference.get_xdata(), [96, 96])
            expected = plotted[name]
            assert {line.get_label() for line in curves} == set(expected)
            for line in curves:
                np.testing.assert_array_equal(line.get_xdata(), np.arange(1, 385))
                values = data[expected[line.get_label()]]
                np.testing.assert_allclose(line.get_ydata(), values)
                assert values.between(*axis.get_ylim()).all()
            assert axis.get_xscale() == "linear" and axis.get_ylim() == ((40, 60) if name == "field-ablation" else (30, 60))
    finally:
        for fig in charts.values():
            plt.close(fig)


def test_standard_width_excludes_internal_controls_and_final_model(tmp_path, monkeypatch):
    tables = Path(__file__).resolve().parents[1] / "data"
    charts = {}
    monkeypatch.setattr(plot, "save", lambda fig, dest, name: charts.update({name: fig}))
    plot.standard_width(tables, tmp_path)
    fig = charts["standard-width"]
    try:
        values = pd.read_csv(tables / "feature_crossover/extended_yields.csv").pivot(
            index="components", columns="method", values="hits"
        )
        labels = {"MSE": "raw", "Logistic": "classify10", "RankNet": "RankNet",
                  "ListNet": "ListNet", "ListMLE": "ListMLE"}
        curves = {line.get_label(): line for line in fig.axes[0].lines}
        assert set(curves) == set(labels)
        for label, method in labels.items():
            np.testing.assert_allclose(curves[label].get_ydata(), values.loc[:256, method] * 100 / 96)
    finally:
        plt.close(fig)


def test_nested_resolution_uses_the_panel_specific_exact_target(tmp_path, monkeypatch):
    tables = Path(__file__).resolve().parents[1] / "data"
    charts = {}
    monkeypatch.setattr(plot, "save", lambda fig, dest, name: charts.update({name: fig}))
    plot.nested_resolution(tables, tmp_path)
    fig = charts["grade-resolution"]
    try:
        rows = pd.read_csv(tables / "graded_support/label_resolution.csv",
                           dtype={"bands_above_gate": str}).set_index(["components", "bands_above_gate"])
        for axis, width in zip(fig.axes, (8, 128)):
            exact, bands = axis.lines
            np.testing.assert_array_equal(bands.get_xdata(), [1, 2, 3, 4, 8, 16])
            expected = rows.loc[width].loc[["1", "2", "3", "4", "8", "16"], "precision_pct"]
            np.testing.assert_allclose(bands.get_ydata(), expected)
            np.testing.assert_allclose(exact.get_ydata(), rows.loc[(width, "exact"), "precision_pct"])
    finally:
        plt.close(fig)
