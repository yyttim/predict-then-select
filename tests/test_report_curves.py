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
        labels, rank_axis = rendered["screening-gap"].axes
        assert labels.get_shared_y_axes().joined(labels, rank_axis)
        assert labels.get_shared_x_axes().joined(labels, rank_axis)
        assert labels.get_ylim() == rank_axis.get_ylim() == (20., 60.)
        assert labels.get_title(loc="left") == "Labels and loss"
        assert rank_axis.get_title(loc="left") == "Training order"
        # Ranker names repeat in the two legend groups; the line style identifies the training range.
        lines = {(line.get_label(), line.get_linestyle()): line for line in rank_axis.lines}
        rankers = pd.read_csv(tables / "feature_crossover/rank_losses.csv")
        for suffix, style in (("", "--"), ("20", "-")):
            for name in ("RankNet", "RankSVM", "ListMLE"):
                arm = rankers[rankers.ranker == name + suffix].sort_values("components")
                line = lines[name, style]
                np.testing.assert_allclose(line.get_xdata(), np.log2(arm.components))
                np.testing.assert_allclose(line.get_ydata(), factor * arm.ranker_hits)
        right_raw = lines["Raw-intensity MSE", "-"]
        lines = {(line.get_label(), line.get_linestyle()): line for line in labels.lines}
        listnet = rankers[rankers.ranker == "ListNet"].sort_values("components")
        np.testing.assert_allclose(lines["Four-grade ListNet", "-"].get_ydata(), factor * listnet.ranker_hits)
        effects = pd.read_csv(tables / "feature_crossover/encoding_and_loss.csv")
        grades = effects[effects.contrast == "ordinal_ridge_minus_raw"].sort_values("components")
        levels = pd.read_csv(tables / "feature_crossover/yields.csv").pivot(
            index="components", columns="method", values="hits"
        )
        raw_line = lines["Raw-intensity MSE", "-"]
        np.testing.assert_allclose(raw_line.get_xdata(), np.log2(levels.index))
        np.testing.assert_allclose(raw_line.get_ydata(), factor * levels.raw)
        np.testing.assert_allclose(lines["Logistic classifier", ":"].get_ydata(), factor * levels.classify10)
        np.testing.assert_allclose(lines["Four-grade MSE", "-"].get_ydata() - raw_line.get_ydata(), factor * grades.hits)
        np.testing.assert_array_equal(raw_line.get_xdata(), right_raw.get_xdata())
        np.testing.assert_array_equal(raw_line.get_ydata(), right_raw.get_ydata())
        assert len(labels.lines) == 4 and len(rank_axis.lines) == 7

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


def test_plot_command_writes_the_three_paper_figures(tmp_path, monkeypatch):
    tables = Path(__file__).resolve().parents[1] / "data"
    monkeypatch.setattr(sys, "argv", ["plot.py", str(tables), str(tmp_path)])
    plot.main()
    figures = {"screening-gap", "graded-cutoff-sweep", "pairing"}
    assert {path.name for path in tmp_path.iterdir()} == {
        f"{figure}.{ext}" for figure in figures for ext in ("pdf", "png")
    }
