from pathlib import Path

import numpy as np
import pandas as pd

from checks.calibrated_bands import band_targets
from checks.label_resolution import BANDS, broad_gate, label_loss_contrasts, nested_grades
from checks.listwise_screen import graded_ridge_readout
from reproduce import PENALTIES


def test_label_and_loss_gains_are_compared_within_each_resampled_screen():
    # Each successive row applies the same block draw to all four fitted models.
    hits = np.array([[30, 33, 40, 43], [28, 35, 39, 40], [31, 34, 37, 42],
                     [32, 32, 41, 44], [29, 36, 37, 39]], dtype=float)
    label = hits[:, 2] - hits[:, 0]
    loss = hits[:, 3] - hits[:, 2]
    gains = (100 / 96) * np.column_stack((label, loss, label - loss))
    sd = gains[1:].std(axis=0, ddof=1)
    radius = np.quantile(np.abs((gains[1:] - gains[0]) / sd).max(axis=1), 0.95) * sd
    result = label_loss_contrasts(hits).set_index("contrast")
    assert list(result.index) == ["label_gain", "loss_gain", "label_gain_minus_loss_gain"]
    np.testing.assert_allclose(result.estimate_pp, gains[0])
    np.testing.assert_allclose(result.lo_pp, gains[0] - radius)
    np.testing.assert_allclose(result.hi_pp, gains[0] + radius)


def test_three_bands_split_only_the_brighter_half_and_preserve_its_readings():
    y = np.arange(1, 101, dtype=float)
    y[91] = y[90]
    labels, gate = nested_grades(y)
    previous, expected_gate = band_targets(y, 20)
    np.testing.assert_array_equal(gate, expected_gate)
    np.testing.assert_allclose(np.delete(labels, 2, axis=1), previous)
    np.testing.assert_array_equal(labels[~gate], 0)

    values = y[gate]
    ranks = np.searchsorted(np.sort(values), values, side="left")
    partition = np.maximum(0, 4 * ranks // len(ranks) - 1)
    expected = [previous[gate, -1][partition == group].mean() for group in partition]
    np.testing.assert_allclose(labels[gate, 2], expected)
    np.testing.assert_allclose(labels[gate].mean(0), 1)
    errors = np.mean((labels[gate] - labels[gate, -1:]) ** 2, axis=0)
    assert np.all(np.diff(errors) <= 1e-12)


def test_grade_penalty_recomputes_the_gate_on_fitting_rows():
    rng = np.random.default_rng(3720)
    folds = np.arange(90) % 3
    x = rng.normal(size=(90, 8))
    y = np.exp(x[:, 1] + 0.6 * folds + rng.normal(size=len(x)))
    scored = []

    def encode(readings, reference):
        scored.append(reference.copy())
        return broad_gate(readings, reference)

    w, penalty = graded_ridge_readout(x, y, folds, PENALTIES, encode)
    errors = np.zeros(len(PENALTIES))
    for fold in np.unique(folds):
        fit = folds != fold
        np.testing.assert_array_equal(scored[fold], y[fit])
        labels = broad_gate(y, y[fit])
        center, avg = x[fit].mean(0), labels[fit].mean()
        design = x[fit] - center
        system = design.T @ design / fit.sum()
        moment = design.T @ (labels[fit] - avg) / fit.sum()
        for j, p in enumerate(PENALTIES):
            slope = np.linalg.solve(system + p * np.eye(x.shape[1]), moment)
            errors[j] += np.square((x[~fit] - center) @ slope + avg - labels[~fit]).sum()
    np.testing.assert_array_equal(scored[-1], y)
    assert penalty == PENALTIES[errors.argmin()]
    centered = x - x.mean(0)
    target = broad_gate(y, y)
    np.testing.assert_allclose(
        (centered.T @ centered / len(x) + penalty * np.eye(x.shape[1])) @ w,
        centered.T @ (target - target.mean()) / len(x),
    )


def test_resolution_and_loss_tables_recover_original_anchors():
    data = Path(__file__).resolve().parents[1] / "data"
    table = pd.read_csv(data / "graded_support/label_resolution.csv",
                        dtype={"training_fields": str, "bands_above_gate": str})
    primary = table.query("training_fields == '64'").set_index("bands_above_gate")
    early = table.query("training_fields == 'all'").set_index("bands_above_gate")
    assert tuple(primary.index) == tuple(early.index) == BANDS
    assert (primary.components == 128).all() and (early.components == 8).all()
    previous = pd.read_csv(data / "graded_support/calibrated_bands.csv", dtype={"resolution":str})
    previous = previous.query("upper_percent == 20").set_index("resolution")
    np.testing.assert_allclose(primary.loc[previous.index, "hits_per_96"], previous.hits_per_96)
    benchmark = pd.read_csv(data / "feature_crossover/extended_yields.csv")
    benchmark = benchmark.query("components == 8").set_index("method").hits
    steps = pd.read_csv(data / "graded_support/label_loss.csv").set_index("method").hits_per_96
    np.testing.assert_allclose(steps.loc[["raw_mse", "four_grade_mse", "four_grade_listnet"]],
                               benchmark.loc[["raw", "ordinal_ridge", "ListNet"]])
    assert steps.binary_mse == early.at["1", "hits_per_96"]
    ordinal = pd.read_csv(data / "graded_support/ordinal_levels.csv").set_index("total_levels")
    np.testing.assert_array_equal(ordinal.index, np.arange(2, 17))
    np.testing.assert_allclose(ordinal.loc[[2, 4], "hits_per_96"], steps.loc[["binary_mse", "four_grade_mse"]])
    np.testing.assert_allclose(ordinal.precision_pct, ordinal.hits_per_96 * 100 / 96)
