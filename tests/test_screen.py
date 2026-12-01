from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

import reproduce
from checks.targets import logistic_path
from reproduce import family_bounds, fluorescence_targets, marker_panels, ridge_readouts
from verify_network import recount

ROOT = Path(__file__).resolve().parents[1]


def test_paired_six_marker_panels(tmp_path):
    markers = list("ABCDEFGH")
    wide, narrow = np.random.default_rng(835).normal(size=(2, 2, 8, 35))
    output = tmp_path / "six_marker_panels.csv"
    marker_panels(wide[:, :2], narrow[:, :2], markers[:2], tmp_path)
    assert not output.exists()
    marker_panels(wide, narrow, markers, tmp_path)
    result = pd.read_csv(output).set_index(
        ["contrast", "source", "omitted_1", "omitted_2"]
    )
    assert len(result) == 168
    pairs = list(combinations(markers, 2))
    for label, values in (
        ("gain20", wide),
        ("gain1", narrow),
        ("interaction", wide - narrow),
    ):
        columns = []
        for source in (0, 1):
            for pair in pairs:
                keep = [i for i, name in enumerate(markers) if name not in pair]
                columns.append(values[source, keep].mean(axis=0))
        replicates = np.stack(columns, axis=1)
        low, high = family_bounds(replicates)
        observed = result.loc[label].sort_index()[["hits_per_96", "lo", "hi"]]
        np.testing.assert_allclose(
            observed, np.column_stack((replicates[0], low, high))
        )


def test_gate_width_uses_paired_draws(tmp_path, monkeypatch):
    monkeypatch.setattr(reproduce, "N_BOOT", 39)
    rng = np.random.default_rng(71)
    scores = rng.normal(size=(2, 2, 40, len(reproduce.METHODS)))
    swaps = np.zeros((2, 2, len(reproduce.COMPARISONS), 3))
    reproduce.write_results(scores, swaps, ["A", "B"], tmp_path)
    observed = pd.read_csv(tmp_path / "gate_width.csv").set_index(
        ["source", "contrast"]
    )
    mean_scores = scores.mean(axis=1)
    columns, keys = [], []
    for source in (0, 1):
        results = pd.DataFrame(mean_scores[source], columns=reproduce.METHODS)
        binary = results["gate20%"] - results["gate10%"]
        graded = results["cens_log20%"] - results["cens_log10%"]
        for name, change in (
            ("binary", binary),
            ("graded", graded),
            ("graded_minus_binary", graded - binary),
        ):
            columns.append(change)
            keys.append((source, name))
    paired = np.column_stack(columns)
    lo, hi = family_bounds(paired)
    np.testing.assert_allclose(observed.loc[keys], np.column_stack((paired[0], lo, hi)))


def test_notebook_screen():
    with np.load(ROOT / "notebooks/cd3_screen.npz") as cells:
        x = cells["train_x"].astype(float)
        labels = fluorescence_targets(cells["train_y"])
        slope, _ = ridge_readouts(x, labels[:, [0, 1, 2, -2, -1]], cells["train_fold"])
        scores = cells["test_x"].astype(float) @ slope
        ids, truth = cells["test_ids"], cells["test_y"]
    high = np.zeros(len(ids), dtype=bool)
    high[np.lexsort((ids, -truth))[: (len(ids) + 9) // 10]] = True
    hits = [high[np.lexsort((ids, -v))[:96]].sum() for v in scores.T]
    np.testing.assert_array_equal(hits, [76, 60, 76, 79, 80])


def test_network_results(tmp_path):
    means, effects, cases = recount(ROOT / "data/network_shortlists.npz", out=tmp_path)
    for name in ("network_yields", "network_contrasts"):
        reproduced = pd.read_csv(tmp_path / f"{name}.csv", float_precision="round_trip")
        at_published_precision = reproduced.to_csv(
            index=False, float_format="%.8g", lineterminator="\n"
        )
        assert at_published_precision == (ROOT / "data" / f"{name}.csv").read_text()
    np.testing.assert_allclose(
        means.hits96,
        pd.read_csv(tmp_path / "network_yields.csv").query("marker == 'macro'").hits96,
    )
    expected = pd.read_csv(ROOT / "data/network_contrasts.csv").query(
        "contrast == 'interaction'"
    )
    assert len(cases) == 2560
    np.testing.assert_allclose(
        effects[["interaction", "lo", "hi"]],
        expected[["gain", "family_lo", "family_hi"]],
        rtol=0,
        atol=5e-7,
    )


def test_one_class_spatial_fold():
    # Two of the 1,920 source validation fits have a single-class training side.
    x = np.arange(18, dtype=float).reshape(6, 3)
    for y in (np.zeros(6), np.ones(6)):
        fits = logistic_path(x, y, [1, 0.01])
        for slope, bias in fits:
            np.testing.assert_array_equal(slope, np.zeros(3))
            np.testing.assert_allclose(bias, np.log((y.sum() + 0.5) / (6.5 - y.sum())))
