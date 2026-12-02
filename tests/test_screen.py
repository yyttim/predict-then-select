from pathlib import Path

import numpy as np

from checks.targets import logistic_path
from reproduce import fluorescence_targets, ridge_readouts

ROOT = Path(__file__).resolve().parents[1]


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


def test_one_class_spatial_fold():
    # Two of the 1,920 source validation fits have a single-class training side.
    x = np.arange(18, dtype=float).reshape(6, 3)
    for y in (np.zeros(6), np.ones(6)):
        fits = logistic_path(x, y, [1, 0.01])
        for slope, bias in fits:
            np.testing.assert_array_equal(slope, np.zeros(3))
            np.testing.assert_allclose(bias, np.log((y.sum() + 0.5) / (6.5 - y.sum())))


def test_feature_bundle_validates_only_the_fitting_encoder(tmp_path):
    import hashlib
    import json
    from zipfile import ZipFile

    from reproduce import INPUTS, open_bundle, read_marker

    for batch in (0, 1):
        rows = {
            "ids": [100 + batch],
            "fluorescence": [0.3],
            "field": [0],
            "block": [0],
            "fit": [True],
            "marker": [0],
        }
        np.savez(tmp_path / f"batch{batch}_rows.npz", **rows)
        np.save(tmp_path / f"encoder1_batch{batch}.npy", [[float(batch)]])
    hashes = {
        key: hashlib.sha256((tmp_path / key).read_bytes()).hexdigest() for key in INPUTS
    }
    (tmp_path / "manifest.json").write_text(
        json.dumps({"format": 1, "markers": ["CD3"], "sha256": hashes})
    )
    pack = tmp_path / "features.zip"
    with ZipFile(pack, "w") as z:
        for name in ("manifest.json", *INPUTS):
            z.write(tmp_path / name, name)
    with open_bundle(pack) as (root, markers):
        assert markers == ["CD3"]
        x, cells = read_marker(root, 0, 0)
        np.testing.assert_array_equal(x, [[0.0]])
        np.testing.assert_array_equal(cells["ids"], [100])


def test_network_screen_reconstructs_lists_and_intervals(tmp_path):
    import pandas as pd

    from verify_network import recount

    _yields, interaction, cases = recount(
        ROOT / "data/network_shortlists.npz", out=tmp_path
    )
    assert len(cases) == 8 * 40 * 4
    assert set(cases.source) == {1}
    for name in ("network_yields", "network_contrasts"):
        result = pd.read_csv(tmp_path / f"{name}.csv")
        reference = pd.read_csv(ROOT / "data" / f"{name}.csv")
        pd.testing.assert_frame_equal(result, reference, check_exact=False, rtol=2e-7)
    assert len(interaction) == 1


def test_contraction_interval_handles_a_change_in_order():
    from checks.feature_crossover import contraction_bounds

    rng = np.random.default_rng(28)
    samples = rng.normal(size=(250, 6))
    samples[0] = [5, 3, 1, 0.5, -1, -2]
    lo, hi = contraction_bounds(samples, 2.5)
    assert np.all(lo < [4.5, 4.0]) and np.all(hi > [4.5, 4.0])
    for k, dim in enumerate((3, 4)):
        intervals = []
        for first in (-1, 1):
            alternatives = []
            for last in (-1, 1):
                x = first * samples[:, 0] + last * samples[:, dim]
                alternatives.append(
                    (x[0] - 2.5 * x[1:].std(ddof=1), x[0] + 2.5 * x[1:].std(ddof=1))
                )
            intervals.append(np.min(alternatives, axis=0))
        np.testing.assert_allclose([lo[k], hi[k]], np.max(intervals, axis=0))
