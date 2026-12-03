import numpy as np
import pandas as pd

from checks.feature_extension import CONTRASTS, METHODS, WIDTHS, summarize
from reproduce import family_bounds


def test_extended_curve_and_intervals_use_paired_eight_component_reference(tmp_path):
    rng = np.random.default_rng(8192)
    counts = rng.integers(0, 97, size=(3, 100, len(WIDTHS), len(METHODS)))
    summarize(counts, tmp_path)
    panel = counts.mean(axis=0)
    levels = pd.read_csv(tmp_path / "extended_yields.csv").pivot(
        index="components", columns="method", values="hits"
    )
    np.testing.assert_allclose(levels.loc[list(WIDTHS), list(METHODS)], panel[0])
    intervals = pd.read_csv(tmp_path / "extended_contrasts.csv").set_index(["components", "contrast"])
    changes = []
    for i, width in enumerate(WIDTHS):
        if width > 128:
            for method, other in CONTRASTS:
                j, k = METHODS.index(method), METHODS.index(other)
                changes.append((panel[:, i, j] - panel[:, i, k]) -
                               (panel[:, 0, j] - panel[:, 0, k]))
    change = np.stack(changes, axis=1)
    lo, hi = family_bounds(change)
    np.testing.assert_allclose(intervals.values, np.stack([change[0], lo, hi], axis=1),
                               rtol=1e-7, atol=1e-7)
