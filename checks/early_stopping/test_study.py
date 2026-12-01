import numpy as np
import pytest

pytest.importorskip("torch", reason="The optional CNN training check requires PyTorch")

from checks.early_stopping.study import fold_targets, validation_mask


def test_marker_cutoffs_and_scaling_only_use_fitting_cells():
    tags = np.repeat(np.arange(8), 100)
    values = np.tile(np.arange(1, 101), 8).astype(float)
    blocks = np.tile(np.arange(100) // 2, 8)
    valid = validation_mask(blocks, tags, 912)
    altered = values.copy()
    altered[valid] = 10000
    a, cuts = fold_targets(values, tags, ~valid)
    b, new_cuts = fold_targets(altered, tags, ~valid)
    np.testing.assert_array_equal(a[~valid], b[~valid])
    np.testing.assert_array_equal(cuts, new_cuts)
    assert np.all(b[valid, 1] > a[valid, 1])
    assert np.all(b[valid, 3] > a[valid, 3])
    assert not np.intersect1d(blocks[~valid], blocks[valid]).size
    assert set(tags[valid]) == set(tags[~valid]) == set(range(8))
    np.testing.assert_array_equal(valid, validation_mask(blocks, tags, 912))


def test_degenerate_inner_target_stays_finite():
    tags = np.repeat(np.arange(8), 10)
    values = np.ones(len(tags))
    valid = np.tile(np.arange(10) % 4 == 0, 8)
    values[valid] = 2
    scores, _ = fold_targets(values, tags, ~valid)
    np.testing.assert_array_equal(scores[~valid], 0)
    np.testing.assert_allclose(scores[valid, 3], np.log(2))
