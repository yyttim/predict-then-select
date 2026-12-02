import numpy as np

from checks.orientation.field_bootstrap import bootstrap_targets, field_grams, targets


def test_bootstrap_targets_use_resampled_cells_for_all_cutoffs():
    y = np.array([1., 2., 2., 3., 6., 9., 16., 23., 30., 80.])
    counts = np.array([3, 2, 3, 0, 1, 2, 0, 1, 4, 0])
    np.testing.assert_allclose(bootstrap_targets(y, counts), targets(y, np.repeat(y, counts)))


def test_field_grams_only_count_eligible_cells_and_each_view_once():
    views = [np.arange(15.).reshape(5, 3), np.arange(15., 30.).reshape(5, 3)]
    fields = np.array([8, 2, 8, 2, 16])
    eligible = np.array([True, True, False, True, False])
    gram, index = field_grams(views, fields, eligible)
    np.testing.assert_array_equal(index, [1, 0, -1, 0, -1])
    for j in range(2):
        stacked = np.vstack([view[index == j] for view in views])
        np.testing.assert_allclose(gram[j], stacked.T @ stacked / len(views))
