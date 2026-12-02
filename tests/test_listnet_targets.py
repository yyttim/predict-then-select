import numpy as np
from scipy.special import softmax

from checks.listnet_targets import TEACHERS, bounded_excess, targets


def test_teacher_mass_uses_only_fitting_labels_and_handles_ties():
    source = np.array([1.0, 2, 2, 3, 4, 5, 6, 6, 6, 10])
    readings = np.r_[source, 0.25, 1000.0]
    train = np.arange(len(readings)) < len(source)
    z, beta, upper = targets(readings, train)
    z_source, beta_source, _ = targets(source, np.ones(len(source), bool))
    np.testing.assert_array_equal(z[train], z_source)
    np.testing.assert_array_equal(beta, beta_source)
    np.testing.assert_array_equal(upper, source >= 6)
    pct = TEACHERS.index("percentile")
    np.testing.assert_allclose(z[~train, pct], [0, 3])
    np.testing.assert_allclose(z[1:3, pct], [0.6, 0.6])
    mass = softmax(z[train, : len(TEACHERS)], axis=0)[upper].sum(axis=0)
    for name in ("percentile_mass", "standard_log_mass"):
        np.testing.assert_allclose(
            mass[TEACHERS.index(name)], mass[TEACHERS.index("grade")], atol=1e-12
        )
    np.testing.assert_allclose(
        z[:, TEACHERS.index("bounded_excess")], 3 * bounded_excess(readings, source)
    )
    np.testing.assert_array_equal(bounded_excess(source, source)[source <= 6], 0)


def test_constant_training_measurements_give_no_conditional_excess():
    y = np.array([2.0, 2, 2, 2, 1, 3])
    fit = np.array([True, True, True, True, False, False])
    encoded, temperatures, high = targets(y, fit)
    assert high.all() and np.isfinite(encoded).all()
    np.testing.assert_array_equal(temperatures, np.ones(len(TEACHERS)))
    np.testing.assert_array_equal(encoded[:, TEACHERS.index("bounded_excess")], 0)
