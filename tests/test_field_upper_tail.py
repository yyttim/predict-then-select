"""Check field shrinkage and source-fold penalty selection for unseen fields."""

import numpy as np
import pytest

from checks.field_upper_tail import adjust_field_means, field_ablation_slopes, field_adjusted_slope
from checks.objective_families import targets
from reproduce import PENALTIES, ridge_readouts


def test_unequal_field_sizes_and_within_field_differences():
    fields = np.repeat([2, 4, 9], [2, 3, 5])
    target = np.array([0., 1., 3., 4., 5., 0., 8., 9., 10., 11.])
    adjusted, rho = adjust_field_means(target, fields)
    groups = [target[fields == f] for f in np.unique(fields)]
    n = len(target)
    within = sum(np.sum((g - g.mean()) ** 2) for g in groups) / (n - len(groups))
    between = sum(len(g) * (g.mean() - target.mean()) ** 2 for g in groups) / 2
    effective_size = (n - sum(len(g) ** 2 for g in groups) / n) / 2
    expected_rho = (between - within) / (between + (effective_size - 1) * within)
    np.testing.assert_allclose(rho, expected_rho)
    for f, group in zip(np.unique(fields), groups):
        weight = len(group) * expected_rho / (1 + (len(group) - 1) * expected_rho)
        np.testing.assert_allclose(adjusted[fields == f], group - weight * (group.mean() - target.mean()))
        np.testing.assert_allclose(np.diff(adjusted[fields == f]), np.diff(group))
    assert adjusted[-5] < 0


def test_zero_icc_preserves_labels_and_unit_icc_removes_field_means():
    fields = np.repeat([0, 1, 2], [3, 3, 3])
    y = np.tile([0., 1., 2.], 3)
    for group in (fields, np.arange(len(y)), np.zeros(len(y), dtype=int)):
        adjusted, rho = adjust_field_means(y, group)
        np.testing.assert_array_equal(adjusted, y)
        assert rho == 0
    target = fields.astype(float)
    adjusted, rho = adjust_field_means(target, fields)
    assert rho == 1
    np.testing.assert_array_equal(adjusted, np.full(len(target), target.mean()))


def test_penalty_uses_only_fit_fields_to_define_training_offsets():
    rng = np.random.default_rng(7)
    fields = np.repeat(np.arange(15), 6)
    folds = fields % 3
    x = rng.normal(size=(len(fields), 4))
    y = np.exp(.35 * x[:, 0] + rng.normal(size=15)[fields] + rng.normal(size=len(x)))

    def path(fit):
        z = targets(y, y[fit])[0][:, 1]
        target, _ = adjust_field_means(z[fit], fields[fit])
        centered = x[fit] - x[fit].mean(0)
        normal = centered.T @ centered / fit.sum()
        rhs = centered.T @ (target - target.mean()) / fit.sum()
        slopes = np.array([np.linalg.solve(normal + p * np.eye(len(normal)), rhs) for p in PENALTIES])
        return slopes, target.mean(), z

    errors = np.zeros(len(PENALTIES))
    for f in np.unique(folds):
        fit = folds != f
        slopes, mean, z = path(fit)
        predictions = (x[~fit] - x[fit].mean(0)) @ slopes.T + mean
        errors += np.sum((predictions - z[~fit, None]) ** 2, axis=0)
    w, _, selected = field_adjusted_slope(x, y, fields, folds)
    assert selected == PENALTIES[errors.argmin()]
    np.testing.assert_allclose(w, path(np.ones(len(y), dtype=bool))[0][errors.argmin()])
    transformed, _ = adjust_field_means(targets(y, y)[0][:, 1], fields)
    _, globally_tuned = ridge_readouts(x, transformed[:, None], folds)
    assert selected != globally_tuned[0]
    with pytest.raises(ValueError, match="disjoint"):
        field_adjusted_slope(x, y, fields, np.arange(len(y)) % 3)


@pytest.mark.parametrize("full_centering", [False, True])
def test_ablation_retains_the_original_models_and_fits_raw_field_offsets(full_centering):
    rng = np.random.default_rng(71)
    fields = np.repeat(np.arange(21), 5)
    folds = fields % 3
    x = rng.normal(size=(len(fields), 7))
    y = np.exp(.25 * x[:, 3] + rng.normal(size=21)[fields] + rng.normal(size=len(x)))
    slopes = field_ablation_slopes(x, y, fields, folds, full_centering=full_centering)
    assert slopes.shape[1] == (5 if full_centering else 4)

    raw, _ = ridge_readouts(x, y[:, None], folds)
    adjusted, _, _ = field_adjusted_slope(x, y, fields, folds)
    np.testing.assert_allclose(slopes[:, 0], raw[:, 0])
    np.testing.assert_allclose(slopes[:, 3], adjusted)

    errors = np.zeros(len(PENALTIES))
    for fold in (*np.unique(folds), None):
        train = np.ones(len(x), bool) if fold is None else fold != folds
        field = fields[train]
        if full_centering:
            by_field = {f: y[train][field == f].mean() for f in np.unique(field)}
            labels = y[train] - np.array([by_field[f] for f in field]) + y[train].mean()
        else:
            labels, rho = adjust_field_means(y[train], field)
            assert rho > 0
        center = x[train].mean(0)
        design = x[train] - center
        gram = design.T @ design / len(design)
        cov = design.T @ (labels - labels.mean()) / len(design)
        weights = np.stack([np.linalg.solve(gram + p * np.eye(gram.shape[0]), cov) for p in PENALTIES])
        if fold is None:
            np.testing.assert_allclose(slopes[:, -1 if full_centering else 1], weights[errors.argmin()])
        else:
            scores = (x[~train] - center) @ weights.T + labels.mean()
            errors += np.square(scores - y[~train, None]).sum(0)
