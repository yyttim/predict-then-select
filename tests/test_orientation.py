import numpy as np

from checks.listnet import listnet_readout
from checks.objective_families import pointwise_slopes, targets
from checks.orientation.encodings import encodings
from checks.orientation.refit_controls import bounded_excess, fit_listnet, fit_logistic
from checks.orientation.screen import fit
from reproduce import PENALTIES


def test_four_view_ridge_matches_explicit_augmentation():
    rng = np.random.default_rng(1793)
    x = rng.normal(size=(61, 7))
    views = [x, *[x + rng.normal(size=x.shape) for _ in range(3)]]
    mean = np.mean(views, axis=0)
    rows = np.sort(rng.choice(len(x), 39, replace=False))
    y = np.exp(views[0][rows, 0] + rng.normal(size=len(rows)))
    folds = np.arange(len(rows)) % 3
    penalties = np.array([0.005, 0.05, 0.5])
    original, augmented = fit(views, mean, rows, y, folds)

    def explicit(selected, evaluation):
        errors = np.zeros((len(penalties), 2))
        for fold in (0, 1, 2, None):
            inner = np.ones(len(y), bool) if fold is None else folds != fold
            design = np.concatenate([v[rows[inner]] for v in selected])
            labels, _ = targets(y, y[inner])
            responses = np.tile(labels[inner], (len(selected), 1))
            center = design.mean(0)
            avg = responses.mean(0)
            design = design - center
            gram = design.T @ design / len(design)
            rhs = design.T @ (responses - avg) / len(design)
            paths = [
                np.linalg.solve(gram + alpha * np.eye(gram.shape[0]), rhs)
                for alpha in penalties
            ]
            if fold is None:
                return np.column_stack(
                    [paths[j][:, t] for t, j in enumerate(errors.argmin(0))]
                )
            for j, weights in enumerate(paths):
                pred = (evaluation[rows[~inner]] - center) @ weights + avg
                errors[j] += np.square(pred - labels[~inner]).sum(0)

    np.testing.assert_allclose(
        original, explicit([views[0]], views[0]), atol=1e-11, rtol=1e-11
    )
    np.testing.assert_allclose(augmented, explicit(views, mean), atol=1e-11, rtol=1e-11)
    unmodified, copies = fit([x] * 4, x, rows, y, folds)
    np.testing.assert_allclose(copies, unmodified, atol=1e-12, rtol=1e-12)


def test_six_targets_use_only_the_reference_fold_for_their_gates():
    reference = np.arange(1, 101, dtype=float)
    readings = np.array([2, 81, 87, 92, 98, 1000], dtype=float)
    expected = np.column_stack(
        (
            readings,
            np.log(readings),
            [0, 1, 1, 1, 1, 1],
            [0, 1, 1, 2, 3, 3],
            np.maximum(readings - 81, 0),
            np.maximum(np.log(readings / 81), 0),
        )
    )
    np.testing.assert_allclose(encodings(readings, reference), expected)


def test_duplicate_views_reproduce_single_view_conventional_scores():
    rng = np.random.default_rng(202603)
    x = rng.normal(size=(60, 9))
    y = np.exp(x[:, 0] + rng.normal(size=len(x)))
    folds = np.arange(len(y)) % 3
    _, logistic, _ = pointwise_slopes(x, y, folds)
    listnet, _ = listnet_readout(x, y, folds, PENALTIES)
    repeated_logistic = fit_logistic([x] * 4, x, y, folds)
    repeated_listnet = fit_listnet([x] * 4, x, y, folds)[:, 0]
    np.testing.assert_allclose(
        x @ repeated_logistic, x @ logistic, rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(x @ repeated_listnet, x @ listnet, rtol=1e-5, atol=1e-6)


def test_bounded_log_excess_uses_only_positive_training_excesses():
    source = np.arange(1, 11, dtype=float)
    readings = np.array([8, 9, 10, 20], dtype=float)
    scale = np.log(10 / 9)
    expected = -np.expm1(-np.maximum(0, np.log(readings / 9)) / scale)
    np.testing.assert_allclose(bounded_excess(readings, source), expected)
    np.testing.assert_array_equal(bounded_excess(readings, np.ones(10)), 0)
