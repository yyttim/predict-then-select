import numpy as np

from checks.objective_families import targets
from checks.orientation.screen import fit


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
