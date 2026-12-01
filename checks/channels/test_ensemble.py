import numpy as np

from checks.channels.ensemble import nested_targets, shortlist
from checks.channels.partial_pairing import partial_assignments


def test_shortlist_boundary_ties_use_cell_id():
    scores = np.array([3.0, 5.0, 3.0, 1.0, 3.0])
    ids = np.array([6, 8, 4, 1, 5])
    expected = np.lexsort((ids, -scores))[:3]
    np.testing.assert_array_equal(np.sort(shortlist(scores, ids, 3)), np.sort(expected))


def test_ensemble_scores_match_separately_fitted_assignment_scores():
    grades = np.array([0.0, 0.5, 1.0, 2.5])
    design = np.array([[2, 1], [1, 1], [-1, 2], [0, -1]], dtype=float)
    candidates = np.array([[0, 2], [-1, -1], [3, 1]], dtype=float)
    ridge = np.linalg.solve(design.T @ design + np.eye(2), design.T)
    sizes = (1, 4, 16)
    reps = 3
    means = nested_targets(grades, reps, np.random.default_rng(13), sizes)
    rng = np.random.default_rng(13)
    for r in range(reps):
        individual = partial_assignments(grades, 0.5, max(sizes), rng)
        scores = np.column_stack([candidates @ (ridge @ v) for v in individual.T])
        for m, targets in zip(sizes, means):
            expected = scores[:, :m].mean(axis=1)
            np.testing.assert_allclose(candidates @ (ridge @ targets[:, r]), expected)


def test_absolute_hit_change_cannot_exceed_replacements():
    rng = np.random.default_rng(712)
    for _ in range(30):
        n, k = 13, 4
        ids = rng.permutation(n)
        a = shortlist(rng.integers(0, 7, size=n), ids, k)
        b = shortlist(rng.integers(0, 7, size=n), ids, k)
        hits = rng.integers(0, 2, size=n)
        assert abs(hits[a].sum() - hits[b].sum()) <= len(np.setdiff1d(a, b))
