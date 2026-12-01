import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from checks.objective_families import (
    FIELD_BUDGETS,
    METHODS,
    pointwise_slopes,
    targets,
    write_resource_comparison,
)
from checks.ranknet import PairLogistic, train_path
from checks.targets import LOGIT_GRID


def exhaustive(scores, labels):
    first, second = np.nonzero(labels[:, None] > labels[None, :])
    margin = scores[first] - scores[second]
    weight = expit(-margin)
    grad = np.bincount(second, weight, minlength=len(scores)) - np.bincount(
        first, weight, minlength=len(scores)
    )
    return np.logaddexp(0, -margin).mean(), grad / len(first)


def test_ranknet_matches_all_distinct_pairs_and_their_fitted_order():
    rng = np.random.default_rng(9973)
    x = rng.normal(size=(80, 6))
    labels = np.r_[np.zeros(40), rng.integers(1, 5, 40)]
    scores = rng.normal(size=len(labels))
    ranker = PairLogistic(labels)
    loss, grad = ranker(scores)
    direct_loss, direct_grad = exhaustive(scores, labels)
    np.testing.assert_allclose(loss, direct_loss, atol=3e-7, rtol=0)
    np.testing.assert_allclose(grad, direct_grad, atol=1e-7, rtol=0)
    assert ranker.count == np.sum(labels[:, None] > labels[None, :])
    assert PairLogistic(np.ones(10)).count == 0

    def objective(w):
        loss, grad = exhaustive(x @ w, labels)
        return loss + 0.025 * (w @ w), x.T @ grad + 0.05 * w

    w = minimize(
        objective, np.zeros(x.shape[1]), jac=True, method="BFGS", options={"gtol": 1e-9}
    ).x
    fitted = train_path(x, ranker, [0.05])[:, 0]
    np.testing.assert_allclose(fitted, w, atol=3e-5, rtol=0)
    np.testing.assert_array_equal(np.argsort(x @ fitted)[-10:], np.argsort(x @ w)[-10:])


def test_validation_targets_use_training_cutoffs():
    ref = np.arange(1.0, 101.0)
    labels = np.array([15.0, 79.0, 81.0, 91.0, 140.0])
    vals, hit = targets(labels, ref)
    np.testing.assert_array_equal(vals[:, 0], labels)
    np.testing.assert_allclose(vals[:, 1], np.maximum(np.log(labels / 81.0), 0))
    np.testing.assert_array_equal(hit, [False, False, False, True, True])


def test_classifier_matches_independently_tuned_cross_entropy():
    rng = np.random.default_rng(349)
    x = rng.normal(size=(96, 4))
    y = np.exp(0.8 * x[:, 1] + rng.normal(size=len(x)))
    folds = np.tile(np.arange(3), len(x) // 3)
    actual = pointwise_slopes(x, y, folds)[1]
    loss = np.zeros(len(LOGIT_GRID))
    for fold in range(3):
        train = folds != fold
        _, binary = targets(y, y[train])
        for j, penalty in enumerate(LOGIT_GRID):
            model = LogisticRegression(
                C=1 / (train.sum() * penalty), tol=1e-10, max_iter=2000
            )
            model.fit(x[train], binary[train])
            s = model.decision_function(x[~train])
            loss[j] += np.sum(np.logaddexp(0, s) - binary[~train] * s)
    final = LogisticRegression(
        C=1 / (len(x) * LOGIT_GRID[loss.argmin()]), tol=1e-10, max_iter=2000
    )
    final.fit(x, targets(y, y)[1])
    np.testing.assert_allclose(actual, final.coef_[0], rtol=1e-5, atol=1e-6)


def test_conventional_gain_excludes_the_graded_and_restricted_pair_targets(tmp_path):
    rng = np.random.default_rng(31)
    shared = rng.normal(size=(31, 2, 5, 2, 1))
    panel = np.repeat(shared, len(METHODS), axis=-1)
    # The raw and graded slopes change by different amounts under extra features.
    for j in range(len(FIELD_BUDGETS)):
        panel[:, :, j, 1, METHODS.index("raw")] += 3 * (j + 1)
        panel[:, :, j, 1, METHODS.index("Z20")] += 12 * (j + 1)
        panel[:, :, j, 1, METHODS.index("RankNet20")] += 30 * (j + 1)
    write_resource_comparison(panel, tmp_path)
    table = pd.read_csv(tmp_path / "microscopy_resources.csv")
    gains = table.query(
        "objective == 'standard_mean' and contrast == '128_minus_8'"
    ).set_index(["source", "fields"])
    for s in (0, 1):
        for budget in (16, 64, -1):
            j = FIELD_BUDGETS.index(budget)
            expected = shared[0, s, j, 1, 0] - shared[0, s, j, 0, 0] + j + 1
            np.testing.assert_allclose(
                gains.loc[(s, budget), "change"], expected, atol=1e-7
            )
    crossover = pd.read_csv(tmp_path / "microscopy_classifier_crossover.csv")
    delta = crossover.query(
        "source==0 and components==128 and limited_fields==16"
    ).iloc[0]
    np.testing.assert_allclose(
        delta[["limited_minus_all", "lo", "hi", "joint_lo", "joint_hi"]], -48
    )
