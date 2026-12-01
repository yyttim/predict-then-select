import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.linear_model import Ridge

from checks.listnet import listnet_readout, relevance_levels
from checks.listwise_screen import ordinal_slope


def test_listwise_and_ordinal_fits_on_identical_source_grades():
    rng = np.random.default_rng(2481)
    x = rng.normal(size=(120, 4))
    y = np.exp(0.9 * x[:, 0] + rng.normal(size=len(x)))
    folds = np.arange(len(y)) % 3
    grid = np.array([0.005, 0.05, 0.5])
    expected_ordinal = np.zeros(len(grid))
    expected_listwise = np.zeros(len(grid))

    def independent_fit(train, penalty, labels):
        q = softmax(labels[train])
        xt = x[train]

        def objective(w):
            score = xt @ w
            return -q @ log_softmax(score) + penalty * (w @ w) / 2, xt.T @ (
                softmax(score) - q
            ) + penalty * w

        return minimize(
            objective,
            np.zeros(x.shape[1]),
            jac=True,
            method="BFGS",
            options={"gtol": 1e-9},
        ).x

    for fold in range(3):
        train = folds != fold
        labels = relevance_levels(y, y[train])
        for j, penalty in enumerate(grid):
            reg = Ridge(alpha=train.sum() * penalty).fit(x[train], labels[train])
            expected_ordinal[j] += np.square(
                reg.predict(x[~train]) - labels[~train]
            ).sum()
            w = independent_fit(train, penalty, labels)
            expected_listwise[j] -= softmax(labels[~train]) @ log_softmax(x[~train] @ w)
    labels = relevance_levels(y, y)
    assert np.all(np.bincount(labels) == [96, 12, 6, 6])
    expected_reg = (
        Ridge(alpha=len(y) * grid[expected_ordinal.argmin()]).fit(x, labels).coef_
    )
    np.testing.assert_allclose(
        ordinal_slope(x, y, folds, grid), expected_reg, atol=1e-9
    )
    w, a = listnet_readout(x, y, folds, grid)
    assert a == grid[expected_listwise.argmin()]
    np.testing.assert_allclose(
        w, independent_fit(np.ones(len(y), bool), a, labels), atol=1e-5
    )
