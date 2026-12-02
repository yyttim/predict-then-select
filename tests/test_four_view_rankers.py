import numpy as np
from scipy.optimize import approx_fprime

from checks.listmle import listmle_readout
from checks.listnet import listnet_readout
from checks.orientation.rankers import fit_rankers, losses
from checks.ranknet import fit_ranknet
from checks.ranksvm import fit_ranksvm
from reproduce import PENALTIES


def test_list_losses_average_distinct_cells_in_each_orientation():
    y = np.array([2, 1, 0.7, 3, 1.0])
    ids = np.arange(len(y))
    scores = np.random.default_rng(76).normal(size=4 * len(y))
    four = losses(y, ids, y, 4)
    one = losses(y, ids, y, 1)
    for j in (4, 5, 7):
        value, grad = four[j](scores)
        view_losses = [one[j](s)[0] for s in scores.reshape(4, -1)]
        np.testing.assert_allclose(value, np.mean(view_losses))
        numerical = approx_fprime(
            scores, lambda s, objective=four[j]: objective(s)[0], 1e-7
        )
        np.testing.assert_allclose(grad, numerical, rtol=0, atol=1e-7)


def test_identical_views_recover_the_original_rankers():
    rng = np.random.default_rng(59)
    y = rng.normal(size=45)
    x = rng.normal(size=(len(y), 8))
    ids = np.arange(len(y))
    folds = ids % 3
    reference = [
        fit_ranknet(x, y, folds, upper=False),
        fit_ranknet(x, y, folds, upper=True),
        fit_ranksvm(x, y, folds, upper=False),
        fit_ranksvm(x, y, folds, upper=True),
        listmle_readout(x, y, ids, folds, upper=False),
        listmle_readout(x, y, ids, folds, upper=True),
        fit_ranknet(x, y, folds, upper=False),
        listnet_readout(x, y, folds, PENALTIES),
    ]
    slopes = fit_rankers([x] * 4, x, y, ids, folds)
    for column, (single, _) in enumerate(reference):
        np.testing.assert_array_equal(
            np.argsort(x @ slopes[:, column]), np.argsort(x @ single)
        )
        np.testing.assert_allclose(slopes[:, column], single, rtol=2e-4, atol=2e-5)
