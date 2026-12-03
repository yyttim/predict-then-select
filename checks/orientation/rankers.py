"""Compare full and upper-tail ordering on the four-orientation screening features."""

import numpy as np

from checks.listmle import ListLikelihood, measured_order
from checks.ranknet import PENALTIES as PAIR_PENALTIES
from checks.ranknet import PairLogistic, gate, train_path, upper_labels
from checks.ranksvm import PairSquaredHinge
from reproduce import PENALTIES


RANKERS = (
    "RankNet",
    "RankNet20",
    "RankSVM",
    "RankSVM20",
    "ListMLE",
    "ListMLE20",
)


class WithinView:
    """Average the loss on four lists, each with one observation per cell."""

    def __init__(self, loss, views):
        self.base = loss
        self.views = views
        self.count = loss.count

    def __call__(self, scores):
        values, gradients = zip(
            *(self.base(row) for row in scores.reshape(self.views, -1)), strict=True
        )
        return np.mean(values), np.concatenate(gradients) / self.views


class OrderedList:
    def __init__(self, y, ids, upper):
        self.order = measured_order(y, ids)
        self.loss = ListLikelihood(y[self.order], upper)
        self.count = self.loss.count

    def __call__(self, scores):
        value, ordered_gradient = self.loss(scores[self.order])
        gradient = np.empty_like(ordered_gradient)
        gradient[self.order] = ordered_gradient
        return value, gradient


def losses(y, ids, reference, views):
    labels = np.tile(y, views)
    upper = np.tile(upper_labels(y, gate(reference)), views)
    return (
        PairLogistic(labels),
        PairLogistic(upper),
        PairSquaredHinge(labels),
        PairSquaredHinge(upper),
        WithinView(OrderedList(y, ids, False), views),
        WithinView(OrderedList(y, ids, True), views),
    )


def fit_rankers(views, means, y, ids, folds):
    grids = (
        PAIR_PENALTIES,
        PAIR_PENALTIES,
        PAIR_PENALTIES,
        PAIR_PENALTIES,
        PENALTIES,
        PENALTIES,
    )
    errors = [np.zeros(len(grid)) for grid in grids]
    for fold in [*np.unique(folds), None]:
        final = fold is None
        train = np.ones(len(y), dtype=bool) if final else folds != fold
        design = np.vstack([v[train] for v in views])
        objectives = losses(y[train], ids[train], y[train], len(views))
        if final:
            return np.column_stack(
                [
                    train_path(design, obj, [grid[err.argmin()]])[:, 0]
                    for obj, grid, err in zip(objectives, grids, errors, strict=True)
                ]
            )
        valid = losses(y[~train], ids[~train], y[train], 1)
        held = means[~train]
        for j, (objective, grid) in enumerate(zip(objectives, grids, strict=True)):
            if not valid[j].count:
                continue
            path = np.argsort(-grid)
            scores = held @ train_path(design, objective, grid[path])
            errors[j][path] += len(held) * np.array([valid[j](s)[0] for s in scores.T])
