"""Checks for cutoff ties and the matched screening protocols."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from checks.screening_metrics import hit_labels, metrics


def test_rank_metrics_and_shortlist_ties():
    score = np.array([3, 2, 2, 1, 0.])
    ids = np.array([4, 1, 0, 2, 3])
    fluorescence = np.array([5, 2, 4, 3, 1.])
    hit = fluorescence >= 4
    values = metrics(score, ids, hit, rankdata(fluorescence), k=2)
    np.testing.assert_allclose(values, [spearmanr(score, fluorescence).statistic, 11 / 12, 5 / 6, 1, 1, 1])
    ids[1], ids[2] = 0, 1
    new = metrics(score, ids, hit, rankdata(fluorescence), k=2)
    np.testing.assert_allclose(new[:3], values[:3])
    np.testing.assert_allclose(new[3:], [1 / (1 + 1 / np.log2(3)), .5, .5])


def test_recall_uses_the_hit_count_of_each_slide():
    precisions, recalls = [], []
    for n in (20, 40):
        y = np.arange(n, dtype=float)
        ids = np.arange(n)
        hit = hit_labels(y, ids)
        result = metrics(y, ids, hit, rankdata(y), k=2)
        precisions.append(result[-2])
        recalls.append(result[-1])
    np.testing.assert_allclose(precisions, [1, 1])
    np.testing.assert_allclose(recalls, [1, .5])
    assert np.mean(recalls) == .75


def test_decile_is_counted_per_slide_with_an_id_tie_break():
    y = np.array([4, 4, 4, *([1] * 8)])
    ids = np.arange(len(y))[::-1]
    np.testing.assert_array_equal(np.flatnonzero(hit_labels(y, ids)), [1, 2])


def test_published_metrics_recover_original_yields():
    data = Path(__file__).resolve().parents[1] / "data"
    primary = pd.read_csv(data / "screening_metrics.csv").set_index("method")
    old = pd.read_csv(data / "whole_pool.csv").set_index("method")
    np.testing.assert_allclose(primary.loc[["raw", "upper_tail"], "spearman"],
                               old.loc[["raw", "cens_log20%"], "spearman"])
    np.testing.assert_allclose(96 * primary.loc[["raw", "upper_tail"], "precision_at_96"],
                               old.loc[["raw", "cens_log20%"], "hits96"])
    by_family = pd.read_csv(data / "objective_families/screening_metrics.csv").set_index("method")
    anchor = pd.read_csv(data / "objective_families/listwise_yields.csv")
    anchor = anchor.query("fields == 64 and components == 128").set_index("method")
    np.testing.assert_allclose(96 * by_family.precision_at_96, anchor.loc[by_family.index, "hits"])
