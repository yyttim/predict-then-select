from pathlib import Path

import numpy as np
import pandas as pd

from checks.shortlist_curve import ANCHORS, CURVE_CONTROLS, METHODS, QUOTAS, STANDARD_CONTROLS, precision_curve


def test_each_point_uses_all_hits_in_exactly_k_places():
    hits = np.array([False, True, False, True, True])
    orders = np.array([[1, 3, 4, 2, 0], [2, 4, 0, 1, 3]])
    curve = precision_curve(orders, hits, max_k=4)
    for i, order in enumerate(orders):
        for k in range(1, 5):
            assert curve[i, k - 1] == 100 * np.count_nonzero(hits[order[:k]]) / k


def test_96_point_reproduces_conventional_models_and_both_target_ablations():
    data = Path(__file__).resolve().parents[1] / "data/field_adjustment"
    curve = pd.read_csv(data / "shortlist_curve.csv").set_index("k")
    np.testing.assert_array_equal(curve.index, QUOTAS)
    assert curve.columns.tolist() == list(METHODS)
    conventional = pd.read_csv(data / "contrasts.csv").query("panel == 'objective'").set_index("baseline")
    expected = conventional.baseline_hits.to_dict()
    controls = pd.read_csv(data / "controls.csv").query("draw_set == 'original'").set_index(
        ["method", "comparator"]
    )
    mle = pd.read_csv(data / "listmle_metrics.csv").set_index("marker")
    expected["ListMLE"] = 96 * mle.at["mean", "precision_at_96"]
    expected["raw_adjusted"] = controls.at[("raw_adjusted", "raw"), "method_hits"]
    expected["field_upper_tail"] = controls.at[("adjusted", "upper_tail"), "method_hits"]
    centering = pd.read_csv(data / "centering_contrasts.csv").set_index(["method", "reference"])
    expected["raw_fully_centered"] = expected["raw"] + centering.at[("raw_fully_centered", "raw"), "gain"]
    np.testing.assert_allclose(curve.loc[96], [expected[m] * 100 / 96 for m in METHODS])
    for m in METHODS:
        increments = np.diff(np.r_[0, curve.index * curve[m] / 100])
        assert np.all(increments >= -1e-6) and np.all(increments <= 1.000001)



def test_comparison_intervals_and_listmle_metrics_match_the_observed_curve():
    data = Path(__file__).resolve().parents[1] / "data/field_adjustment"
    curve = pd.read_csv(data / "shortlist_curve.csv").set_index("k")
    intervals = pd.read_csv(data / "shortlist_contrasts.csv")
    assert len(intervals) == len(ANCHORS) * len(CURVE_CONTROLS)
    assert set(intervals.baseline) == set(CURVE_CONTROLS)
    assert not intervals.duplicated(["k", "baseline"]).any()
    for row in intervals.itertuples():
        difference = curve.at[row.k, "field_upper_tail"] - curve.at[row.k, row.baseline]
        np.testing.assert_allclose(row.gain_pp, difference, atol=1e-7)
        assert row.lo_pp <= row.gain_pp <= row.hi_pp
    standard = pd.read_csv(data / "standard_contrasts.csv").set_index("baseline")
    assert set(standard.index) == set(STANDARD_CONTROLS)
    np.testing.assert_allclose(standard.gain, standard.adjusted_hits - standard.baseline_hits)
    metrics = pd.read_csv(data / "listmle_metrics.csv").set_index("marker")
    np.testing.assert_allclose(metrics.loc["mean"], metrics.drop("mean").mean(), rtol=1e-8)
