import numpy as np

from checks.orientation.compare import PROPOSED, comparison


def test_readout_summary_uses_the_same_paired_screen_for_both_scores():
    rng = np.random.default_rng(9520)
    base = rng.uniform(25, 50, (75, 3))
    bag = base + np.array([1.5, 0.5, -0.5])
    out = comparison({"raw": base, PROPOSED: bag})
    ref = out[out.method == "raw"]
    pp = np.array([1.5, 0.5, -0.5]) * 100 / 96
    np.testing.assert_allclose(ref.bagged_excess_minus_method_pp, pp)
    np.testing.assert_allclose(ref.lo_pp, pp)
    np.testing.assert_allclose(ref.hi_pp, pp)
    np.testing.assert_allclose(out[out.method == PROPOSED].bagged_excess_minus_method_pp, 0)
