import numpy as np

from checks.calibrated_bands import GATES, RESOLUTIONS, band_targets, resolution_table


def test_nested_bands_preserve_gate_mean_and_keep_ties_together():
    y = np.array([1, 2, 2, 4, 4, 8, 9, 16, 20, 32], dtype=float)
    targets, member = band_targets(y, 70, levels=(1, 2, 4, 16))
    cutoff = 4
    np.testing.assert_array_equal(member, y >= cutoff)
    exact = np.maximum(0, np.log(y / cutoff))
    exact /= exact[member].mean()
    np.testing.assert_allclose(targets[:, -1], exact)
    np.testing.assert_allclose(targets[:, 0], member.astype(float))
    np.testing.assert_allclose(targets[:, -2], exact)
    for j, m in enumerate((1, 2, 4, 16)):
        # A left rank keeps all tied readings together, even at the gate.
        bands = np.array(
            [sum(v < yi for v in y[member]) * m // sum(member) for yi in y[member]]
        )
        expected = [np.mean(exact[member][bands == b]) for b in bands]
        np.testing.assert_allclose(targets[member, j], expected)
    np.testing.assert_allclose(targets[~member], 0)
    np.testing.assert_allclose(targets[member].mean(axis=0), 1)
    errors = np.square(targets[member] - exact[member, None]).mean(axis=0)
    assert np.all(np.diff(errors) <= 1e-14)

    tied, _ = band_targets(np.ones(12), 20)
    np.testing.assert_array_equal(tied, np.zeros((12, len(RESOLUTIONS))))


def test_resolution_intervals_use_both_gates_and_every_pair():
    rng = np.random.default_rng(361)
    hits = rng.normal(42, 2, size=(101, len(GATES), len(RESOLUTIONS)))
    # Coarse and continuous targets can agree exactly if each band is homogeneous.
    hits[:, 1, -2] = hits[:, 1, -1]
    table = resolution_table(hits).set_index(["upper_percent", "resolution"])
    max_deviations = np.zeros(len(hits) - 1)
    for gate in range(len(GATES)):
        for a in range(len(RESOLUTIONS)):
            for b in range(a):
                difference = hits[:, gate, a] - hits[:, gate, b]
                sd = difference[1:].std(ddof=1)
                if sd:
                    max_deviations = np.maximum(
                        max_deviations, abs(difference[1:] - difference[0]) / sd
                    )
    critical = np.quantile(max_deviations, 0.95)
    for gate, q in enumerate(GATES):
        for i, n in enumerate(RESOLUTIONS):
            row = table.loc[q, n]
            gain = hits[:, gate, i] - hits[:, gate, 0]
            gap = hits[:, gate, -1] - hits[:, gate, i]
            for arr, lo, hi in [
                (gain, row.lo_hits, row.hi_hits),
                (gap, row.exact_lo_hits, row.exact_hi_hits),
            ]:
                margin = critical * arr[1:].std(ddof=1)
                np.testing.assert_allclose([lo, hi], [arr[0] - margin, arr[0] + margin])
            np.testing.assert_allclose(row.hits_per_96, hits[0, gate, i])
