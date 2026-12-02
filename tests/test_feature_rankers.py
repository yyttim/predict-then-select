import numpy as np

from checks.feature_rankers import COMPONENTS, RANKERS, training_range_contrasts


def test_training_range_intervals_pair_resamples_across_all_widths_and_rankers():
    rng = np.random.default_rng(713)
    rankers = ("RankNet", "RankSVM", "ListMLE")
    methods = ("raw", *RANKERS)
    # Both variants share considerable variation across resampled candidate pools.
    hits = rng.normal(40, 8, (201, len(COMPONENTS), len(methods)))
    gains = rng.normal(2, 1, (len(hits), len(COMPONENTS), len(rankers)))
    gains[:, 0, 0] = 1
    for j, ranker in enumerate(rankers):
        full_order = hits[..., methods.index(ranker)]
        hits[..., methods.index(ranker + "20")] = full_order + gains[..., j]
    result = training_range_contrasts(hits).set_index(["components", "ranker"])
    assert len(result) == len(COMPONENTS) * len(rankers)
    error = gains[1:].std(axis=0, ddof=1)
    standardized = (gains[1:] - gains[0]) / np.where(error > 0, error, 1)
    critical = np.quantile(np.abs(standardized).max(axis=(1, 2)), 0.95)
    for i, width in enumerate(COMPONENTS):
        for j, ranker in enumerate(rankers):
            gain, radius = gains[0, i, j], critical * error[i, j]
            expected = 100 / 96 * np.array([gain, gain - radius, gain + radius])
            np.testing.assert_allclose(result.loc[(width, ranker)], expected, atol=1e-12)
