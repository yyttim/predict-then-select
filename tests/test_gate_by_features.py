import numpy as np

from checks.gate_by_features import COMPONENTS, summarize


def test_paired_gate_contrasts_share_one_simultaneous_band_across_widths():
    rng = np.random.default_rng(875)
    fits = rng.uniform(10, 70, (3, 151, len(COMPONENTS), 4))
    table = summarize(fits).set_index("components")
    precision = fits.sum(axis=0) * (100 / (len(fits) * 96))
    contrast_columns = []
    for j, width in enumerate(COMPONENTS):
        broad = precision[:, j, 1] - precision[:, j, 0]
        extreme = precision[:, j, 3] - precision[:, j, 2]
        contrast_columns.extend((broad, extreme, broad - extreme))
        np.testing.assert_allclose(
            table.loc[width, ["gain20_pp", "gain1_pp", "interaction_pp"]],
            [broad[0], extreme[0], broad[0] - extreme[0]],
        )
    contrasts = np.column_stack(contrast_columns)
    spread = contrasts[1:].std(axis=0, ddof=1)
    largest = np.max(np.abs(contrasts[1:] - contrasts[0]) / spread, axis=1)
    radius = np.quantile(largest, 0.95) * spread
    for suffix, bound in (("lo", contrasts[0] - radius), ("hi", contrasts[0] + radius)):
        columns = [f"{effect}_{suffix}_pp" for effect in ("gain20", "gain1", "interaction")]
        np.testing.assert_allclose(table[columns], bound.reshape(len(COMPONENTS), 3))
