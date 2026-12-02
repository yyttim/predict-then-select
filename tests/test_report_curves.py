from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot


def test_pairing_curve_matches_the_measured_and_weighted_yields(tmp_path, monkeypatch):
    table = (
        Path(__file__).resolve().parents[1] / "data/grade_channel/partial_pairing.csv"
    )
    observed = pd.read_csv(table)
    captured = []
    monkeypatch.setattr(plot, "save", lambda figure, *_: captured.append(figure))
    plot.pairing_strength(table, tmp_path)
    (figure,) = captured
    try:
        for ax, gate in zip(figure.axes, (20, 1), strict=True):
            arm = observed[observed.upper_percent == gate].sort_values("rho")
            weighted, reassigned, _ = ax.lines
            np.testing.assert_allclose(
                weighted.get_ydata(), arm.mean_score_minus_binary
            )
            np.testing.assert_allclose(reassigned.get_ydata(), arm.partial_minus_binary)
    finally:
        plt.close(figure)
