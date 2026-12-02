"""Simultaneous contrasts for the 64-field, eight-marker screen."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


def write_summary(scores, markers, cutoffs, out):
    """Use the study's fixed max-t calibrations with the refitted paired replicates."""
    path = Path(__file__).resolve().parents[1] / "data/primary_critical_values.json"
    critical = json.loads(path.read_text())

    def bounds(samples, family):
        radius = critical[family] * samples[1:].std(axis=0, ddof=1)
        return samples[0] - radius, samples[0] + radius

    means = scores.mean(axis=0)
    raw = means[:, 0]
    binary, graded = means[:, 1::2], means[:, 2::2]
    gains = graded - binary
    lo, hi = bounds(gains, "cutoff_curve")
    pd.DataFrame(
        {
            "source": 1,
            "upper_percent": cutoffs,
            "binary_hits": binary[0],
            "quantitative_hits": graded[0],
            "gain": gains[0],
            "lo": lo,
            "hi": hi,
            "raw_hits": raw[0],
        }
    ).to_csv(out / "cutoff_curve.csv", index=False)

    broad, extreme, hit = (cutoffs.index(q) for q in (20, 1, 10))
    width_b = binary[:, broad] - binary[:, hit]
    width_z = graded[:, broad] - graded[:, hit]
    widths = np.column_stack((width_b, width_z, width_z - width_b))
    lo, hi = bounds(widths, "gate_width")
    pd.DataFrame(
        {
            "source": 1,
            "contrast": ("binary", "graded", "graded_minus_binary"),
            "hits_per_96": widths[0],
            "lo": lo,
            "hi": hi,
        }
    ).to_csv(out / "gate_width.csv", index=False)

    baselines = np.column_stack(
        (graded[:, broad] - raw, graded[:, broad] - binary[:, hit])
    )
    lo, hi = bounds(baselines, "baselines")
    pd.DataFrame(
        {
            "source": 1,
            "control": ("raw fluorescence", "top-decile binary"),
            "gain": baselines[0],
            "lo": lo,
            "hi": hi,
        }
    ).to_csv(out / "baselines.csv", index=False)

    interaction = gains[:, broad] - gains[:, extreme]
    lo, hi = bounds(interaction, "interaction")
    pd.DataFrame(
        [(1, interaction[0], lo, hi)], columns=["source", "estimate", "lo", "hi"]
    ).to_csv(out / "interaction.csv", index=False)

    per_marker = (scores[..., 2::2] - scores[..., 1::2]).transpose(1, 0, 2)
    wide, narrow = per_marker[:, :, broad], per_marker[:, :, extreme]
    change = wide - narrow
    lo, hi = bounds(change, "markers")
    pd.DataFrame(
        {
            "source": 1,
            "marker": markers,
            "gain_at_20pct": wide[0],
            "gain_at_1pct": narrow[0],
            "change": change[0],
            "lo": lo,
            "hi": hi,
        }
    ).sort_values("marker").to_csv(out / "markers.csv", index=False)

    pairs = list(combinations(range(len(markers)), 2))
    keep = np.ones((len(markers), len(pairs)))
    for i, (first, second) in enumerate(pairs):
        keep[[first, second], i] = 0
    keep /= len(markers) - 2
    records = []
    for label, values in (("gain20", wide), ("gain1", narrow), ("interaction", change)):
        panel = values @ keep
        lo, hi = bounds(panel, f"omit_two_{label}")
        for i, (first, second) in enumerate(pairs):
            records.append(
                (1, markers[first], markers[second], label, panel[0, i], lo[i], hi[i])
            )
    pd.DataFrame(
        records,
        columns=[
            "source",
            "omitted_1",
            "omitted_2",
            "contrast",
            "hits_per_96",
            "lo",
            "hi",
        ],
    ).to_csv(out / "six_marker_panels.csv", index=False)
