"""Recount the network shortlists and their paired uncertainty from ranked cells."""

import json
from pathlib import Path

import numpy as np
from numba import njit

GATE_METHODS = ("gate20%", "cens_log20%", "gate1%", "cens_log1%")


def calibrated_bounds(panel, family):
    """Simultaneous bootstrap intervals using the study's calibrated lower bound on the critical value."""
    calibration_path = (
        Path(__file__).resolve().parent / "data/network_critical_values.json"
    )
    critical = json.loads(calibration_path.read_text())[family]
    sd = panel[1:].std(axis=0, ddof=1)
    scaled = np.abs((panel[1:] - panel[0]) / np.where(sd > 0, sd, 1))
    critical = max(critical, np.quantile(scaled.max(axis=1), 0.95))
    return panel[0] - critical * sd, panel[0] + critical * sd


@njit
def count_lists(truth_order, rankings, groups, spatial_draws):
    n_group = np.bincount(groups)
    truth_rank = np.empty(len(truth_order), np.int32)
    truth_rank[truth_order] = np.arange(len(truth_order))
    hits = np.zeros((len(spatial_draws), len(rankings)), np.uint8)
    for d, copies in enumerate(spatial_draws):
        remaining = ((n_group * copies).sum() + 9) // 10
        last = 0
        while copies[groups[truth_order[last]]] < remaining:
            remaining -= copies[groups[truth_order[last]]]
            last += 1
        for r, order in enumerate(rankings):
            slots = 96
            for cell in order:
                kept = min(slots, copies[groups[cell]])
                if truth_rank[cell] < last:
                    hits[d, r] += kept
                elif truth_rank[cell] == last:
                    hits[d, r] += min(kept, remaining)
                slots -= kept
                if not slots:
                    break
            if slots:
                raise ValueError(
                    "The ranking prefix does not fill this resampled shortlist"
                )
    return hits
