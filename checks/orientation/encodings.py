"""Fluorescence labels and paired contrasts used for the four-view ridge screen."""

import numpy as np
from checks.listnet import relevance_levels
from checks.ranknet import gate
from checks.objective_families import targets

TARGETS = ("raw", "full_log", "binary20", "ordinal", "raw_excess20", "log_excess20")
CONTRASTS = (
    ("raw_excess20", "raw"),
    ("log_excess20", "full_log"),
    ("log_excess20", "raw_excess20"),
    ("log_excess20", "raw"),
    ("ordinal", "raw"),
    ("log_excess20", "ordinal"),
    ("binary20", "raw"),
    ("log_excess20", "binary20"),
)


def encodings(y, reference):
    cutoff = gate(reference)
    log_y = np.log(np.maximum(y, 0.001))
    return np.column_stack(
        (
            y,
            log_y,
            y >= cutoff,
            relevance_levels(y, reference),
            np.maximum(0, y - cutoff),
            np.maximum(0, log_y - np.log(max(cutoff, 0.001))),
        )
    )


def regression_labels(y, reference):
    _, hit_labels = targets(y, reference)
    return np.column_stack((encodings(y, reference), hit_labels))
