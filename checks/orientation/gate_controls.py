"""Compare gate widths and coarsened fluorescence targets on four-view features."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from checks.grade_cutoff import GATES
from checks.orientation.encodings import FIELDS, screen_marker
from checks.orientation.screen import validate
from reproduce import SEEDS, open_bundle

GATE_TARGETS = [name for q in GATES for name in (f"binary_{q}", f"log_excess_{q}")]
EXTRA = ("two_gates", "half_grade", "percentile_excess", "raw")
TARGETS = (*GATE_TARGETS, *EXTRA)


def gate_targets(y, reference):
    ordered = np.sort(reference)
    log_y = np.log(np.maximum(y, 0.001))
    columns = []
    cutoffs = {}
    for q in GATES:
        n = min(len(ordered), max(2, (len(ordered) * q + 99) // 100))
        cutoffs[q] = ordered[-n]
        columns.extend((y >= cutoffs[q], np.maximum(0, log_y - np.log(max(cutoffs[q], 0.001)))))

    cutoff = cutoffs[20]
    membership = y >= cutoff
    log_cutoff = np.log(max(cutoff, 0.001))
    excess = np.maximum(0, log_y - log_cutoff)
    group = reference[reference >= cutoff]
    mean_excess = np.maximum(0, np.log(np.maximum(group, 0.001)) - log_cutoff).mean()
    half_grade = (membership + excess / mean_excess) / 2 if mean_excess > 0 else membership
    percentile = (
        np.searchsorted(ordered, y, side="left") + np.searchsorted(ordered, y, side="right")
    ) / (2 * len(ordered))
    columns.extend((
        membership.astype(int) + (y >= cutoffs[10]).astype(int),
        half_grade, np.maximum(0, percentile - 0.8), y,
    ))
    return np.column_stack(columns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("views", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with open_bundle(args.inputs) as (root, markers), ProcessPoolExecutor(args.jobs) as pool:
        validate(root, args.views)
        tasks = [(root, args.views, i, marker, FIELDS, SEEDS) for i, marker in enumerate(markers)]
        fn = partial(screen_marker, encode=gate_targets, target_names=TARGETS, uniform_ties=True)
        panels, lists = zip(*pool.map(fn, tasks))
    np.savez_compressed(
        args.out / "gate_control_resamples.npz", hits=np.mean(panels, axis=0),
        fields=FIELDS, methods=TARGETS,
    )
    pd.DataFrame([row for marker in lists for row in marker], columns=["marker","fields","seed",*TARGETS]).to_csv(
        args.out / "gate_control_lists.csv", index=False
    )


if __name__ == "__main__":
    main()
