"""Compare raw, log and percentile excess at the two training gates."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from reproduce import SEEDS, field_draw, open_bundle, read_marker, ridge_readouts

GATES = (20, 1)
COLUMNS = ("membership_hits", "log_excess_hits", "raw_excess_hits", "percentile_excess_hits")


def scale_targets(fluorescence):
    ordered = np.argsort(fluorescence)
    percentile = (rankdata(fluorescence) - 0.5) / len(fluorescence)
    log_intensity = np.log(np.maximum(fluorescence, 0.001))
    labels = [fluorescence]
    for q in GATES:
        count = max(2, (len(fluorescence) * q + 99) // 100)
        boundary = ordered[-count]
        cutoff = fluorescence[boundary]
        labels.extend(
            (
                fluorescence >= cutoff,
                np.maximum(0, log_intensity - log_intensity[boundary]),
                np.maximum(0, fluorescence - cutoff),
                np.maximum(0, percentile - percentile[boundary]),
            )
        )
    return np.column_stack(labels)


def marker_hits(root, marker):
    train_x, train = read_marker(root, 1, marker)
    held_x, held = read_marker(root, 0, marker)
    ids = held["ids"]
    order = np.lexsort((ids, -held["fluorescence"]))
    hit = np.zeros(len(ids), dtype=bool)
    hit[order[: (len(ids) + 9) // 10]] = True

    counts = []
    for seed in SEEDS:
        selected, folds = field_draw(train, seed, marker)
        labels = scale_targets(train["fluorescence"][selected])
        slopes, _ = ridge_readouts(train_x[selected], labels, folds)
        scores = held_x @ slopes
        counts.append([hit[np.lexsort((ids, -s))[:96]].sum() for s in scores.T])
    return np.sum(counts, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with open_bundle(args.inputs) as (root, markers), threadpool_limits(1):
        counts = [marker_hits(root, i) for i in range(len(markers))]
        hits = np.sum(counts, axis=0) / (len(markers) * len(SEEDS))

    table = pd.DataFrame(hits[1:].reshape(len(GATES), len(COLUMNS)), columns=COLUMNS)
    table.insert(0, "upper_percent", GATES)
    table["raw_intensity_hits"] = hits[0]
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "label_scale_yields.csv", index=False)


if __name__ == "__main__":
    main()
