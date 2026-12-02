"""Compare binary and log-excess targets across feature counts using 64 labeled fields per marker."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from checks.capacity import TARGETS
from checks.feature_crossover import COMPONENTS
from reproduce import (
    METHODS,
    SEEDS,
    family_bounds,
    field_draw,
    fluorescence_targets,
    open_bundle,
    paired_resamples,
    read_marker,
    ridge_readouts,
    shortlist_hits,
)


def screen_marker(task):
    root, marker = task
    source_x, source = read_marker(root, 1, marker)
    held_x, held = read_marker(root, 0, marker)
    gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
    blocks, draws, weights = paired_resamples(held, 1, marker, len(SEEDS))
    indices = [METHODS.index(target) for target in TARGETS]
    hits = np.zeros((len(draws), len(COMPONENTS), len(TARGETS)))
    with threadpool_limits(1):
        for draw, seed in enumerate(SEEDS):
            take, folds = field_draw(source, seed, marker, fields=64)
            training = source_x[take]
            labels = fluorescence_targets(source["fluorescence"][take])[:, indices]
            for j, width in enumerate(COMPONENTS):
                slopes, _ = ridge_readouts(training[:, :width], labels, folds)
                scores = held_x[:, :width] @ slopes
                orders = np.stack([np.lexsort((held["ids"], -s)) for s in scores.T])
                counts = shortlist_hits(gold, orders.astype(np.int32), blocks, draws)
                hits[:, j] += weights[:, draw, None] * counts
    return hits


def summarize(fits):
    """Calibrate one 95% band over both gate effects and their difference at all six widths."""
    precision = 100 * np.mean(fits, axis=0) / 96
    binary20, excess20, binary1, excess1 = (
        precision[:, :, TARGETS.index(target)]
        for target in ("gate20%", "cens_log20%", "gate1%", "cens_log1%")
    )
    gain20 = excess20 - binary20
    gain1 = excess1 - binary1
    contrasts = np.stack((gain20, gain1, gain20 - gain1), axis=-1)
    lower, upper = (
        bound.reshape(contrasts.shape[1:])
        for bound in family_bounds(contrasts.reshape(len(precision), -1))
    )
    table = pd.DataFrame(
        {
            "components": COMPONENTS,
            "binary20_pct": binary20[0],
            "excess20_pct": excess20[0],
            "binary1_pct": binary1[0],
            "excess1_pct": excess1[0],
        }
    )
    for i, name in enumerate(("gain20", "gain1", "interaction")):
        table[name + "_pp"] = contrasts[0, :, i]
        table[name + "_lo_pp"] = lower[:, i]
        table[name + "_hi_pp"] = upper[:, i]
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    with (
        open_bundle(args.inputs) as (root, markers),
        ProcessPoolExecutor(args.jobs) as pool,
    ):
        fits = list(pool.map(screen_marker, [(root, j) for j in range(len(markers))]))
    args.out.mkdir(parents=True, exist_ok=True)
    summarize(fits).to_csv(
        args.out / "gate_by_features.csv", index=False, float_format="%.8g"
    )
    np.savez_compressed(
        args.out / "gate_by_features_resamples.npz",
        hits=np.stack(fits),
        markers=markers,
        components=COMPONENTS,
        targets=TARGETS,
    )


if __name__ == "__main__":
    main()
