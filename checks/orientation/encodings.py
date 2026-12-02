"""Compare six fluorescence targets under the same four-view MSE objective."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from checks.field_resampling import SEEDS as FRESH_SEEDS
from checks.listnet import relevance_levels
from checks.orientation.screen import fit, validate, view_bank
from checks.ranknet import gate
from reproduce import (
    SEEDS,
    family_bounds,
    field_draw,
    open_bundle,
    paired_resamples,
    shortlist_hits,
)

FIELDS = (16, 64, -1)
TARGETS = ("raw", "full_log", "binary20", "ordinal", "raw_excess20", "log_excess20")
FRESH_RAW_CRITICAL = {16: 2.3439451929429045, 64: 2.256801644179288}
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


def screen_marker(task, *, encode=encodings, target_names=TARGETS, uniform_ties=False):
    root, folder, marker, name, fields, seeds = task
    with threadpool_limits(1):
        views, mean, source = view_bank(root, folder, 1, marker)
        held_views, test, held = view_bank(root, folder, 0, marker)
        del held_views
        gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
        block, draws, weights = paired_resamples(held, 1, marker, len(seeds))
        panel = np.zeros((len(draws), len(fields), len(target_names)))
        if uniform_ties:
            sizes = draws @ np.bincount(block)
            random_hits = np.minimum(96, sizes) * ((sizes + 9) // 10) / sizes
        lists = []
        available = np.unique(source["field"][source["fit"]]).size
        for k, budget in enumerate(fields):
            full = budget < 0 or budget >= available
            for i, seed in enumerate((103,) if full else seeds):
                take, folds = field_draw(
                    source, int(seed), marker, None if full else budget
                )
                _, augmented = fit(
                    views,
                    mean,
                    np.flatnonzero(take),
                    source["fluorescence"][take],
                    folds,
                    encode,
                )
                scores = test @ augmented
                orders = np.stack([np.lexsort((held["ids"], -s)) for s in scores.T])
                hits = shortlist_hits(gold, orders.astype(np.int32), block, draws)
                if uniform_ties:
                    flat = np.ptp(scores, axis=0) == 0
                    if flat.any():
                        hits = hits.astype(float)
                        hits[:, flat] = random_hits[:, None]
                panel[:, k] += hits if full else weights[:, i, None] * hits
                lists.append((name, budget, int(seed), *hits[0]))
    return panel, lists


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument(
        "views", type=Path, help="Directory from checks.orientation.encode"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--additional-draws",
        action="store_true",
        help="Repeat the 16- and 64-field comparisons on fresh training fields",
    )
    args = parser.parse_args()
    fields = (16, 64) if args.additional_draws else FIELDS
    seeds = FRESH_SEEDS if args.additional_draws else SEEDS
    with (
        open_bundle(args.inputs) as (root, markers),
        ProcessPoolExecutor(max_workers=args.jobs) as pool,
    ):
        validate(root, args.views)
        tasks = [
            (root, args.views, j, marker, fields, seeds)
            for j, marker in enumerate(markers)
        ]
        panels, counts = zip(*pool.map(screen_marker, tasks), strict=True)
    args.out.mkdir(parents=True, exist_ok=True)
    panel = np.mean(panels, axis=0)
    means = pd.DataFrame(panel[0], index=fields, columns=TARGETS)
    means.to_csv(
        args.out / "encoding_yields.csv", index_label="fields", float_format="%.8g"
    )
    gaps = np.stack(
        [
            panel[:, :, TARGETS.index(a)] - panel[:, :, TARGETS.index(b)]
            for a, b in CONTRASTS
        ],
        axis=2,
    )
    lower, upper = [
        bound.reshape(gaps.shape[1:])
        for bound in family_bounds(gaps.reshape(len(gaps), -1))
    ]
    contrasts = [
        (budget, a, b, gaps[0, k, j], lower[k, j], upper[k, j])
        for k, budget in enumerate(fields)
        for j, (a, b) in enumerate(CONTRASTS)
    ]
    pd.DataFrame(
        contrasts, columns=("fields", "target", "control", "gain", "lo", "hi")
    ).to_csv(args.out / "encoding_contrasts.csv", index=False, float_format="%.8g")
    if args.additional_draws:
        # The repeat-draw comparison has its own per-budget 95% max-t calibration.
        raw_gap = (
            panel[:, :, TARGETS.index("log_excess20")]
            - panel[:, :, TARGETS.index("raw")]
        )
        radius = raw_gap[1:].std(axis=0, ddof=1) * [
            FRESH_RAW_CRITICAL[n] for n in fields
        ]
        pd.DataFrame(
            {
                "fields": fields,
                "gain": raw_gap[0],
                "lo": raw_gap[0] - radius,
                "hi": raw_gap[0] + radius,
            }
        ).to_csv(args.out / "raw_reference.csv", index=False, float_format="%.8g")
    pd.DataFrame(
        [row for marker in counts for row in marker],
        columns=("marker", "fields", "seed", *TARGETS),
    ).to_csv(args.out / "encoding_lists.csv", index=False)
    np.savez_compressed(
        args.out / "encoding_resamples.npz", hits=panel, fields=fields, targets=TARGETS
    )


if __name__ == "__main__":
    main()
