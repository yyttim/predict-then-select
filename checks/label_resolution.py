"""Screen with nested grades at a fixed broad gate and a common ridge penalty."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from checks.calibrated_bands import band_targets
from checks.listnet import relevance_levels
from checks.listwise_screen import graded_ridge_readout, listwise_slopes
from reproduce import PENALTIES, SEEDS, family_bounds, field_draw, open_bundle, paired_resamples, read_marker, ridge_readouts, shortlist_hits


BANDS = ("1", "2", "3", "4", "8", "16", "exact")
STEP_METHODS = ("raw_mse", "binary_mse", "four_grade_mse", "four_grade_listnet")
LEVEL_COUNTS = range(2, 17)


def broad_gate(y, reference):
    return relevance_levels(y, reference) > 0


def ordinal_hits(design, y, folds, held_x, ids, gold):
    # Bisect the upper fifth successively, starting with its brighter half.
    cuts = [20.] + [20 * j / parts for parts in (2, 4, 8, 16) for j in range(1, parts, 2)]
    hits = np.zeros(len(ids), dtype=bool)
    hits[gold[:(len(gold) + 9) // 10]] = True
    counts = []
    for levels in LEVEL_COUNTS:
        encode = partial(relevance_levels, upper_percent=cuts[:levels - 1])
        slope, _ = graded_ridge_readout(design, y, folds, PENALTIES, encode)
        selected = np.lexsort((ids, -(held_x @ slope)))[:96]
        counts.append(hits[selected].sum())
    return counts


def nested_grades(y):
    """Split the brighter half first when going from two to three in-gate bands."""
    values, member = band_targets(y, 20)
    readings = y[member]
    ranks = np.searchsorted(np.sort(readings), readings, side="left")
    quarters = 4 * ranks // len(readings)
    groups = np.maximum(0, quarters - 1)
    sizes = np.bincount(groups)
    sums = np.bincount(groups, weights=values[member, -1])
    three = np.zeros(len(y))
    three[member] = sums[groups] / sizes[groups]
    return np.column_stack((values[:, :2], three, values[:, 2:])), member


def band_slopes(x, targets, penalty):
    centered = x - x.mean(0)
    gram = centered.T @ centered / len(x)
    gram.flat[::len(gram) + 1] += penalty
    return cho_solve(cho_factor(gram), centered.T @ targets / len(x))


def shortlist_counts(features, slopes, ids, gold, blocks, draws):
    scores = features @ slopes
    ranked = np.stack([np.lexsort((ids, -column)) for column in scores.T]).astype(np.int32)
    return shortlist_hits(gold, ranked, blocks, draws)


def label_loss_contrasts(steps):
    """Compare the two gains and their difference on the same eight-component screens."""
    raw, _, graded, listnet = (steps * (100 / 96)).T
    label_gain = graded - raw
    loss_gain = listnet - graded
    paired = np.column_stack((label_gain, loss_gain, label_gain - loss_gain))
    lower, upper = family_bounds(paired)
    return pd.DataFrame({
        "contrast": ("label_gain", "loss_gain", "label_gain_minus_loss_gain"),
        "estimate_pp": paired[0], "lo_pp": lower, "hi_pp": upper,
    })


def screen_marker(task):
    root, marker = task
    x, source = read_marker(root, 1, marker)
    xt, held = read_marker(root, 0, marker)
    ids = held["ids"]
    gold = np.lexsort((ids, -held["fluorescence"])).astype(np.int32)
    with threadpool_limits(1):
        keep, folds = field_draw(source, 103, marker, fields=None)
        design = x[keep, :8]
        y = source["fluorescence"][keep]
        ordinal = ordinal_hits(design, y, folds, xt[:, :8], ids, gold)
        grades, _ = nested_grades(y)
        binary, penalty = graded_ridge_readout(design, y, folds, PENALTIES, broad_gate)
        raw, _ = ridge_readouts(design, y[:, None], folds)
        four = listwise_slopes(design, y, folds)
        block, draws, _ = paired_resamples(held, 1, marker, 1)
        low = shortlist_counts(xt[:, :8], band_slopes(design, grades, penalty), ids, gold, block, draws)
        steps = shortlist_counts(xt[:, :8], np.column_stack((raw, binary, four)), ids, gold, block, draws)

        block, draws, weights = paired_resamples(held, 1, marker, len(SEEDS))
        primary = np.zeros((len(draws), len(BANDS)))
        for i, seed in enumerate(SEEDS):
            keep, folds = field_draw(source, seed, marker)
            design = x[keep, :128]
            grades, member = nested_grades(source["fluorescence"][keep])
            _, penalties = ridge_readouts(design, member[:, None].astype(float), folds)
            slopes = band_slopes(design, grades, penalties[0])
            primary += weights[:, i, None] * shortlist_counts(xt[:, :128], slopes, ids, gold, block, draws)
    return low, primary, steps, ordinal


def summarize(fits, out):
    low, primary, steps, ordinal = (np.mean(arm, axis=0) for arm in zip(*fits))
    rows = []
    pairs = list(combinations(range(len(BANDS)), 2))
    for budget, width, arm in [("all", 8, low), ("64", 128, primary)]:
        precision = 100 * arm / 96
        contrasts = np.column_stack([precision[:, b] - precision[:, a] for a, b in pairs])
        lower, upper = family_bounds(contrasts)
        for j, label in enumerate(BANDS):
            change = (0., 0., 0.)
            if j:
                col = pairs.index((0, j))
                change = contrasts[0, col], lower[col], upper[col]
            rows.append((budget, width, label, arm[0, j], precision[0, j], *change))
    cols = ["training_fields", "components", "bands_above_gate", "hits_per_96", "precision_pct",
            "gain_over_one_pp", "lo_pp", "hi_pp"]
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=cols).to_csv(out / "label_resolution.csv", index=False, float_format="%.9g")
    pd.DataFrame({"method": STEP_METHODS, "hits_per_96": steps[0], "precision_pct": steps[0] * 100 / 96}).to_csv(
        out / "label_loss.csv", index=False, float_format="%.9g"
    )
    label_loss_contrasts(steps).to_csv(out / "label_loss_contrasts.csv", index=False, float_format="%.10g")
    pd.DataFrame({"total_levels": LEVEL_COUNTS, "hits_per_96": ordinal, "precision_pct": ordinal * 100 / 96}).to_csv(
        out / "ordinal_levels.csv", index=False, float_format="%.10g"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    with open_bundle(args.inputs) as (root, markers), ProcessPoolExecutor(args.jobs) as pool:
        fits = list(pool.map(screen_marker, [(root, i) for i in range(len(markers))]))
    summarize(fits, args.out)
