"""Compare graded-minus-binary precision in source folds and on the held slide."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from checks.screen_rules import sha
from reproduce import CUTOFFS, METHODS, SEEDS, open_bundle, read_marker


def marker_contrasts(root, heads, hashes, source, marker_id, marker):
    path = heads / f"b{source}_m{marker_id}.npz"
    if sha(path) != hashes[path.name]:
        raise ValueError(f"Invalid source fits for {path.name}")
    with np.load(path) as archive:
        source_precision, slopes = archive["utility"], archive["weights"]
    x, held = read_marker(root, source, 1 - source, marker_id)
    ids = held["ids"]
    order = np.lexsort((ids, -held["fluorescence"]))
    high = np.zeros(len(ids), bool)
    high[order[: (len(ids) + 9) // 10]] = True
    columns = [METHODS.index(f"gate{q}%") for q in CUTOFFS]
    rows = []
    for draw, fold_precision, fit in zip(SEEDS, source_precision, slopes, strict=True):
        hits = np.array([high[np.lexsort((ids, -s))[:96]].sum() for s in (x @ fit).T])
        for q, col in zip(CUTOFFS, columns, strict=True):
            rows.append(
                (
                    source,
                    marker,
                    draw,
                    q,
                    100 * (fold_precision[col + 1] - fold_precision[col]),
                    hits[col + 1] - hits[col],
                )
            )
    return rows


def run(inputs, rules, out):
    hashes = json.loads((rules / "lock.json").read_text())["heads"]
    rows = []
    with open_bundle(inputs) as (root, markers), threadpool_limits(1):
        for source in (0, 1):
            for j, marker in enumerate(markers):
                rows.extend(
                    marker_contrasts(root, rules / "heads", hashes, source, j, marker)
                )
    measurements = ["source_gain_pp", "held_gain_hits"]
    cases = pd.DataFrame(
        rows, columns=["source", "marker", "draw", "upper_percent", *measurements]
    )
    keys = ["source", "upper_percent"]
    marker_means = cases.groupby([*keys, "marker"])[measurements].mean()
    draws = cases.groupby([*keys, "draw"])[measurements].mean().reset_index()
    # Average over markers before choosing one encoding for the panel.
    draws["source_prefers_graded"] = draws.source_gain_pp > 1e-10
    draws["source_tie"] = draws.source_gain_pp.abs() <= 1e-10
    draws["choice_minus_binary_hits"] = draws.held_gain_hits.where(
        draws.source_prefers_graded, 0.0
    )
    curve = draws.groupby(keys).agg(
        source_gain_pp=("source_gain_pp", "mean"),
        source_draw_se_pp=("source_gain_pp", "sem"),
        held_gain_hits=("held_gain_hits", "mean"),
        source_graded_draws=("source_prefers_graded", "sum"),
        source_tied_draws=("source_tie", "sum"),
        choice_minus_binary_hits=("choice_minus_binary_hits", "mean"),
    )
    curve["held_gain_pp"] = 100 * curve.held_gain_hits / 96
    out.mkdir(parents=True, exist_ok=True)
    curve.to_csv(out / "curves.csv", float_format="%.8g")
    marker_means.to_csv(out / "markers.csv", float_format="%.8g")
    draws.to_csv(out / "draws.csv", index=False, float_format="%.8g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument(
        "rules", type=Path, help="Output directory from checks.screen_rules"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.inputs, args.rules, args.out)
