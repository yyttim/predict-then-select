"""Compare source target choices and count hits on individual BSCCM shortlists."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from checks.screen_rules import CHOICE_TARGETS, prepare, sha
from reproduce import (
    METHODS,
    N_BOOT,
    SEEDS,
    family_bounds,
    open_bundle,
    paired_resamples,
    read_marker,
    shortlist_hits,
)

TARGETS = (*CHOICE_TARGETS, "gate20%")
TARGET_COLUMNS = [METHODS.index(name) for name in TARGETS]
RULES = ("local", "pooled", "raw", "cens_log20%")


def choose(precision):
    """Use the original four-target menu and its first-in-menu tie rule."""
    tied = np.isclose(
        precision, precision.max(axis=-1, keepdims=True), atol=1e-12, rtol=0
    )
    return tied.argmax(axis=-1), tied.sum(axis=-1)


def assess(task):
    root, heads, source, j, marker, pooled, local, ties = task
    test, held = read_marker(root, source, 1 - source, j)
    gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
    block, copies, weights = paired_resamples(held, source, j, len(SEEDS))
    totals = np.zeros((N_BOOT + 1, len(RULES)))
    rows = []
    with np.load(heads / f"b{source}_m{j}.npz") as archive:
        slopes = archive["weights"]
    with threadpool_limits(1):
        for i, seed in enumerate(SEEDS):
            scores = test @ slopes[i][:, TARGET_COLUMNS]
            ranks = np.stack([np.lexsort((held["ids"], -s)) for s in scores.T]).astype(
                np.int32
            )
            counts = shortlist_hits(gold, ranks, block, copies)
            selected = [
                local[i],
                pooled[i],
                TARGETS.index("raw"),
                TARGETS.index("cens_log20%"),
            ]
            totals += counts[:, selected] * weights[:, i, None]
            rows.append(
                (
                    source,
                    marker,
                    seed,
                    TARGETS[local[i]],
                    TARGETS[pooled[i]],
                    ties[i],
                    *counts[0],
                    *counts[0, selected[:2]],
                )
            )
    return totals, rows


def summarize(totals, cases, out):
    means = totals.mean(axis=1)
    delta = (means[:, :, [0]] - means[:, :, 1:]).transpose(1, 0, 2)
    lo, hi = family_bounds(delta.reshape(N_BOOT + 1, -1))
    labels = pd.MultiIndex.from_product(
        [(0, 1), RULES[1:]], names=["source", "control"]
    )
    pd.DataFrame(
        {
            "local_hits": np.repeat(means[:, 0, 0], len(RULES) - 1),
            "control_hits": means[:, 0, 1:].ravel(),
            "local_minus_control": delta[0].ravel(),
            "sim_lo": lo,
            "sim_hi": hi,
        },
        index=labels,
    ).to_csv(out / "choice.csv")

    counts = []
    for source, frame in cases.groupby("source"):
        for control in ("gate20%", "gate10%", "raw"):
            difference = frame["cens_log20%"] - frame[control]
            for unit, values in (
                ("marker_draw", difference),
                ("eight_marker_draw", difference.groupby(frame["draw"]).mean()),
            ):
                counts.append(
                    (
                        source,
                        control,
                        unit,
                        len(values),
                        (values > 0).sum(),
                        (values == 0).sum(),
                        (values < 0).sum(),
                        values.mean(),
                        values.median(),
                    )
                )
    pd.DataFrame(
        counts,
        columns=[
            "source",
            "control",
            "unit",
            "lists",
            "wins",
            "ties",
            "losses",
            "mean_difference",
            "median_difference",
        ],
    ).to_csv(out / "single_lists.csv", index=False)


def run(inputs, out, jobs, previous):
    with open_bundle(inputs) as (root, markers), TemporaryDirectory() as scratch:
        heads = previous / "heads" if previous else Path(scratch)
        tasks = [(root, heads, b, j) for b in range(2) for j in range(len(markers))]
        with ProcessPoolExecutor(jobs) as pool:
            if previous:
                hashes = json.loads((previous / "lock.json").read_text())["heads"]
                for _, _, b, j in tasks:
                    path = heads / f"b{b}_m{j}.npz"
                    if sha(path) != hashes[path.name]:
                        raise ValueError(f"Source fit checksum failed for {path.name}")
            else:
                list(pool.map(prepare, tasks))
            assessments = []
            for b in range(2):
                utility = []
                for j in range(len(markers)):
                    with np.load(heads / f"b{b}_m{j}.npz") as archive:
                        utility.append(
                            archive["utility"][:, TARGET_COLUMNS[: len(CHOICE_TARGETS)]]
                        )
                local, ties = choose(np.stack(utility))
                pooled, _ = choose(np.mean(utility, axis=0))
                assessments.extend(
                    (root, heads, b, j, marker, pooled, local[j], ties[j])
                    for j, marker in enumerate(markers)
                )
            results = list(pool.map(assess, assessments))
    cases = pd.DataFrame(
        [row for _, rows in results for row in rows],
        columns=[
            "source",
            "marker",
            "draw",
            "local_choice",
            "pooled_choice",
            "local_tied",
            *TARGETS,
            "local_hits",
            "pooled_hits",
        ],
    )
    totals = np.stack([values for values, _ in results]).reshape(
        2, len(markers), N_BOOT + 1, len(RULES)
    )
    out.mkdir(parents=True, exist_ok=True)
    cases.to_csv(out / "lists.csv", index=False)
    summarize(totals, cases, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--screen-rules",
        type=Path,
        help="Reuse verified source fits from checks.screen_rules",
    )
    args = parser.parse_args()
    run(args.inputs, args.out, args.jobs, args.screen_rules)
