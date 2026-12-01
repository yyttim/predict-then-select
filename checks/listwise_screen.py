"""Compare a listwise loss with squared error on the same ordinal fluorescence labels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh

from checks.listnet import listnet_readout, relevance_levels
from checks.objective_families import (
    CONVENTIONAL,
    DIMENSIONS,
    FIELD_BUDGETS,
    METHODS,
    family_slopes,
    screen,
)
from checks.ranksvm import fit_ranksvm
from reproduce import N_BOOT, PENALTIES, family_bounds, open_bundle

LISTWISE_METHODS = ("ordinal_ridge", "ListNet")
ALL_METHODS = (*METHODS, *LISTWISE_METHODS, "RankSVM", "RankSVM20")


def ordinal_slope(x, y, folds, penalties):
    """Select the ridge penalty by squared error on training-defined levels 0 to 3."""
    errors = np.zeros(len(penalties))
    for fold in [*np.unique(folds), None]:
        train = np.ones(len(x), dtype=bool) if fold is None else folds != fold
        levels = relevance_levels(y, y[train])
        center = x[train].mean(axis=0)
        mean = levels[train].mean()
        design = x[train] - center
        eig, vec = eigh(design.T @ design / train.sum(), check_finite=False)
        cov = vec.T @ (design.T @ (levels[train] - mean)) / train.sum()
        if fold is None:
            penalty = penalties[errors.argmin()]
            return vec @ (cov / (eig + penalty))
        val = (x[~train] - center) @ vec
        for j, penalty in enumerate(penalties):
            pred = val @ (cov / (eig + penalty)) + mean
            errors[j] += np.square(pred - levels[~train]).sum()
    raise ValueError("At least one source fold is required")


def listwise_slopes(x, y, folds):
    ordinal = ordinal_slope(x, y, folds, PENALTIES)
    ranker, _ = listnet_readout(x, y, folds, PENALTIES)
    return np.column_stack((ordinal, ranker))


def all_slopes(x, y, folds):
    ranksvm, _ = fit_ranksvm(x, y, folds)
    upper_ranksvm, _ = fit_ranksvm(x, y, folds, upper=True)
    return np.column_stack(
        (
            family_slopes(x, y, folds),
            listwise_slopes(x, y, folds),
            ranksvm,
            upper_ranksvm,
        )
    )


def screen_marker(task):
    return screen(task, methods=ALL_METHODS, fit=all_slopes)


def write_results(panel, out):
    """Simultaneous bounds cover the two transfers and all controls within a comparison."""
    out.mkdir(parents=True, exist_ok=True)
    yields, contrasts = [], []
    for b, budget in enumerate(FIELD_BUDGETS):
        for d, dim in enumerate(DIMENSIONS):
            cells = panel[:, :, b, d]
            for s in (0, 1):
                for m, method in enumerate(ALL_METHODS):
                    yields.append((s, budget, dim, method, cells[0, s, m]))
            for target, controls, best_name in (
                (
                    "ListNet",
                    ("raw", "classify10", "ordinal_ridge"),
                    "best_raw_or_classifier",
                ),
                (
                    "Z20",
                    (*CONVENTIONAL, "RankSVM", "ListNet"),
                    "best_baseline_including_listnet",
                ),
            ):
                gaps = (
                    cells[:, :, ALL_METHODS.index(target), None]
                    - cells[:, :, [ALL_METHODS.index(c) for c in controls]]
                )
                lower, upper = family_bounds(gaps.reshape(len(panel), -1))
                lower, upper = lower.reshape(2, -1), upper.reshape(2, -1)
                for s in (0, 1):
                    for j, control in enumerate(controls):
                        contrasts.append(
                            (
                                s,
                                budget,
                                dim,
                                target,
                                control,
                                control,
                                gaps[0, s, j],
                                lower[s, j],
                                upper[s, j],
                            )
                        )
                    # The same-label ridge fit diagnoses the loss; the raw/CE benchmark is separate.
                    n = 2 if target == "ListNet" else len(controls)
                    best = int(gaps[0, s, :n].argmin())
                    contrasts.append(
                        (
                            s,
                            budget,
                            dim,
                            target,
                            best_name,
                            controls[best],
                            gaps[0, s, best],
                            lower[s, :n].min(),
                            upper[s, :n].min(),
                        )
                    )
    relative = (
        panel[..., ALL_METHODS.index("ListNet")] - panel[..., ALL_METHODS.index("raw")]
    )
    low, high = (DIMENSIONS.index(d) for d in (8, 128))
    few = [FIELD_BUDGETS.index(b) for b in (16, 64)]
    full = FIELD_BUDGETS.index(-1)
    change_rows = []

    def compare(label, fields, lower_resource, higher_resource):
        change = lower_resource - higher_resource
        lo, hi = (
            v.reshape(2, -1) for v in family_bounds(change.reshape(len(panel), -1))
        )
        for s in (0, 1):
            for j, b in enumerate(fields):
                change_rows.append(
                    (
                        label,
                        s,
                        b,
                        lower_resource[0, s, j],
                        higher_resource[0, s, j],
                        change[0, s, j],
                        lo[s, j],
                        hi[s, j],
                    )
                )

    compare(
        "8_vs_128_at_same_budget",
        FIELD_BUDGETS,
        relative[..., low],
        relative[..., high],
    )
    for lo_dim, hi_dim in [(low, low), (low, high), (high, high)]:
        limited = relative[:, :, few, lo_dim]
        rest = np.broadcast_to(relative[:, :, full, hi_dim, None], limited.shape)
        compare(
            f"limited_{DIMENSIONS[lo_dim]}_vs_all_{DIMENSIONS[hi_dim]}",
            (16, 64),
            limited,
            rest,
        )
    pd.DataFrame(
        change_rows,
        columns=[
            "comparison",
            "source",
            "fields",
            "listnet_minus_raw_first",
            "listnet_minus_raw_second",
            "first_minus_second",
            "lo",
            "hi",
        ],
    ).to_csv(out / "listwise_resources.csv", index=False, float_format="%.8g")
    raw_index = ALL_METHODS.index("raw")
    classifier = ALL_METHODS.index("classify10")
    ranking = [ALL_METHODS.index(name) for name in ("RankNet", "RankSVM", "ListNet")]
    family_mean = (
        panel[..., raw_index] + panel[..., classifier] + panel[..., ranking].mean(-1)
    ) / 3
    method_mean = panel[..., [raw_index, classifier, *ranking]].mean(-1)
    capacity_rows = []
    indices = [FIELD_BUDGETS.index(b) for b in (16, 64, -1)]
    for name, score in (
        ("equal_families", family_mean),
        ("equal_methods", method_mean),
    ):
        component_gain = (score[..., high] - score[..., low])[:, :, indices]
        for label, fields, curve in [
            ("128_minus_8", (16, 64, -1), component_gain),
            (
                "dimension_gain_all_minus_limited",
                (16, 64),
                component_gain[:, :, -1, None] - component_gain[:, :, :2],
            ),
        ]:
            lo, hi = (
                v.reshape(2, -1) for v in family_bounds(curve.reshape(len(panel), -1))
            )
            for source in (0, 1):
                for j, budget in enumerate(fields):
                    capacity_rows.append(
                        (
                            name,
                            label,
                            source,
                            budget,
                            curve[0, source, j],
                            lo[source, j],
                            hi[source, j],
                        )
                    )
    pd.DataFrame(
        capacity_rows,
        columns=["average", "contrast", "source", "fields", "change", "lo", "hi"],
    ).to_csv(out / "listwise_capacity.csv", index=False, float_format="%.8g")
    keys = ["source", "fields", "components"]
    pd.DataFrame(yields, columns=[*keys, "method", "hits"]).to_csv(
        out / "listwise_yields.csv", index=False, float_format="%.8g"
    )
    pd.DataFrame(
        contrasts,
        columns=[*keys, "method", "comparison", "control", "gain", "lo", "hi"],
    ).to_csv(out / "listwise_contrasts.csv", index=False, float_format="%.8g")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("--out", type=Path, default=Path("listwise-screen"))
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    shape = (N_BOOT + 1, 2, len(FIELD_BUDGETS), len(DIMENSIONS), len(ALL_METHODS))
    panel = np.zeros(shape)
    with (
        open_bundle(args.inputs) as (root, markers),
        ProcessPoolExecutor(args.jobs) as pool,
    ):
        tasks = [
            (root, s, j, b)
            for b in FIELD_BUDGETS
            for s in (0, 1)
            for j in range(len(markers))
        ]
        for s, _, budget, counts, _ in pool.map(screen_marker, tasks):
            panel[:, s, FIELD_BUDGETS.index(budget)] += counts / len(markers)
    write_results(panel, args.out)


if __name__ == "__main__":
    main()
