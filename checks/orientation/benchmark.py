"""Reproduce the four-orientation readout comparison on 64 fields per marker."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from checks.decision.four_view_loss import fit_decision_readouts
from checks.orientation.encodings import (
    CONTRASTS,
    TARGETS,
    encodings,
    regression_labels,
)
from checks.orientation.rankers import RANKERS, fit_rankers
from checks.orientation.refit_controls import fit_listnet, fit_logistic
from checks.orientation.screen import fit, validate, view_bank
from reproduce import (
    SEEDS,
    family_bounds,
    field_draw,
    open_bundle,
    paired_resamples,
    shortlist_hits,
)


METHODS = (
    *TARGETS,
    "binary_10",
    "classify10",
    "listnet_grade",
    "listnet_bounded_excess",
    *RANKERS,
    "ramp_topk",
    "spo_uniform",
)

# The first eight rows match the table in Appendix B.
LABELS = {
    "raw": "Raw-intensity MSE",
    "log_excess20": "Upper-tail log-excess MSE",
    "listnet_bounded_excess": "ListNet, bounded log excess",
    "ListMLE20": "ListMLE, upper-tail order",
    "RankNet20": "RankNet, upper-tail order",
    "binary_10": "Hit-label MSE",
    "ramp_topk": "Precision-at-k ramp",
    "spo_uniform": "Tie-averaged SPO+",
    "full_log": "Log-intensity MSE",
    "binary20": "Upper-tail membership MSE",
    "ordinal": "Four-grade MSE",
    "raw_excess20": "Upper-tail raw-excess MSE",
    "classify10": "Top-decile logistic classifier",
    "listnet_grade": "ListNet, four grades",
    "ListMLE": "ListMLE, full order",
    "RankNet": "RankNet, full order",
    "RankSVM": "RankSVM, full order",
    "RankSVM20": "RankSVM, upper-tail order",
}


def constant_yield(pool_sizes, k=96):
    """Expected hits under uniform tie breaking in each resampled pool."""
    sizes = np.asarray(pool_sizes)
    return np.minimum(k, sizes) * ((sizes + 9) // 10) / sizes


def screen_marker(task):
    root, folder, marker, fields, ridge_only = task
    seeds = (103,) if fields is None else SEEDS
    with threadpool_limits(1):
        views, mean, source = view_bank(root, folder, 1, marker)
        held_views, candidates, held = view_bank(root, folder, 0, marker)
        del held_views
        gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
        blocks, draws, weights = paired_resamples(held, 1, marker, len(seeds))
        tied_hits = constant_yield(draws @ np.bincount(blocks))
        names = TARGETS if ridge_only else METHODS
        panel = np.zeros((len(draws), len(names)))
        for i, seed in enumerate(seeds):
            take, folds = field_draw(source, int(seed), marker, fields)
            rows = np.flatnonzero(take)
            y = source["fluorescence"][take]
            encoder = encodings if ridge_only else regression_labels
            _, slopes = fit(views, mean, rows, y, folds, encoder)
            if not ridge_only:
                selected_views = [v[take] for v in views]
                selected_mean = mean[take]
                decisions, *_ = fit_decision_readouts(
                    selected_views, selected_mean, y, folds, len(candidates)
                )
                logistic = fit_logistic(selected_views, selected_mean, y, folds)
                listnet = fit_listnet(selected_views, selected_mean, y, folds)
                rankers = fit_rankers(
                    selected_views, selected_mean, y, source["ids"][take], folds
                )
                slopes = np.column_stack(
                    (slopes, logistic, listnet, rankers, decisions)
                )

            scores = candidates @ slopes
            order = np.stack([np.lexsort((held["ids"], -s)) for s in scores.T]).astype(
                np.int32
            )
            hits = shortlist_hits(gold, order, blocks, draws).astype(float)
            if not ridge_only:
                # The decision losses can return a constant score for all candidates.
                flat = np.ptp(scores[:, -2:], axis=0) == 0
                for offset in np.flatnonzero(flat):
                    hits[:, len(names) - 2 + offset] = tied_hits
            panel += weights[:, i, None] * hits
    return panel


def calibration_maxima(encoding_panels):
    """Maximum absolute studentized deviation across the original 24 contrasts."""
    contrasts = np.column_stack(
        [
            panel[:, TARGETS.index(target)] - panel[:, TARGETS.index(control)]
            for panel in encoding_panels
            for target, control in CONTRASTS
        ]
    )
    spread = contrasts[1:].std(axis=0, ddof=1)
    scaled = (contrasts[1:] - contrasts[0]) / np.where(spread > 0, spread, 1.0)
    return np.abs(scaled).max(axis=1)


def write_results(out, panel, calibration):
    """Summarize paired draws; index zero is the observed eight-marker mean."""
    out.mkdir(parents=True, exist_ok=True)
    means = dict(zip(METHODS, panel[0], strict=True))
    table = pd.DataFrame(
        [
            (method, label, means[method], 100 * means[method] / 96)
            for method, label in LABELS.items()
        ],
        columns=["method", "readout", "hits_per_96", "precision_pct"],
    )
    table.to_csv(out / "readouts.csv", index=False, float_format="%.8g")

    deltas = (
        panel[:, METHODS.index("log_excess20")] - panel[:, METHODS.index("raw")]
    ) * (100 / 96)
    critical = np.quantile(calibration, 0.95)
    radius = critical * deltas[1:].std(ddof=1)
    interval = pd.DataFrame(
        [("log_excess20", "raw", deltas[0], deltas[0] - radius, deltas[0] + radius)],
        columns=["target", "control", "gain_pp", "lo_pp", "hi_pp"],
    )
    interval.to_csv(out / "upper_tail_contrast.csv", index=False, float_format="%.8g")

    # Hold the hit labels, quota and source folds fixed across the three losses.
    decision_methods = ("ramp_topk", "spo_uniform")
    baseline = panel[:, [METHODS.index("binary_10")]]
    selected = [METHODS.index(method) for method in decision_methods]
    gains = (panel[:, selected] - baseline) * (100 / 96)
    lower, upper = family_bounds(gains)
    pd.DataFrame(
        {
            "method": decision_methods,
            "reference": "binary_10",
            "gain_pp": gains[0],
            "lo_pp": lower,
            "hi_pp": upper,
        }
    ).to_csv(out / "decision_contrasts.csv", index=False, float_format="%.8g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("views", type=Path, help="Unpacked cell-screening-views.zip")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--recalibrate",
        action="store_true",
        help="Recompute the simultaneous multiplier from eight ridge contrasts at 16, 64 and all fields.",
    )
    args = parser.parse_args()
    with open_bundle(args.inputs) as (root, markers):
        validate(root, args.views)
        with ProcessPoolExecutor(args.jobs) as workers:
            primary = np.mean(
                list(
                    workers.map(
                        screen_marker,
                        [(root, args.views, i, 64, False) for i in range(len(markers))],
                    )
                ),
                axis=0,
            )
            if args.recalibrate:
                panels = [primary[:, : len(TARGETS)]]
                for fields in (16, None):
                    tasks = [
                        (root, args.views, i, fields, True) for i in range(len(markers))
                    ]
                    panels.append(
                        np.mean(list(workers.map(screen_marker, tasks)), axis=0)
                    )
                calibration = calibration_maxima(panels)
                args.out.mkdir(parents=True, exist_ok=True)
                np.save(args.out / "calibration.npy", calibration)
            else:
                default = (
                    Path(__file__).resolve().parents[2]
                    / "data/orientation/calibration.npy"
                )
                calibration = np.load(default, allow_pickle=False)
    write_results(args.out, primary, calibration)
    np.savez_compressed(args.out / "resamples.npz", hits=primary, methods=METHODS)


if __name__ == "__main__":
    main()
