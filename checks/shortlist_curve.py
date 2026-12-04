"""Evaluate nested image shortlists on the 64-field, 128-component screen."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from checks.capacity import pool_cutoffs, ranked_precision
from checks.field_upper_tail import ABLATION_METHODS, field_ablation_slopes
from checks.listmle import listmle_readout
from checks.listwise_screen import ALL_METHODS, all_slopes
from checks.screening_metrics import METRICS, metrics
from reproduce import SEEDS, family_bounds, field_draw, open_bundle, paired_resamples, read_marker


QUOTAS = np.arange(1, 385)
ANCHORS = (48, 96, 192)
CURVE_CONTROLS = (*ALL_METHODS, "ListMLE", "raw_adjusted")
METHODS = (*CURVE_CONTROLS, "field_upper_tail", "raw_fully_centered")
STANDARD_CONTROLS = ("raw", "classify10", "RankNet", "ListNet", "ListMLE", "Z20")


def precision_curve(ranked, hit, max_k):
    """Return the precision (%) for each method at every prefix from one to max_k."""
    if not 1 <= max_k <= len(hit):
        raise ValueError("The shortlist must fit within the candidate pool")
    selected = hit[ranked[:, :max_k]]
    return 100 * selected.cumsum(axis=1) / np.arange(1, max_k + 1)


def marker_curves(task):
    root, marker = task
    x, train = read_marker(root, 1, marker)
    xt, held = read_marker(root, 0, marker)
    x, xt = x[:, :128], xt[:, :128]
    gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
    truth_rank = np.argsort(gold).astype(np.int32)
    hit = truth_rank < (len(gold) + 9) // 10
    fluorescence_ranks = rankdata(held["fluorescence"])
    mle_metrics = np.zeros(len(METRICS))
    block, draws, weights = paired_resamples(held, 1, marker, len(SEEDS))
    _, boundary, remaining = pool_cutoffs(gold, block, draws)
    quotas = np.tile(np.asarray(ANCHORS, dtype=np.int32), (len(draws), 1))
    curve = np.zeros((len(METHODS), len(QUOTAS)))
    bootstrap = np.zeros((len(draws), len(METHODS), len(ANCHORS)))

    with threadpool_limits(1):
        for i, seed in enumerate(SEEDS):
            fit, folds = field_draw(train, seed, marker)
            y, fields = train["fluorescence"][fit], train["field"][fit]
            conventional = all_slopes(x[fit], y, folds)
            mle, _ = listmle_readout(x[fit], y, train["ids"][fit], folds)
            ablations = field_ablation_slopes(x[fit], y, fields, folds, full_centering=True)
            adjusted = ablations[:, [ABLATION_METHODS.index("raw_adjusted"),
                                      ABLATION_METHODS.index("adjusted"), -1]]
            scores = xt @ np.column_stack((conventional, mle, adjusted))
            mle_metrics += metrics(scores[:, METHODS.index("ListMLE")], held["ids"], hit, fluorescence_ranks)
            order = np.stack([np.lexsort((held["ids"], -s)) for s in scores.T])
            curve += precision_curve(order, hit, QUOTAS[-1])
            sampled = ranked_precision(block[order], truth_rank[order], draws, quotas, boundary, remaining)
            bootstrap += weights[:, i, None, None] * sampled
    return curve / len(SEEDS), bootstrap, mle_metrics / len(SEEDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    with open_bundle(args.inputs) as (root, markers), ProcessPoolExecutor(args.jobs) as pool:
        curves, samples, mle_rows = zip(*pool.map(marker_curves, [(root, m) for m in range(len(markers))]))
    precision = np.mean(curves, axis=0)
    bootstrap = np.mean(samples, axis=0)
    np.testing.assert_allclose(precision[:, np.asarray(ANCHORS) - 1], bootstrap[0])
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(precision.T, columns=METHODS, index=pd.Index(QUOTAS, name="k")).to_csv(
        args.out / "shortlist_curve.csv", float_format="%.10g"
    )

    proposed = METHODS.index("field_upper_tail")
    differences = bootstrap[:, [proposed], :] - bootstrap[:, [METHODS.index(m) for m in CURVE_CONTROLS], :]
    flat = differences.reshape(len(bootstrap), -1)
    lo, hi = family_bounds(flat)
    intervals = pd.DataFrame(
        [(k, method) for method in CURVE_CONTROLS for k in ANCHORS], columns=["k", "baseline"]
    )
    intervals["gain_pp"], intervals["lo_pp"], intervals["hi_pp"] = flat[0], lo, hi
    intervals.to_csv(args.out / "shortlist_contrasts.csv", index=False, float_format="%.10g")

    mean_metrics = pd.DataFrame(mle_rows, index=pd.Index(markers, name="marker"), columns=METRICS)
    mean_metrics.loc["mean"] = mean_metrics.mean()
    mean_metrics.to_csv(args.out / "listmle_metrics.csv", float_format="%.10g")

    counts = bootstrap[:, :, ANCHORS.index(96)] * (96 / 100)
    baseline = counts[:, [METHODS.index(m) for m in STANDARD_CONTROLS]]
    gains = counts[:, [proposed]] - baseline
    lo, hi = family_bounds(gains)
    pd.DataFrame({
        "baseline": STANDARD_CONTROLS, "adjusted_hits": counts[0, proposed], "baseline_hits": baseline[0],
        "gain": gains[0], "lo": lo, "hi": hi,
    }).to_csv(args.out / "standard_contrasts.csv", index=False, float_format="%.10g")

    pairs = [("raw_fully_centered", "raw"), ("raw_adjusted", "raw_fully_centered"), ("raw_adjusted", "raw")]
    gains = np.column_stack([counts[:, METHODS.index(a)] - counts[:, METHODS.index(b)] for a, b in pairs])
    lo, hi = family_bounds(gains)
    centering = pd.DataFrame(pairs, columns=["method", "reference"])
    centering["gain"], centering["lo"], centering["hi"] = gains[0], lo, hi
    centering.to_csv(args.out / "centering_contrasts.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
