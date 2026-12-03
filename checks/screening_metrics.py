"""Evaluate fluorescence targets and conventional objectives on matched 96-cell screens."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from checks.graded_support.study import label_targets
from checks.listwise_screen import ALL_METHODS, all_slopes
from reproduce import SEEDS, field_draw, open_bundle, read_marker, ridge_readouts

METHODS = ("broad_membership", "two_cutoffs", "upper_tail", "hit_membership", "raw")
METRICS = ("spearman", "auroc", "average_precision", "ndcg_at_96", "precision_at_96", "recall_at_96")


def hit_labels(fluorescence, ids):
    """Select the brightest tenth on a slide, breaking fluorescence ties by cell ID."""
    order = np.lexsort((ids, -fluorescence))
    hit = np.zeros(len(ids), dtype=bool)
    hit[order[: (len(ids) + 9) // 10]] = True
    return hit


def metrics(score, ids, hit, fluorescence_ranks, k=96):
    """Use the screen's ID tie-break for cutoff metrics and tied ranks for Spearman."""
    if not 0 < k <= len(score):
        raise ValueError("The screening quota must be within the candidate pool")
    order = np.lexsort((ids, -score))[:k]
    discount = 1 / np.log2(np.arange(2, k + 2))
    total_hits = hit.sum()
    selected = hit[order]
    ideal_dcg = discount[: min(k, total_hits)].sum()
    return np.array([
        np.corrcoef(fluorescence_ranks, rankdata(score))[0, 1],
        roc_auc_score(hit, score),
        average_precision_score(hit, score),
        selected @ discount / ideal_dcg,
        selected.mean(),
        selected.sum() / total_hits,
    ])


def screen_marker(task):
    root, marker = task
    x, train = read_marker(root, 1, marker)
    test, held = read_marker(root, 0, marker)
    x, test = x[:, :128], test[:, :128]
    ids = held["ids"]
    hit = hit_labels(held["fluorescence"], ids)
    ranks = rankdata(held["fluorescence"])
    target_results, objective_results = [], []
    with threadpool_limits(1):
        for seed in SEEDS:
            take, folds = field_draw(train, seed, marker)
            y = train["fluorescence"][take]
            broad, nested, excess = label_targets(y).T
            labels = np.column_stack((broad, nested, excess, nested - broad, y))
            coefficients, _ = ridge_readouts(x[take], labels, folds)
            targets = test @ coefficients
            objectives = test @ all_slopes(x[take], y, folds)
            target_results.append([metrics(s, ids, hit, ranks) for s in targets.T])
            objective_results.append([metrics(s, ids, hit, ranks) for s in objectives.T])
    return np.mean(target_results, axis=0), np.mean(objective_results, axis=0)


def write_panel(marker_means, methods, path):
    summary = pd.DataFrame(np.mean(marker_means, axis=0), columns=METRICS)
    summary.insert(0, "method", methods)
    path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(path, index=False, float_format="%.9g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    with open_bundle(args.inputs) as (root, markers), ProcessPoolExecutor(args.jobs) as pool:
        by_marker = list(pool.map(screen_marker, [(root, i) for i in range(len(markers))]))
    targets, objectives = zip(*by_marker, strict=True)
    write_panel(targets, METHODS, args.out / "screening_metrics.csv")
    write_panel(objectives, ALL_METHODS, args.out / "objective_families" / "screening_metrics.csv")


if __name__ == "__main__":
    main()
