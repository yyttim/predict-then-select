"""Check the grade-permutation variance of centered ridge scores on a held pool."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, eigvalsh
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from permute_grades import shuffled_targets
from reproduce import (
    CUTOFFS,
    SEEDS,
    field_draw,
    fluorescence_targets,
    open_bundle,
    read_marker,
    ridge_readouts,
)


def shortlist_hits(scores, ids, high):
    """Count hits with the released global-ID tie break at the selection boundary."""
    result = np.empty(scores.shape[1], dtype=int)
    for j, values in enumerate(scores.T):
        cutoff = np.partition(values, -96)[-96]
        greater = values > cutoff
        tied = np.flatnonzero(values == cutoff)
        slots = 96 - greater.sum()
        chosen = tied if len(tied) == slots else tied[np.argsort(ids[tied])[:slots]]
        result[j] = high[greater].sum() + high[chosen].sum()
    return result


def marker(task):
    root, source, j = task
    x, train = read_marker(root, source, source, j)
    test_x, test = read_marker(root, source, 1 - source, j)
    test_centered = test_x - test_x.mean(axis=0)
    test_cov = test_centered.T @ test_centered / len(test_x)
    high = np.zeros(len(test_x), dtype=bool)
    ordered = np.lexsort((test["ids"], -test["fluorescence"]))
    high[ordered[: (len(high) + 9) // 10]] = True
    records = []
    with threadpool_limits(1):
        for seed in SEEDS:
            fit, fold = field_draw(train, seed, j)
            binary_and_grades = fluorescence_targets(train["fluorescence"][fit])
            design = x[fit] - x[fit].mean(axis=0)
            n = len(design)
            gram = design.T @ design
            spectrum = np.maximum(eigvalsh(gram), 0.0)
            for q in (20, 1):
                ix = 1 + 2 * CUTOFFS.index(q)
                binary, grade = binary_and_grades[:, ix : ix + 2].T
                pos = binary.astype(bool)
                _, penalties = ridge_readouts(design, binary[:, None], fold)
                penalty = penalties.item()
                system = cho_factor(gram + n * penalty * np.eye(gram.shape[0]))
                response = cho_solve(system, design[pos].T)
                response -= response.mean(axis=1, keepdims=True)
                z = grade[pos] / grade[pos].mean()
                variance = z.var(ddof=1)
                leverage = np.sum(response * (test_cov @ response))
                exact = variance * leverage
                rng = np.random.default_rng([19831, source, j, seed, q])
                targets = shuffled_targets(
                    binary, grade, train["field"][fit], rng, False
                )
                slopes = cho_solve(system, design.T @ targets)
                delta = slopes[:, 2:] - slopes[:, :1]
                np.testing.assert_allclose(delta.mean(axis=1), 0.0, atol=1e-10)
                empirical = np.sum(delta * (test_cov @ delta), axis=0).mean()
                binary_score_variance = slopes[:, 0] @ test_cov @ slopes[:, 0]
                shrinkage = spectrum / (spectrum + n * penalty)
                hits = shortlist_hits(test_x @ slopes, test["ids"], high)
                records.append(
                    (
                        source,
                        j,
                        seed,
                        q,
                        n,
                        pos.sum(),
                        penalty,
                        shrinkage.sum(),
                        shrinkage @ shrinkage,
                        variance,
                        leverage,
                        exact,
                        empirical,
                        binary_score_variance,
                        hits[0],
                        hits[2:].mean(),
                        hits[0] - hits[2:].mean(),
                    )
                )
    return records


def main(archive, out, jobs):
    with open_bundle(archive) as (root, names):
        tasks = [(root, b, j) for b in (0, 1) for j in range(len(names))]
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            rows = [row for group in pool.map(marker, tasks) for row in group]
    columns = [
        "source",
        "marker_index",
        "mask",
        "upper_percent",
        "n",
        "positive",
        "penalty",
        "effective_df",
        "variance_df",
        "positive_grade_variance",
        "grade_leverage",
        "exact_variance",
        "empirical_variance",
        "binary_score_variance",
        "binary_hits",
        "shuffled_hits",
        "lost_hits",
    ]
    data = pd.DataFrame(rows, columns=columns)
    data["marker"] = data.marker_index.map(dict(enumerate(names)))
    data["relative_variance"] = data.exact_variance / data.binary_score_variance
    data["relative_empirical"] = data.empirical_variance / data.binary_score_variance
    out.mkdir(parents=True, exist_ok=True)
    data.to_csv(out / "variance_cases.csv", index=False)
    summaries = []
    for (b, q), d in data.groupby(["source", "upper_percent"]):
        summaries.append(
            (
                b,
                q,
                len(d),
                d.exact_variance.mean(),
                d.empirical_variance.mean(),
                d.empirical_variance.mean() / d.exact_variance.mean(),
                np.corrcoef(d.exact_variance, d.empirical_variance)[0, 1],
                d.effective_df.median(),
                d.variance_df.median(),
                d.grade_leverage.median(),
                d.relative_variance.median(),
                d.lost_hits.mean(),
                spearmanr(d.relative_variance, d.lost_hits).statistic,
            )
        )
    summary = pd.DataFrame(
        summaries,
        columns=[
            "source",
            "upper_percent",
            "fits",
            "mean_exact",
            "mean_empirical",
            "empirical_over_exact",
            "pearson_exact_empirical",
            "median_effective_df",
            "median_variance_df",
            "median_grade_leverage",
            "median_relative_variance",
            "mean_lost_hits",
            "spearman_relative_variance_lost_hits",
        ],
    )
    summary.to_csv(out / "variance_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    arguments = parser.parse_args()
    main(arguments.archive, arguments.out, arguments.jobs)
