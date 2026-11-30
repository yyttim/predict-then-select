"""Verify score preservation under uniform thinning by exact subset enumeration."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from reproduce import (
    SEEDS,
    field_draw,
    fluorescence_targets,
    open_bundle,
    read_marker,
    ridge_readouts,
)


def enumeration(root):
    x, source = read_marker(root, 0, 0, 0)
    test, test_rows = read_marker(root, 0, 1, 0)
    sampled, folds = field_draw(source, SEEDS[0], 0)
    x, y = x[sampled], source["fluorescence"][sampled]
    gate, z = fluorescence_targets(y)[:, -2:].T
    hix = np.flatnonzero(gate)
    h = len(hix)
    assert h == 4
    _, penalty = ridge_readouts(x, gate[:, None], folds)
    x -= x.mean(0)
    system = x.T @ x + len(x) * penalty[0] * np.eye(x.shape[1])
    # The score difference cancels the unpenalized intercept.
    pair = test[0] - test[1]

    def margin(t):
        return float(pair @ solve(system, x.T @ t, assume_a="pos"))

    mean_z = z[hix].mean()
    margins = {}
    for m in range(2, h + 1):
        for subset in itertools.combinations(hix, m):
            idx = list(subset)
            t = gate.copy()
            t[idx] += (h - 1) / (m - 1) * (z[idx] - z[idx].mean()) / mean_z
            assert np.isclose(np.sum(t), np.sum(gate))
            margins[subset] = margin(t)
    full = margin(z / mean_z)
    report = {}
    error = 0.0
    for m in range(2, h + 1):
        v = [value for subset, value in margins.items() if len(subset) == m]
        np.testing.assert_allclose(np.mean(v), full, atol=1e-12)
        report[str(m)] = {
            "assignments": len(v),
            "mean": np.mean(v),
            "variance": np.var(v),
        }
        if m >= 3:
            for outer in itertools.combinations(hix, m):
                for inner in range(2, m):
                    mean = np.mean(
                        [margins[sub] for sub in itertools.combinations(outer, inner)]
                    )
                    error = max(error, abs(mean - margins[outer]))
    assert error < 1e-12
    assert report["2"]["variance"] > report["3"]["variance"] > report["4"]["variance"]
    return {
        "source": 0,
        "marker_index": 0,
        "seed": int(SEEDS[0]),
        "train_n": len(x),
        "upper_group_size": h,
        "candidate_ids": test_rows["ids"][:2].tolist(),
        "full_grade_margin": full,
        "nested_error": error,
        "subset_margins": report,
    }


def main(args):
    with threadpool_limits(1), open_bundle(args.inputs) as (root, _):
        check = enumeration(root)
    cases = pd.read_csv(args.out / "cases.csv")
    assert (
        len(cases) == 640
        and cases[["source", "marker_index", "seed"]].duplicated().sum() == 0
    )
    check["number_matched_fields"] = cases.selected_fields.unique().tolist()
    check["minimum_eligible_fields"] = int(cases.available_paired_fields.min())
    check["maximum_eligible_fields"] = int(cases.available_paired_fields.max())
    check["grade_counts"] = (
        cases.groupby("source")[["wide_positive", "assayed_extreme", "nonzero_extreme"]]
        .median()
        .to_dict()
    )
    check["source_fits"] = len(cases)
    data = Path(__file__).resolve().parents[2] / "data"
    primary = pd.read_csv(data / "cutoff_curve.csv").set_index(
        ["source", "upper_percent"]
    )
    macro = cases.groupby("source").mean(numeric_only=True)
    for b in (0, 1):
        np.testing.assert_allclose(
            macro.loc[b, ["binary20", "full20"]],
            primary.loc[(b, 20), ["binary_hits", "quantitative_hits"]],
            atol=1e-7,
        )
        np.testing.assert_allclose(
            macro.loc[b, "fixed_binary1"], primary.loc[(b, 1), "binary_hits"], atol=1e-7
        )
    for made, published in (
        (args.out / "contrasts.csv", "contrasts.csv"),
        (args.out / "markers.csv", "marker_means.csv"),
        (args.dose / "curve.csv", "thinning_curve.csv"),
    ):
        actual = pd.read_csv(made)
        reference = pd.read_csv(data / "graded_support" / published)
        pd.testing.assert_frame_equal(
            actual, reference, check_exact=False, rtol=1e-10, atol=1e-10
        )
    check["validated_tables"] = [
        "contrasts.csv",
        "marker_means.csv",
        "thinning_curve.csv",
    ]
    (args.out / "verification.json").write_text(json.dumps(check, indent=2) + "\n")
    print(json.dumps(check, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dose", type=Path, required=True)
    main(p.parse_args())
