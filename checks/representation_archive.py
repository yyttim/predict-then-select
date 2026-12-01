"""Recount full-field ListNet comparisons across frozen image representations."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from reproduce import family_bounds


def full_interval(gaps):
    # All original budgets and both directions enter the simultaneous bound
    # when the input includes a budget axis. Only all-field fits are reported.
    low, high = family_bounds(gaps.reshape(len(gaps), -1))
    point = gaps[0]
    low, high = low.reshape(point.shape), high.reshape(point.shape)
    if point.ndim == 2:
        return point[:, -1], low[:, -1], high[:, -1]
    return point, low, high


def summarize(archive):
    with ZipFile(archive) as source:
        meta = json.loads(source.read("provenance.json"))
        with source.open("full_field_fits.csv") as stream:
            fits = pd.read_csv(stream)
        with np.load(io.BytesIO(source.read("resamples.npz")), allow_pickle=False) as samples:
            counts = samples["full_hit_sums"] / len(meta["marker_labels"])
            draws = meta["nfitting_draws_when_partial"]
            rank_gaps = samples["rank_gain_sums"] / (len(meta["marker_labels"]) * draws)

    reps, methods = meta["representations"], meta["methods"]
    if meta["budgets"][-1] != -1 or fits.duplicated(["representation", "source", "marker", "method"]).any():
        raise ValueError("Unexpected budget order or duplicate full-field fit")
    rank, ordinal = methods.index("ListNet"), methods.index("ordinal_ridge")
    ordinal_gaps = counts[:, :, :, rank] - counts[:, :, :, ordinal]
    full_means = fits.groupby(["representation", "source", "method"]).hits.mean()
    rows = []
    for i, representation in enumerate(reps):
        raw_gap, raw_lo, raw_hi = full_interval(rank_gaps[i])
        grade_gap, grade_lo, grade_hi = full_interval(ordinal_gaps[i])
        for side in (0, 1):
            observed = full_means.loc[representation, side].reindex(methods)
            np.testing.assert_allclose(observed, counts[i, 0, side])
            np.testing.assert_allclose(observed["ListNet"] - observed["raw"], raw_gap[side])
            rows.append((representation, side, *observed, raw_gap[side], raw_lo[side],
                         raw_hi[side], grade_gap[side], grade_lo[side], grade_hi[side]))

    contrasts = []
    for left, right in [
        ("trained", "initial-42"), ("quarter", "initial-42"), ("trained", "quarter"),
        ("trained", "initial-73"), ("trained", "pixels"),
    ]:
        i, j = reps.index(left), reps.index(right)
        for control, gaps in [("raw", rank_gaps), ("ordinal_ridge", ordinal_gaps)]:
            point, low, high = full_interval(gaps[i] - gaps[j])
            for side in (0, 1):
                contrasts.append((left, right, side, control, point[side], low[side], high[side]))
    return (
        pd.DataFrame(rows, columns=[
            "representation", "source", *methods, "listnet_minus_raw", "raw_lo", "raw_hi",
            "listnet_minus_ordinal", "ordinal_lo", "ordinal_hi",
        ]),
        pd.DataFrame(contrasts, columns=[
            "representation", "reference", "source", "control", "change_in_listnet_gain", "lo", "hi",
        ]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=Path("representation-controls"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    yields, changes = summarize(args.archive)
    yields.to_csv(args.out / "full_fields.csv", index=False, float_format="%.8g")
    changes.to_csv(args.out / "interactions.csv", index=False, float_format="%.8g")


if __name__ == "__main__":
    main()
