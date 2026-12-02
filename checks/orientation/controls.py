"""Recount the four-view regression, classification and ranking controls from saved results."""

import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from reproduce import family_bounds

METHODS = ("raw", "classify10", "ListNet", "RankNet", "Z20")


def recount(archive, out):
    with ZipFile(archive) as z:
        with z.open("lists.csv") as src:
            lists = pd.read_csv(src)
        with np.load(BytesIO(z.read("paired_hits.npz"))) as saved:
            panel = saved["hits"]
            budgets = saved["fields"]
            if tuple(saved["methods"]) != METHODS:
                raise ValueError("Unknown method ordering")
    keys = ["source", "marker", "fields"]
    if (
        lists.duplicated([*keys, "seed"]).any()
        or not lists[list(METHODS)].isin(range(97)).all().all()
    ):
        raise ValueError("Invalid or duplicate list counts")
    sizes = lists.groupby(keys).size()
    if len(sizes) != 2 * 8 * len(budgets) or not np.array_equal(
        sizes, np.where(sizes.index.get_level_values("fields") == -1, 1, 40)
    ):
        raise ValueError(
            "Expected 40 source draws per marker at 16 and 64 fields, and one all-field fit"
        )
    if (
        panel.shape != (2000, 2, len(budgets), len(METHODS))
        or not np.isfinite(panel).all()
    ):
        raise ValueError("Invalid paired resamples")
    means = (
        lists.groupby(keys)[list(METHODS)].mean().groupby(["source", "fields"]).mean()
    )
    index = pd.MultiIndex.from_product([[0, 1], budgets], names=["source", "fields"])
    np.testing.assert_allclose(
        means.reindex(index).to_numpy().reshape(panel[0].shape),
        panel[0],
        rtol=0,
        atol=1e-10,
    )
    rows = []
    for k, b in enumerate(budgets):
        values = panel[:, :, k]
        diffs = values[:, :, -1:] - values[:, :, :-1]
        lo, hi = family_bounds(diffs.reshape(len(diffs), -1))
        lo = lo.reshape(diffs.shape[1:])
        hi = hi.reshape(diffs.shape[1:])
        for s in (0, 1):
            for j, c in enumerate(METHODS[:-1]):
                rows.append((s, b, c, c, diffs[0, s, j], lo[s, j], hi[s, j]))
            winner = diffs[0, s].argmin()
            rows.append(
                (
                    s,
                    b,
                    "best",
                    METHODS[winner],
                    diffs[0, s, winner],
                    lo[s].min(),
                    hi[s].min(),
                )
            )
    out.mkdir(parents=True, exist_ok=True)
    means.reindex(index).to_csv(out / "controls_yields.csv", float_format="%.8g")
    pd.DataFrame(
        rows,
        columns=[
            "source",
            "fields",
            "comparison",
            "control",
            "graded_minus_control",
            "lo",
            "hi",
        ],
    ).to_csv(out / "controls_contrasts.csv", index=False, float_format="%.8g")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    recount(args.archive, args.out)
