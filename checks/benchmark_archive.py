"""Aggregate archived RankSVM and LambdaMART lists against matched regression."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

KEYS = ["screen", "budget", "held_unit", "marker", "draw"]
MEMBERS = {
    "linear.csv": {"rank_svm_hits": "RankSVM", "upper_rank_svm_hits": "RankSVM20"},
    "trees.csv": {"lambda_mart_hits": "LambdaMART"},
}


def summarize(archive: Path) -> pd.DataFrame:
    tables = []
    expected_groups = None
    with ZipFile(archive) as source:
        for member, methods in MEMBERS.items():
            with source.open(member) as stream:
                fits = pd.read_csv(stream, dtype={"budget": str})
            counts = fits[["regression_hits", *methods]]
            if fits.duplicated(KEYS).any() or not counts.ge(0).all().all() or not counts.le(96).all().all():
                raise ValueError(f"Invalid paired list counts in {member}")
            groups = set(fits[["screen", "budget", "held_unit", "marker"]].itertuples(index=False, name=None))
            if expected_groups is None:
                expected_groups = groups
            if not groups or groups != expected_groups:
                raise ValueError(f"Inconsistent screen, budget or marker sets in {member}")

            # An exhausted marker may have only one fit at a nominal partial budget.
            markers = fits.groupby(KEYS[:-1])[counts.columns].mean()
            units = markers.groupby(["screen", "budget", "held_unit"]).mean()
            means = units.groupby(["screen", "budget"]).mean().reset_index()
            for column, method in methods.items():
                one = means[["screen", "budget", "regression_hits", column]].rename(columns={column: "ranker_hits"}).copy()
                one["ranker"] = method
                one["gain_per_96"] = one["ranker_hits"] - one["regression_hits"]
                tables.append(one)
    result = pd.concat(tables, ignore_index=True)
    budget_order = pd.to_numeric(result["budget"], errors="coerce").fillna(float("inf"))
    result = result.assign(budget_order=budget_order).sort_values(["screen", "budget_order", "ranker"])
    return result[["screen", "budget", "ranker", "regression_hits", "ranker_hits", "gain_per_96"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=Path("ranking-controls.csv"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    summarize(args.archive).to_csv(args.out, index=False, float_format="%.8g")


if __name__ == "__main__":
    main()
