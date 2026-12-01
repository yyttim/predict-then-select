"""Refit both waveform eligibility rules and compare fixed optical training targets."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from study import TEST, TRAIN, features, score, train
from threadpoolctl import threadpool_limits


def summarize(results, eligibility):
    lists = pd.read_csv(results / "lists.csv").query("budget == 400")
    totals = lists.groupby(["sample", "method"]).hits.mean().unstack()
    effects = pd.read_csv(results / "effects.csv").query(
        "budget == 400 and marker == 'both' and contrast == 'wide_minus_raw'"
    )
    intervals = effects.set_index("sample")
    rows = []
    for sample in TEST:
        hits = totals.loc[sample]
        delta = hits.grade20 - hits.raw
        np.testing.assert_allclose(delta, intervals.loc[sample, "estimate"])
        rows.append(
            {
                "sample": sample,
                "eligibility": eligibility,
                "source_events": sum(
                    np.count_nonzero(np.load(results / f"{stem}_recorded.npy"))
                    for stem in TRAIN
                ),
                "held_events": np.count_nonzero(
                    np.load(results / f"{sample}_recorded.npy")
                ),
                "raw": hits.raw,
                "binary20": hits.binary20,
                "grade20": hits.grade20,
                "binary1": hits.binary1,
                "grade1": hits.grade1,
                "grade20_minus_binary20": hits.grade20 - hits.binary20,
                "grade1_minus_binary1": hits.grade1 - hits.binary1,
                "grade20_minus_raw": delta,
                "grade20_minus_raw_lo": intervals.loc[sample, "lo"],
                "grade20_minus_raw_hi": intervals.loc[sample, "hi"],
            }
        )
    return rows


def compare(raw, out):
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        recorded = Path(tmp) / "recorded"
        all_events = Path(tmp) / "all_events"
        recorded.mkdir()
        all_events.mkdir()
        features(raw, recorded)
        for stem in (*TRAIN, *TEST):
            # Both analyses use the same source-only representation of every image.
            feature_file = f"{stem}_features.npy"
            shutil.copyfile(recorded / feature_file, all_events / feature_file)
            mask_file = f"{stem}_recorded.npy"
            mask = np.load(recorded / mask_file)
            np.save(all_events / mask_file, np.ones_like(mask))

        rows = []
        for directory in (all_events, recorded):
            train(raw, directory)
            score(raw, directory)
            rows.extend(summarize(directory, directory.name))
    table = pd.DataFrame(rows).round(6)
    table.to_csv(out / "waveform_sensitivity.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "raw", type=Path, help="Folder with the five original .rtdc files."
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(4):
        compare(args.raw, args.out)
