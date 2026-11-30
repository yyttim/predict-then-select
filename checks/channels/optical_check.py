"""Test the two-stratum decision model on a label-blind split of actual cell images."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .grade_channel import correct_probability

N = (16, 64, 256)
M = 64
Q = (0.20, 0.01)
R = 10000


def observed_high(y):
    threshold = np.sort(y)[-int(np.ceil(0.10 * len(y)))]
    result = y >= threshold
    assert result.sum() == int(np.ceil(0.10 * len(y)))
    return result


def codes(y, c, bound):
    gate = (y >= c).astype(int)
    excess = np.maximum(0.0, np.log(np.maximum(y, 1e-3)) - np.log(c))
    return gate, np.clip(np.rint(M * excess / bound), 0, M).astype(int)


def frequencies(v, group, size):
    return np.stack(
        [
            np.bincount(v[group == flag], minlength=size) / np.sum(group == flag)
            for flag in (True, False)
        ]
    )


def field_inputs(z, b):
    with np.load(io.BytesIO(z.read(f"batch{b}_rows.npz"))) as f:
        return {k: f[k] for k in f.files}


def optics(z, b, t):
    return np.load(io.BytesIO(z.read(f"encoder{b}_batch{t}.npy")))[:, 0].copy()


def independent_training(rng, gate, grade, group, n):
    # The training values come only from the held spatial validation fields.
    selectors = []
    for flag in (True, False):
        cols = np.flatnonzero(group == flag)
        selected = rng.choice(cols, (R, n), replace=True)
        selectors.append((gate[selected].sum(axis=1), grade[selected].sum(axis=1)))
    dg = selectors[0][0] - selectors[1][0]
    dz = selectors[0][1] - selectors[1][1]
    return ((dz > 0) + 0.5 * (dz == 0)) - ((dg > 0) + 0.5 * (dg == 0))


def run(archive, out):
    out.mkdir(parents=True, exist_ok=True)
    design = {
        "strata": "High vs low first coordinate of the source-pretrained, source-cocktail PCA optical feature map, cut at the training-reference median of the unlabeled coordinate per marker. No feature or split search.",
        "reference": "Pre-existing source fitting blocks. Estimate conditional per-stratum grade distributions (log excess quantized 0-64 relative to source maximum) and top-tenth prevalence gap.",
        "prediction": "Exact independent group-sum convolution predicts expected top-96 hit gain without accessing validation fluorescence or any destination outcomes.",
        "training_check": "Draw n iid cells per stratum with replacement from held spatial source-validation blocks, using the frozen reference intensity thresholds. Share draws between targets. Other sample statistics are not estimated from these trials.",
        "external": "Every opposite-isolation cell with the same first-feature-coordinate split. Score with empirical top-tenth membership, uniform tie-breaking inside groups. Group sizes are allowed to shift. No individual is selected based on a test label.",
        "n_per_type": list(N),
        "upper_fraction": list(Q),
        "repetitions": R,
        "interpretation": "A two-bin optical learner and i.i.d. draws; does not predict the numerical curve of the 128-dimensional continuous readout.",
    }
    (out / "optical_design.json").write_text(json.dumps(design, indent=2) + "\n")
    specs = []
    with ZipFile(archive) as z:
        names = json.loads(z.read("manifest.json"))["markers"]
        for b in (0, 1):
            # Only pre-existing source fitting labels enter forecasts.
            row = field_inputs(z, b)
            axis = optics(z, b, b)
            for j, marker in enumerate(names):
                take = row["fit"] & (row["marker"] == j)
                y = row["fluorescence"][take]
                threshold = np.median(axis[take])
                group = axis[take] >= threshold
                h = observed_high(y)
                source_gap = h[group].mean() - h[~group].mean()
                for q in Q:
                    c = np.sort(y)[-int(np.ceil(q * len(y)))]
                    upper = np.log(y.max() / c)
                    gate, grade = codes(y, c, upper)
                    pm_b = frequencies(gate, group, 2)
                    pm_z = frequencies(grade, group, M + 1)
                    for n in N:
                        pb = correct_probability(pm_b, n)
                        pz = correct_probability(pm_z, n)
                        specs.append(
                            (
                                b,
                                j,
                                marker,
                                q,
                                n,
                                threshold,
                                c,
                                upper,
                                source_gap,
                                pb,
                                pz,
                                96 * source_gap * (pz - pb),
                            )
                        )
    fields = [
        "source",
        "marker_index",
        "marker",
        "q",
        "n_per_type",
        "split",
        "cutoff",
        "upper",
        "source_hit_gap",
        "prob_hi_binary",
        "prob_hi_quantitative",
        "forecast_extra_hits",
    ]
    forecast = pd.DataFrame(specs, columns=fields)
    forecast.to_csv(out / "optical_forecasts.csv", index=False)
    (out / "optical_lock.json").write_text(
        json.dumps(
            {
                "forecast_sha256": hashlib.sha256(
                    (out / "optical_forecasts.csv").read_bytes()
                ).hexdigest(),
                "design_sha256": hashlib.sha256(
                    (out / "optical_design.json").read_bytes()
                ).hexdigest(),
            },
            indent=2,
        )
        + "\n"
    )
    score = []
    with ZipFile(archive) as z:
        for b in (0, 1):
            records = field_inputs(z, b)
            external = field_inputs(z, 1 - b)
            sx, tx = optics(z, b, b), optics(z, b, 1 - b)
            for j, marker in enumerate(names):
                selected = forecast.query("source==@b and marker_index==@j")
                valid = ~records["fit"] & (records["marker"] == j)
                ref = records["fit"] & (records["marker"] == j)
                assert not np.intersect1d(
                    records["block"][valid], records["block"][ref]
                ).size
                u = external["marker"] == j
                selected_axis = selected.split.iloc[0]
                assert (selected.split == selected_axis).all()
                train_type = sx[valid] >= selected_axis
                test_type = tx[u] >= selected_axis
                target = observed_high(external["fluorescence"][u])
                gain = target[test_type].mean() - target[~test_type].mean()
                changed = min(96, len(target) - 96, test_type.sum(), (~test_type).sum())
                assert changed == 96
                for case in selected.itertuples():
                    gate, grade = codes(
                        records["fluorescence"][valid], case.cutoff, case.upper
                    )
                    rng = np.random.default_rng(
                        [8872026, b, j, int(case.q * 100), case.n_per_type]
                    )
                    trial = independent_training(
                        rng, gate, grade, train_type, case.n_per_type
                    )
                    exact = correct_probability(
                        frequencies(grade, train_type, M + 1), case.n_per_type
                    ) - correct_probability(
                        frequencies(gate, train_type, 2), case.n_per_type
                    )
                    se = trial.std(ddof=1) / np.sqrt(R)
                    # Near-certain rankings can yield zero discordances in 10,000 trials.
                    assert abs(trial.mean() - exact) <= 5 * se + 10 / R, (
                        b,
                        marker,
                        case.q,
                        case.n_per_type,
                        trial.mean(),
                        exact,
                        se,
                    )
                    score.append(
                        (
                            b,
                            j,
                            case.q,
                            case.n_per_type,
                            valid.sum(),
                            u.sum(),
                            test_type.sum(),
                            gain,
                            trial.mean(),
                            exact,
                            96 * gain * trial.mean(),
                            96 * gain * exact,
                        )
                    )
    actual = pd.DataFrame(
        score,
        columns=[
            "source",
            "marker_index",
            "q",
            "n_per_type",
            "validation_cells",
            "candidate_cells",
            "plus_cells",
            "target_hit_gap",
            "simulated_gain_in_plus_choices",
            "validation_gain_in_plus_choices",
            "simulated_extra_hits",
            "validation_extra_hits",
        ],
    )
    comparison = forecast.merge(
        actual, on=["source", "marker_index", "q", "n_per_type"], validate="one_to_one"
    )
    comparison.to_csv(out / "optical_validation.csv", index=False)
    summary = []
    for (q, n), v in comparison.groupby(["q", "n_per_type"]):
        observed = v.validation_extra_hits
        expected = v.forecast_extra_hits
        summary.append(
            (
                q,
                n,
                len(v),
                expected.mean(),
                observed.mean(),
                v.simulated_extra_hits.mean(),
                (np.sign(observed) == np.sign(expected)).sum(),
                spearmanr(expected, observed).statistic,
                (np.sign(v.source_hit_gap) == np.sign(v.target_hit_gap)).sum(),
            )
        )
    summary = pd.DataFrame(
        summary,
        columns=[
            "q",
            "n_per_type",
            "settings",
            "forecast_hits",
            "held_hits",
            "mc_held_hits",
            "same_sign",
            "spearman",
            "source_test_hit_orientation_agreement",
        ],
    )
    summary.to_csv(out / "optical_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.archive, args.out)
