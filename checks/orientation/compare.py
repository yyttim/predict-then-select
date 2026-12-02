"""Compare marker-specific readouts on the same field samples and 96-cell screens."""

import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from reproduce import family_bounds

FIELDS = (16, 64, -1)
PROPOSED = "bag_log_excess20"
NAMES = {
    "raw": ("Regression", "Raw-intensity MSE"),
    "full_log": ("Regression", "Log-intensity MSE"),
    "ordinal": ("Regression", "Four-grade MSE"),
    "raw_excess20": ("Regression", "Upper-tail raw-excess MSE"),
    "log_excess20": ("Regression", "Upper-tail log-excess MSE"),
    "classify10": ("Classification", "Top-decile logistic classifier"),
    "RankNet": ("Pairwise ranking", "Full-order RankNet"),
    "RankNet20": ("Pairwise ranking", "RankNet, upper-tail order"),
    "RankSVM": ("Pairwise ranking", "Full-order RankSVM"),
    "RankSVM20": ("Pairwise ranking", "RankSVM, upper-tail order"),
    "ListMLE": ("Listwise ranking", "Full-order ListMLE"),
    "ListMLE20": ("Listwise ranking", "ListMLE, upper-tail order"),
    "RankNet_per_view": ("Pairwise ranking", "Full-order RankNet, separate orientation lists"),
    "ListNet_per_view": ("ListNet", "Four-grade ListNet, separate orientation lists"),
    "binary_10": ("Gate membership", "Top-decile membership MSE"),
    "binary_20": ("Gate membership", "Upper-tail membership MSE"),
    "two_gates": ("Regression", "Two-cutoff MSE"),
    "half_grade": ("Regression", "Half-strength upper-tail grades"),
    "percentile_excess": ("Regression", "Upper-tail percentile excess"),
    "ramp_topk": ("Decision loss", "Precision-at-k ramp"),
    "spo_uniform": ("Decision loss", "Tie-averaged binary SPO+"),
    "bag_raw": ("Field bootstrap", "Field-bootstrap raw-intensity MSE"),
    "bag_log_excess20": ("Field bootstrap", "Field-bootstrap log-excess MSE"),
    "bag_ordinal": ("Field bootstrap", "Field-bootstrap four-grade MSE"),
}
ENCODINGS = {
    "grade": "four grades",
    "percentile": "fluorescence percentile",
    "standard_log": "standardized log fluorescence",
    "percentile_mass": "percentile with matched upper-tail weight",
    "standard_log_mass": "log fluorescence with matched upper-tail weight",
    "bounded_excess": "bounded upper-tail log excess",
}
ALIASES = {
    "binary20": "binary_20", "binary10_ridge": "binary_10",
    "log_excess_20": "log_excess20", "Z20": "log_excess20",
    "ListNet": "listnet_grade", "mse_grade": "ordinal", "mse_raw": "raw", "mse_excess": "log_excess20",
}
INPUTS = (
    ("encodings/encoding_resamples.npz", "targets"),
    ("controls/paired_hits.npz", "methods"),
    ("listnet_targets/four_view_resamples.npz", "methods"),
    ("four_view_rankers/ranking_resamples.npz", "methods"),
    ("four_view_decision/decision_resamples.npz", "methods"),
    ("four_view_gates/gate_control_resamples.npz", "methods"),
    ("field_bootstrap/field_bootstrap_resamples.npz", "methods"),
)


def describe(method):
    if method in NAMES:
        return NAMES[method]
    for prefix, family, loss in (("listnet_", "ListNet", "ListNet"), ("mse_", "Regression", "MSE")):
        if method.startswith(prefix):
            return family, f"{loss} on {ENCODINGS[method.removeprefix(prefix)]}"
    for prefix, family, label in (("binary_", "Gate membership", "membership"), ("log_excess_", "Gate excess", "log excess")):
        if method.startswith(prefix):
            q = int(method.removeprefix(prefix))
            return family, f"Upper {q}% {label} MSE"
    raise ValueError(f"Unknown readout: {method}")


def add_panel(methods, path, labels):
    with np.load(path) as data:
        fields = data["fields"] if "fields" in data else data["settings"][:, 0]
        np.testing.assert_array_equal(fields, FIELDS)
        hits = data["hits"]
        if hits.ndim != 3 or hits.shape[2] != len(data[labels]):
            raise ValueError(f"Unexpected panel shape in {path.name}: {hits.shape}")
        for j, name in enumerate(data[labels]):
            key = ALIASES.get(name, str(name))
            if key in methods:
                # Duplicated controls verify score, draw, budget and bootstrap alignment.
                np.testing.assert_allclose(methods[key], hits[:, :, j], rtol=0, atol=1e-10, err_msg=key)
            else:
                describe(key)
                methods[key] = hits[:, :, j].copy()


def add_archived_fits(methods, path):
    """Additional fitted configurations, including readouts that share data across markers."""
    labels = {}
    with ZipFile(path) as archive:
        entries = pd.read_csv(archive.open("methods.csv")).set_index("method", verify_integrity=True)
        with np.load(BytesIO(archive.read("alternatives.npz"))) as data:
            np.testing.assert_array_equal(data["fields"], FIELDS)
            keys = data["methods"].tolist()
            if set(keys) != set(entries.index) or data["hits"].shape != (*methods["raw"].shape, len(keys)):
                raise ValueError("Archive labels do not match its paired screening outcomes")
            for i, key in enumerate(keys):
                values = data["hits"][:, :, i]
                if key in methods:
                    np.testing.assert_allclose(methods[key], values, rtol=0, atol=1e-10, err_msg=key)
                else:
                    methods[key] = values.copy()
                    row = entries.loc[key]
                    labels[key] = (row.family, row.readout, row.information)
    return labels


def comparison(methods, archive_labels=None):
    archive_labels = archive_labels or {}
    keys = list(methods)
    hits = np.stack([methods[k] for k in keys], axis=-1)
    precision = hits * (100 / 96)
    gaps = precision[:, :, [keys.index(PROPOSED)]] - precision
    bounds = family_bounds(gaps.reshape(len(gaps), -1))
    lower, upper = (bound.reshape(gaps.shape[1:]) for bound in bounds)
    records = []
    for f, budget in enumerate(FIELDS):
        for j in np.argsort(-hits[0, f], kind="stable"):
            key = keys[j]
            if key in archive_labels:
                family, label, information = archive_labels[key]
            else:
                family, label = describe(key)
                information = "marker"
            records.append((
                budget, family, key, label, information, precision[0, f, j],
                hits[0, f, j], gaps[0, f, j], lower[f, j], upper[f, j],
            ))
    return pd.DataFrame(records, columns=[
        "fields", "family", "method", "readout", "information", "precision_pct", "hits_per_96",
        "bagged_excess_minus_method_pp", "lo_pp", "hi_pp",
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Directory of refitted four-view experiments.")
    parser.add_argument("--alternatives", type=Path, required=True, help="Released archive of auxiliary fitted readouts.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    methods = {}
    for filename, name_field in INPUTS:
        add_panel(methods, args.results / filename, name_field)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    labels = add_archived_fits(methods, args.alternatives)
    comparison(methods, labels).to_csv(args.out, index=False, float_format="%.8g")


if __name__ == "__main__":
    main()
