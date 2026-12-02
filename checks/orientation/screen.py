"""Fit optical readouts to one or four orientations, then count paired held hits."""

import hashlib
import json

import numpy as np
from scipy.linalg import eigh

from checks.objective_families import targets
from reproduce import (
    PENALTIES,
    read_marker,
)

FIELDS = (16, 64, 256, 1024, -1)


def validate(root, views):
    info = json.loads((views / "manifest.json").read_text())
    original = json.loads((root / "manifest.json").read_text())
    with np.load(views / "identity_samples.npz") as probe:
        for b in (0, 1):
            name = f"batch{b}_rows.npz"
            if info["rows"][name] != original["sha256"][name]:
                raise ValueError(f"Cell order does not match for preparation {b}")
            key = f"encoder1_batch{b}"
            identity = np.load(root / f"{key}.npy", mmap_mode="r")
            rows = np.linspace(0, len(identity) - 1, 32, dtype=int)
            np.testing.assert_allclose(identity[rows], probe[key], atol=1e-4, rtol=4e-4)
    expected = {f"encoder1_batch{b}_flip{g}.npy" for b in (0, 1) for g in (1, 2, 3)}
    if set(info["sha256"]) != expected | {"identity_samples.npz"}:
        raise ValueError("Incomplete orientation feature bundle")
    for name, digest in info["sha256"].items():
        with (views / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Feature checksum failed for {name}")


def view_bank(root, folder, batch, marker):
    x, rows = read_marker(root, batch, marker)
    with np.load(root / f"batch{batch}_rows.npz") as f:
        take = f["marker"] == marker
    views = [x] + [
        np.load(folder / f"encoder1_batch{batch}_flip{g}.npy", mmap_mode="r")[
            take
        ].astype(float)
        for g in (1, 2, 3)
    ]
    return views, sum(views) / len(views), rows


def regression_targets(y, reference):
    return targets(y, reference)[0]


def fit(views, mean, rows, y, folds, encode=regression_targets):
    """Choose both ridge penalties by validation MSE on cell-level predictions."""
    weights, _ = fit_with_penalties(views, mean, rows, y, folds, encode)
    return weights


def fit_with_penalties(views, mean, rows, y, folds, encode=regression_targets):
    """Return the fitted slopes and their source-selected penalties."""
    full_labels = encode(y, y)
    errors = np.zeros((2, len(PENALTIES), full_labels.shape[1]))
    selected = []
    for f in [*np.unique(folds), None]:
        train = np.ones(len(y), bool) if f is None else folds != f
        take = rows[train]
        labels = full_labels if f is None else encode(y, y[train])
        response = labels[train]
        center_y = response.mean(0)
        weights = []
        for k, x in enumerate((views[0], mean)):
            center = x[take].mean(0)
            design = x[take] - center
            gram = design.T @ design / len(take)
            if k == 1:
                # Total covariance = covariance of cell means + within-cell covariance.
                residual = np.zeros_like(gram)
                for view in views:
                    deviations = view[take] - mean[take]
                    residual += deviations.T @ deviations
                gram += residual / (len(take) * len(views))
            eigen, vec = eigh(gram, check_finite=False)
            cov = vec.T @ (design.T @ (response - center_y) / len(take))
            if f is None:
                penalty = PENALTIES[errors[k].argmin(0)]
                selected.append(penalty)
                weights.append(vec @ (cov / (np.maximum(0, eigen[:, None]) + penalty)))
            else:
                val = (x[rows[~train]] - center) @ vec
                for j, penalty in enumerate(PENALTIES):
                    pred = (
                        val @ (cov / (np.maximum(0, eigen[:, None]) + penalty))
                        + center_y
                    )
                    errors[k, j] += np.square(pred - labels[~train]).sum(0)
    return weights, selected
