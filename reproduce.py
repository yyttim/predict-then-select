"""Reproduce the fixed-feature cell-screening comparison from its input bundle."""

import argparse
import hashlib
import json
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from numba import njit
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

CUTOFFS = (20, 10, 5, 3, 2, 1)
PENALTIES = np.array([0.0005, 0.005, 0.05, 0.5])
N_BOOT = 1999
SEEDS = np.random.default_rng(5192026).choice(10_000_000, 40, replace=False) + 100000
INPUTS = [f"batch{b}_rows.npz" for b in (0, 1)] + [
    f"encoder{b}_batch{c}.npy" for b in (0, 1) for c in (0, 1)
]
METHODS = ["raw"] + [name for q in CUTOFFS for name in (f"gate{q}%", f"cens_log{q}%")]
COMPARISONS = (
    ("cens_log1%", "gate1%"),
    ("cens_log20%", "gate20%"),
    ("cens_log20%", "raw"),
)


@contextmanager
def open_bundle(path):
    with tempfile.TemporaryDirectory() as tmp:
        root = path if path.is_dir() else Path(tmp)
        if not path.is_dir():
            with ZipFile(path) as archive:
                for name in ["manifest.json", *INPUTS]:
                    with archive.open(name) as src, (root / name).open("wb") as dest:
                        shutil.copyfileobj(src, dest)
        meta = json.loads((root / "manifest.json").read_text())
        if meta["format"] != 1 or set(meta["sha256"]) != set(INPUTS):
            raise ValueError("Unrecognized screening input bundle")
        for name in INPUTS:
            with (root / name).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != meta["sha256"][name]:
                    raise ValueError(f"Input checksum failed for {name}")
        yield root, meta["markers"]


def read_marker(root, encoder, batch, marker):
    with np.load(root / f"batch{batch}_rows.npz") as rows:
        take = rows["marker"] == marker
        data = {
            k: rows[k][take] for k in ("ids", "fluorescence", "field", "block", "fit")
        }
    features = np.load(root / f"encoder{encoder}_batch{batch}.npy", mmap_mode="r")
    return features[take].astype(float), data


def ridge_readouts(x, labels, folds):
    error = np.zeros((len(PENALTIES), labels.shape[1]))
    for fold in (0, 1, 2, None):
        tr = np.ones(len(x), dtype=bool) if fold is None else folds != fold
        center = x[tr].mean(0)
        mean = labels[tr].mean(0)
        design = x[tr] - center
        eig, vec = eigh(design.T @ design / tr.sum(), check_finite=False)
        cov = vec.T @ (design.T @ (labels[tr] - mean) / tr.sum())
        if fold is None:
            penalty = PENALTIES[error.argmin(axis=0)]
            return vec @ (cov / (eig[:, None] + penalty)), penalty
        held = (x[~tr] - center) @ vec
        for k, penalty in enumerate(PENALTIES):
            prediction = held @ (cov / (eig[:, None] + penalty)) + mean
            error[k] += np.square(prediction - labels[~tr]).sum(0)


def fluorescence_targets(y):
    ordered = np.sort(y)
    log_y = np.log(np.maximum(y, 0.001))
    values = [y]
    for q in CUTOFFS:
        cut = ordered[-max(2, (len(y) * q + 99) // 100)]
        values.extend((y >= cut, np.maximum(0, log_y - np.log(max(cut, 0.001)))))
    return np.column_stack(values)


def field_draw(train, seed, marker_index, fields=64):
    rng = np.random.default_rng(seed + marker_index * 551)
    available = np.unique(train["field"][train["fit"]])
    sampled = (
        np.isin(train["field"], rng.permutation(available)[:fields]) & train["fit"]
    )
    groups = train["block"][sampled]
    folds = np.full(len(groups), -1)
    for k, part in enumerate(np.array_split(rng.permutation(np.unique(groups)), 3)):
        folds[np.isin(groups, part)] = k
    return sampled, folds


@njit
def shortlist_hits(gold, ranked, block, draws):
    """Count exact top-decile hits in each resampled 96-cell list."""
    size = np.bincount(block)
    truth = np.empty_like(gold)
    truth[gold] = np.arange(len(gold))
    hits = np.zeros((len(draws), len(ranked)), np.int32)
    for i, copies in enumerate(draws):
        left = ((size * copies).sum() + 9) // 10
        boundary = 0
        while copies[block[gold[boundary]]] < left:
            left -= copies[block[gold[boundary]]]
            boundary += 1
        for j, order in enumerate(ranked):
            slots = 96
            for cell in order:
                take = min(slots, copies[block[cell]])
                if truth[cell] < boundary:
                    hits[i, j] += take
                elif truth[cell] == boundary:
                    hits[i, j] += min(take, left)
                slots -= take
                if slots == 0:
                    break
    return hits


def paired_resamples(held, b, j, n_draws):
    levels, block = np.unique(held["block"], return_inverse=True)
    rg = np.random.default_rng(75011 + b * 919 + j)
    draws = rg.multinomial(len(levels), np.full(len(levels), 1 / len(levels)), N_BOOT)
    draws = np.vstack((np.ones(len(levels)), draws)).astype(np.int32)
    rg = np.random.default_rng(610231 + b)
    weights = rg.multinomial(n_draws, np.full(n_draws, 1 / n_draws), N_BOOT)
    weights = np.vstack((np.ones(n_draws), weights)) / n_draws
    return block.astype(np.int32), draws, weights


def marker_screen(task):
    root, b, j = task
    x, train = read_marker(root, b, b, j)
    test, held = read_marker(root, b, 1 - b, j)
    gold = np.lexsort((held["ids"], -held["fluorescence"])).astype(np.int32)
    high = np.zeros(len(gold), dtype=bool)
    high[gold[: (len(gold) + 9) // 10]] = True
    block, draws, weights = paired_resamples(held, b, j, len(SEEDS))
    total = np.zeros((1 + N_BOOT, 1 + 2 * len(CUTOFFS)))
    replacements = np.zeros((len(COMPARISONS), 3))
    with threadpool_limits(1):
        for i, seed in enumerate(SEEDS):
            sampled, folds = field_draw(train, seed, j)
            coef, _ = ridge_readouts(
                x[sampled], fluorescence_targets(train["fluorescence"][sampled]), folds
            )
            scores = test @ coef
            order = np.stack([np.lexsort((held["ids"], -v)) for v in scores.T]).astype(
                np.int32
            )
            total += weights[:, i, None] * shortlist_hits(gold, order, block, draws)
            chosen = dict(zip(METHODS, order[:, :96]))
            for pair, (method, control) in enumerate(COMPARISONS):
                entered = np.setdiff1d(
                    chosen[method], chosen[control], assume_unique=True
                )
                left = np.setdiff1d(chosen[control], chosen[method], assume_unique=True)
                replacements[pair] += (
                    len(entered),
                    high[entered].sum(),
                    high[left].sum(),
                )
    return total, replacements / len(SEEDS)


def family_bounds(values):
    """Simultaneous paired 95% bootstrap intervals for the supplied columns."""
    sd = values[1:].std(axis=0, ddof=1)
    deviation = abs((values[1:] - values[0]) / np.where(sd > 0, sd, 1))
    step = np.quantile(deviation.max(axis=1), 0.95) * sd
    return values[0] - step, values[0] + step


def marker_panels(wide, narrow, markers, out):
    """Check both endpoint gains and the interaction after omitting each marker pair."""
    if len(markers) != 8:
        return
    pairs = list(combinations(range(len(markers)), 2))
    keep = np.ones((len(pairs), len(markers)))
    for row, (first, second) in enumerate(pairs):
        keep[row, [first, second]] = 0
    keep /= len(markers) - 2

    records = []
    for label, values in (
        ("gain20", wide),
        ("gain1", narrow),
        ("interaction", wide - narrow),
    ):
        # Each bootstrap replicate keeps the original paired marker fits together.
        contrasts = np.einsum("pm,bmd->dbp", keep, values)
        table = contrasts.reshape(contrasts.shape[0], -1)
        low, high = family_bounds(table)
        for j, (first, second) in enumerate(pairs):
            for source in (0, 1):
                col = source * len(pairs) + j
                records.append(
                    (
                        source,
                        markers[first],
                        markers[second],
                        label,
                        table[0, col],
                        low[col],
                        high[col],
                    )
                )
    pd.DataFrame(
        records,
        columns=[
            "source",
            "omitted_1",
            "omitted_2",
            "contrast",
            "hits_per_96",
            "lo",
            "hi",
        ],
    ).to_csv(out / "six_marker_panels.csv", index=False)


def write_results(scores, replacements, markers, out):
    out.mkdir(parents=True, exist_ok=True)
    swap_rows = []
    for b in (0, 1):
        for (method, control), (count, entered, left) in zip(
            COMPARISONS, replacements[b].mean(axis=0)
        ):
            swap_rows.append((b, method, control, count, entered, left, entered - left))
    pd.DataFrame(
        swap_rows,
        columns=[
            "source",
            "method",
            "control",
            "exchanged",
            "high_entered",
            "high_left",
            "net_hits",
        ],
    ).to_csv(out / "shortlist_changes.csv", index=False)
    n = len(CUTOFFS)
    averages = scores.mean(axis=1)
    binary, intensity = averages[:, :, 1::2], averages[:, :, 2::2]
    changes = intensity - binary
    matrix = changes.transpose(1, 0, 2).reshape(N_BOOT + 1, -1)
    lower, upper = family_bounds(matrix)
    curves, details = [], []
    for b in (0, 1):
        for k, q in enumerate(CUTOFFS):
            col = b * n + k
            curves.append(
                (
                    b,
                    q,
                    binary[b, 0, k],
                    intensity[b, 0, k],
                    changes[b, 0, k],
                    lower[col],
                    upper[col],
                    averages[b, 0, 0],
                )
            )
            for j, marker in enumerate(markers):
                first, second = scores[b, j, 0, 1 + 2 * k : 3 + 2 * k]
                details.append(
                    (b, marker, q, first, second, second - first, scores[b, j, 0, 0])
                )
    pd.DataFrame(
        curves,
        columns=[
            "source",
            "upper_percent",
            "binary_hits",
            "quantitative_hits",
            "gain",
            "lo",
            "hi",
            "raw_hits",
        ],
    ).to_csv(out / "cutoff_curve.csv", index=False)
    pd.DataFrame(
        details,
        columns=[
            "source",
            "marker",
            "upper_percent",
            "binary_hits",
            "quantitative_hits",
            "gain",
            "raw_hits",
        ],
    ).to_csv(out / "marker_curve.csv", index=False)
    # Widen the training gate at fixed encoding on the same resampled lists.
    broad, hit_fraction = CUTOFFS.index(20), CUTOFFS.index(10)
    binary_change = binary[:, :, broad] - binary[:, :, hit_fraction]
    graded_change = intensity[:, :, broad] - intensity[:, :, hit_fraction]
    width = np.stack(
        (binary_change, graded_change, graded_change - binary_change), axis=-1
    )
    width = width.transpose(1, 0, 2).reshape(N_BOOT + 1, 6)
    lo, hi = family_bounds(width)
    pd.DataFrame(
        {
            "source": np.repeat([0, 1], 3),
            "contrast": ["binary", "graded", "graded_minus_binary"] * 2,
            "hits_per_96": width[0],
            "lo": lo,
            "hi": hi,
        }
    ).to_csv(out / "gate_width.csv", index=False)

    by_marker = scores[:, :, :, 2::2] - scores[:, :, :, 1::2]
    wide, narrow = by_marker[..., 0], by_marker[..., -1]
    marker_panels(wide, narrow, markers, out)
    marker_effect = wide - narrow
    flat = marker_effect.transpose(2, 0, 1).reshape(N_BOOT + 1, -1)
    lo, hi = family_bounds(flat)
    pd.DataFrame(
        {
            "source": np.repeat([0, 1], len(markers)),
            "marker": np.tile(markers, 2),
            "gain_at_20pct": wide[:, :, 0].ravel(),
            "gain_at_1pct": narrow[:, :, 0].ravel(),
            "change": flat[0],
            "lo": lo,
            "hi": hi,
        }
    ).sort_values(["source", "marker"]).to_csv(out / "markers.csv", index=False)

    interaction = (changes[:, :, 0] - changes[:, :, -1]).T
    lo, hi = family_bounds(interaction)
    pd.DataFrame(
        {"source": [0, 1], "estimate": interaction[0], "lo": lo, "hi": hi}
    ).to_csv(out / "interaction.csv", index=False)
    references = np.stack(
        (
            intensity[:, :, 0] - averages[:, :, 0],
            intensity[:, :, 0] - binary[:, :, CUTOFFS.index(10)],
        ),
        axis=2,
    )
    differences = references.transpose(1, 0, 2).reshape(N_BOOT + 1, -1)
    lo, hi = family_bounds(differences)
    cols = [
        (b, label)
        for b in (0, 1)
        for label in ("raw fluorescence", "top-decile binary")
    ]
    pd.DataFrame(
        [(*key, differences[0, i], lo[i], hi[i]) for i, key in enumerate(cols)],
        columns=["source", "control", "gain", "lo", "hi"],
    ).to_csv(out / "baselines.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs", type=Path, help="screening inputs ZIP or extracted directory"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reproduced"),
        help="directory for result tables",
    )
    parser.add_argument(
        "--jobs", type=int, default=2, help="number of independent marker processes"
    )
    args = parser.parse_args()
    with open_bundle(args.inputs) as (root, markers):
        tasks = [(root, b, j) for b in (0, 1) for j in range(len(markers))]
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            fitted, changes = zip(*pool.map(marker_screen, tasks))
    scores = np.stack(fitted).reshape(2, len(markers), N_BOOT + 1, -1)
    replacements = np.stack(changes).reshape(2, len(markers), len(COMPARISONS), 3)
    write_results(scores, replacements, markers, args.out)
    print(f"Wrote the screening results to {args.out.resolve()}")
