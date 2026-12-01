"""Recount source-validated and fixed-duration networks on identical held pools."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_refits import METHODS
from reproduce import METHODS as RIDGE_METHODS
from reproduce import (
    N_BOOT,
    SEEDS,
    family_bounds,
    field_draw,
    marker_screen,
    open_bundle,
    paired_resamples,
)
from verify_network import count_lists

DEFAULT_ORIGINAL = (
    Path(__file__).resolve().parents[2] / "data" / "network_shortlists.npz"
)


def ridge_reference(inputs, output, jobs):
    output.parent.mkdir(parents=True, exist_ok=True)
    with open_bundle(inputs) as (root, names):
        tasks = [(root, b, j) for b in range(2) for j in range(len(names))]
        with ProcessPoolExecutor(jobs) as pool:
            totals = [v for v, _ in pool.map(marker_screen, tasks)]
    columns = [RIDGE_METHODS.index(m) for m in METHODS]
    table = np.stack(totals)[..., columns].reshape(
        2, len(names), N_BOOT + 1, len(METHODS)
    )
    np.savez_compressed(
        output, yields=table, markers=names, methods=METHODS, masks=SEEDS
    )


def check_fold_counts(marker_data, names, fit, seed):
    records = []
    validation_ids = []
    for j, (data, marker) in enumerate(zip(marker_data, names, strict=True)):
        sampled, _ = field_draw(data, seed, j)
        valid = np.isin(data["block"][sampled], fit["validation_blocks"])
        y = data["fluorescence"][sampled]
        train = np.sort(y[~valid])
        validation_ids.append(data["ids"][sampled][valid])
        assert (
            len(train) == fit["train_counts"][j]
            and valid.sum() == fit["valid_counts"][j]
        )
        for h, q in enumerate((20, 1)):
            cut = train[-max(2, (len(train) * q + 99) // 100)]
            assert cut == fit["training_cutoffs"][j, h]
            records.append(
                (
                    str(marker),
                    q,
                    cut,
                    len(train),
                    valid.sum(),
                    (train >= cut).sum(),
                    (y[valid] >= cut).sum(),
                    (train > cut).sum(),
                    (y[valid] > cut).sum(),
                )
            )
    recovered = np.concatenate(validation_ids).astype("<i8").tobytes()
    assert hashlib.sha256(recovered).hexdigest() == str(fit["split"])
    return records


def pack(inputs, run, original, output):
    """Keep prefixes that fill every resampled list; epoch 20 points to released ranks."""
    arrays, curves, folds = {}, [], []
    with np.load(original) as past:
        markers = past["markers"]
        np.testing.assert_array_equal(past["masks"], SEEDS)
        np.testing.assert_array_equal(past["methods"], METHODS)
        arrays.update(masks=SEEDS, markers=markers, methods=METHODS)
        for b in (0, 1):
            with np.load(inputs / f"batch{b}_rows.npz") as source:
                rows = dict(source)
            marker_data = [
                {key: value[rows["marker"] == j] for key, value in rows.items()}
                for j in range(len(markers))
            ]
            with np.load(inputs / f"batch{1 - b}_rows.npz") as held:
                ids, tags, y, blocks = [
                    held[k] for k in ("ids", "marker", "fluorescence", "block")
                ]
            pools = [np.flatnonzero(tags == j) for j in range(len(markers))]
            choices = np.empty((len(SEEDS), len(METHODS)), dtype=int)
            tables = [[] for _ in markers]
            for i, seed in enumerate(SEEDS):
                split = None
                for h, method in enumerate(METHODS):
                    name = f"b{b}_d{i:02}_{method}.npz"
                    with (
                        np.load(run / "selection" / name) as fit,
                        np.load(run / "refit" / name) as final,
                    ):
                        chosen = int(fit["selected"])
                        assert (
                            int(final["selected"]) == chosen
                            and int(fit["seed"]) == int(final["seed"]) == seed
                        )
                        assert str(fit["split"]) == str(final["split"])
                        if split is None:
                            split = str(fit["split"])
                            folds.extend(
                                (b, i, int(seed), *row)
                                for row in check_fold_counts(
                                    marker_data, markers, fit, seed
                                )
                            )
                        assert split == str(fit["split"])
                        epochs, losses = fit["epochs"], fit["marker_losses"]
                        assert int(epochs[losses.mean(axis=1).argmin()]) == chosen
                        for epoch, per_marker in zip(epochs, losses, strict=True):
                            curves.append(
                                (
                                    b,
                                    i,
                                    int(seed),
                                    method,
                                    int(epoch),
                                    chosen,
                                    str(fit["split"]),
                                    *per_marker,
                                )
                            )
                        choices[i, h] = chosen
                        if chosen == 20:
                            assert bool(final["reuse_original"])
                            continue
                        assert not bool(final["reuse_original"])
                        np.testing.assert_array_equal(final["ids"], ids)
                        scores = final["scores"]
                        for j, idx in enumerate(pools):
                            assert len(idx) <= np.iinfo(np.uint16).max + 1
                            tables[j].append(
                                np.lexsort((ids[idx], -scores[idx])).astype(np.uint16)
                            )
            arrays[f"b{b}_selected_epochs"] = choices
            for j, idx in enumerate(pools):
                key = f"b{b}_a{j}_"
                groups, draws, _ = paired_resamples(
                    {"block": blocks[idx]}, b, j, len(SEEDS)
                )
                gold = np.lexsort((ids[idx], -y[idx])).astype(np.int32)
                np.testing.assert_array_equal(gold, past[key + "truth"])
                np.testing.assert_array_equal(groups, past[key + "groups"])
                if not tables[j]:
                    arrays[key + "rankings"] = np.empty((0, 96), np.uint16)
                    continue
                ranked = np.stack(tables[j])
                width = min(256, len(idx))
                while True:
                    prefix = np.ascontiguousarray(ranked[:, :width])
                    try:
                        counts = count_lists(gold, prefix, groups, draws)
                        break
                    except ValueError:
                        if width == len(idx):
                            raise
                        width = min(2 * width, len(idx))
                high = np.zeros(len(idx), bool)
                high[gold[: (len(idx) + 9) // 10]] = True
                np.testing.assert_array_equal(
                    counts[0], high[ranked[:, :96]].sum(axis=1)
                )
                arrays[key + "rankings"] = prefix
    np.savez_compressed(output / "shortlists.npz", **arrays)
    pd.DataFrame(
        curves,
        columns=[
            "source",
            "draw",
            "seed",
            "method",
            "epoch",
            "selected",
            "validation_ids_sha256",
            *markers,
        ],
    ).to_csv(output / "validation.csv", index=False)
    pd.DataFrame(
        folds,
        columns=[
            "source",
            "draw",
            "seed",
            "marker",
            "gate_percent",
            "inner_cutoff",
            "train_cells",
            "held_cells",
            "train_positive",
            "held_positive",
            "train_nonzero_excess",
            "held_nonzero_excess",
        ],
    ).to_csv(output / "source_folds.csv", index=False)


def intervals(rows, label, panel, keys):
    lower, upper = family_bounds(panel)
    rows.extend(
        (label, *key, panel[0, i], lower[i], upper[i]) for i, key in enumerate(keys)
    )


def report(original, archive, reference, out):
    labels = ("fixed_20", "source_validated")
    cases, yields, contrasts = [], [], []
    with (
        np.load(original) as past,
        np.load(archive) as selected,
        np.load(reference) as ridge,
    ):
        for key in ("markers", "methods", "masks"):
            np.testing.assert_array_equal(selected[key], past[key])
            np.testing.assert_array_equal(ridge[key], past[key])
        markers = past["markers"]
        all_scores = np.empty((2, 8, N_BOOT + 1, 2, len(METHODS)))
        for b in (0, 1):
            choices = selected[f"b{b}_selected_epochs"]
            for j, marker in enumerate(markers):
                prefix = f"b{b}_a{j}_"
                old = past[prefix + "rankings"]
                new = selected[prefix + "rankings"]
                group = past[prefix + "groups"]
                truth = past[prefix + "truth"]
                groups, draws, weight = paired_resamples(
                    {"block": group}, b, j, len(SEEDS)
                )
                baseline = count_lists(
                    truth, old.reshape(-1, old.shape[-1]), groups, draws
                )
                modified = baseline.copy()
                is_new = choices.reshape(-1) != 20
                assert is_new.sum() == len(new)
                if len(new):
                    modified[:, is_new] = count_lists(truth, new, groups, draws)
                for k, hits in enumerate((baseline, modified)):
                    per_draw = hits.reshape(N_BOOT + 1, len(SEEDS), len(METHODS))
                    all_scores[b, j, :, k, :] = np.einsum(
                        "ri,rih->rh", weight, per_draw
                    )
                    for i, seed in enumerate(SEEDS):
                        for h, method in enumerate(METHODS):
                            cases.append(
                                (
                                    b,
                                    str(marker),
                                    int(seed),
                                    labels[k],
                                    method,
                                    int(per_draw[0, i, h]),
                                )
                            )
        macro = all_scores.mean(axis=1)
        for b in (0, 1):
            for k, schedule in enumerate(labels):
                for j, marker in enumerate([*markers, "macro"]):
                    values = (macro[b] if j == 8 else all_scores[b, j])[:, k, :]
                    lo, hi = np.quantile(values[1:], [0.025, 0.975], axis=0)
                    for h, method in enumerate(METHODS):
                        yields.append(
                            (b, marker, schedule, method, values[0, h], lo[h], hi[h])
                        )
        tuned = macro[:, :, 1]
        old = macro[:, :, 0]
        fixed = ridge["yields"].mean(axis=1)
        keys = [(b, m) for b in (0, 1) for m in METHODS]
        for label, values in (
            ("validated_minus_epoch20", tuned - old),
            ("validated_minus_fixed_features", tuned - fixed),
        ):
            intervals(
                contrasts,
                label,
                values.transpose(1, 0, 2).reshape(N_BOOT + 1, -1),
                keys,
            )
        wide = tuned[:, :, 1] - tuned[:, :, 0]
        narrow = tuned[:, :, 3] - tuned[:, :, 2]
        gate_keys = [
            (b, m)
            for b in (0, 1)
            for m in ("graded_minus_binary_20", "graded_minus_binary_1")
        ]
        intervals(
            contrasts,
            "validated_gate_gain",
            np.stack([wide.T, narrow.T], axis=-1).reshape(N_BOOT + 1, 4),
            gate_keys,
        )
        interaction = wide - narrow
        int_keys = [(b, "wide_minus_narrow") for b in (0, 1)]
        intervals(contrasts, "validated_interaction", interaction.T, int_keys)
        old_interaction = old[:, :, 1] - old[:, :, 0] - old[:, :, 3] + old[:, :, 2]
        intervals(
            contrasts,
            "interaction_change_vs_epoch20",
            (interaction - old_interaction).T,
            int_keys,
        )
        tuned_markers = all_scores[:, :, :, 1, :]
        interaction_by_marker = (
            tuned_markers[..., 1]
            - tuned_markers[..., 0]
            - tuned_markers[..., 3]
            + tuned_markers[..., 2]
        )
        omitted = (
            interaction_by_marker.sum(axis=1, keepdims=True) - interaction_by_marker
        ) / (len(markers) - 1)
        intervals(
            contrasts,
            "validated_interaction_omitting_marker",
            omitted.transpose(2, 0, 1).reshape(N_BOOT + 1, -1),
            [(b, marker) for b in (0, 1) for marker in markers],
        )
    pd.DataFrame(
        cases, columns=["source", "marker", "seed", "schedule", "method", "hits96"]
    ).to_csv(out / "cases.csv", index=False)
    pd.DataFrame(
        yields, columns=["source", "marker", "schedule", "method", "hits96", "lo", "hi"]
    ).to_csv(out / "yields.csv", index=False)
    pd.DataFrame(
        contrasts, columns=["comparison", "source", "target", "delta", "lo", "hi"]
    ).to_csv(out / "contrasts.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cli = p.add_subparsers(dest="stage", required=True)
    r = cli.add_parser("ridge")
    r.add_argument("features", type=Path)
    r.add_argument("output", type=Path)
    r.add_argument("--jobs", type=int, default=4)
    a = cli.add_parser("pack")
    a.add_argument("images", type=Path)
    a.add_argument("run", type=Path)
    a.add_argument("output", type=Path)
    a.add_argument("--original", type=Path, default=DEFAULT_ORIGINAL)
    s = cli.add_parser("report")
    s.add_argument("archive", type=Path)
    s.add_argument("reference", type=Path)
    s.add_argument("output", type=Path)
    s.add_argument("--original", type=Path, default=DEFAULT_ORIGINAL)
    args = p.parse_args()
    if args.stage == "ridge":
        ridge_reference(args.features, args.output, args.jobs)
    elif args.stage == "pack":
        args.output.mkdir(parents=True, exist_ok=True)
        pack(args.images, args.run, args.original, args.output)
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        report(args.original, args.archive, args.reference, args.output)
