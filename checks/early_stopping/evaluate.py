"""Pack source-validated network shortlists and estimate the paired gate effects."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from reproduce import SEEDS, field_draw, paired_resamples
from verify_network import GATE_METHODS as METHODS
from verify_network import calibrated_bounds, count_lists


@njit
def required_length(ranking, groups, draws):
    """Shortest prefix that fills every spatial resample's 96 places."""
    longest = 0
    for mult in draws:
        filled = 0
        for i, cell in enumerate(ranking):
            filled += mult[groups[cell]]
            if filled >= 96:
                longest = max(longest, i + 1)
                break
        if filled < 96:
            raise ValueError("A candidate ranking does not fill the shortlist")
    return longest


def store_rankings(arrays, marker, ranked, truth, groups, draws):
    prefix = f"marker{marker}_"
    if len(truth) > np.iinfo(np.uint16).max + 1:
        raise ValueError("Too many candidates for the shortlist index format")
    lengths = np.asarray(
        [required_length(r, groups, draws) for r in ranked], dtype=np.int32
    )
    arrays[prefix + "lengths"] = lengths
    arrays[prefix + "ranks"] = np.concatenate(
        [r[:n] for r, n in zip(ranked, lengths, strict=True)]
    ).astype(np.uint16)
    arrays[prefix + "truth"] = truth
    arrays[prefix + "groups"] = groups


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


def pack(inputs, run, output):
    """Verify source-fold choices and save the ranked cells needed for the paired recount."""
    markers = json.loads((inputs / "manifest.json").read_text())["markers"]
    arrays = {"masks": SEEDS, "methods": METHODS, "markers": markers}
    curves, folds = [], []
    with np.load(inputs / "batch1_rows.npz") as source:
        rows = dict(source)
    source_markers = [
        {k: v[rows["marker"] == j] for k, v in rows.items()}
        for j in range(len(markers))
    ]
    with np.load(inputs / "batch0_rows.npz") as held:
        ids, tags, fluorescence, blocks = [
            held[k] for k in ("ids", "marker", "fluorescence", "block")
        ]
    pools = [np.flatnonzero(tags == j) for j in range(len(markers))]
    ranks = [[] for _ in markers]
    epochs_by_fit = np.empty((len(SEEDS), len(METHODS)), dtype=int)
    for i, seed in enumerate(SEEDS):
        split = None
        for h, method in enumerate(METHODS):
            name = f"b1_d{i:02}_{method}.npz"
            with (
                np.load(run / "selection" / name) as fit,
                np.load(run / "refit" / name) as final,
            ):
                chosen = int(fit["selected"])
                assert (
                    chosen == int(final["selected"])
                    and int(fit["seed"]) == int(final["seed"]) == seed
                )
                assert str(fit["split"]) == str(final["split"])
                if split is None:
                    split = str(fit["split"])
                    folds.extend(
                        (1, i, int(seed), *row)
                        for row in check_fold_counts(source_markers, markers, fit, seed)
                    )
                assert split == str(fit["split"])
                epochs, losses = fit["epochs"], fit["marker_losses"]
                assert int(epochs[losses.mean(axis=1).argmin()]) == chosen
                for epoch, per_marker in zip(epochs, losses, strict=True):
                    curves.append(
                        (
                            1,
                            i,
                            int(seed),
                            method,
                            int(epoch),
                            chosen,
                            split,
                            *per_marker,
                        )
                    )
                epochs_by_fit[i, h] = chosen
                np.testing.assert_array_equal(final["ids"], ids)
                scores = final["scores"]
                for j, idx in enumerate(pools):
                    ranks[j].append(np.lexsort((ids[idx], -scores[idx])))
    arrays["selected_epochs"] = epochs_by_fit
    for j, idx in enumerate(pools):
        groups, draws, _ = paired_resamples({"block": blocks[idx]}, 1, j, len(SEEDS))
        truth = np.lexsort((ids[idx], -fluorescence[idx])).astype(np.int32)
        store_rankings(arrays, j, ranks[j], truth, groups, draws)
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


def report(archive, out):
    cases, yields, contrasts = [], [], []
    with np.load(archive, allow_pickle=False) as selected:
        markers = selected["markers"]
        np.testing.assert_array_equal(selected["masks"], SEEDS)
        np.testing.assert_array_equal(selected["methods"], METHODS)
        if selected["selected_epochs"].shape != (len(SEEDS), len(METHODS)):
            raise ValueError("Unexpected epoch table dimensions")
        marker_means = []
        for j, marker in enumerate(markers):
            prefix = f"marker{j}_"
            truth, groups, lengths, ranks = [
                selected[prefix + name]
                for name in ("truth", "groups", "lengths", "ranks")
            ]
            if len(lengths) != len(SEEDS) * len(METHODS) or sum(lengths) != len(ranks):
                raise ValueError("Unexpected number of ranked candidates")
            orders = np.split(ranks, np.cumsum(lengths)[:-1])
            block, draws, weights = paired_resamples(
                {"block": groups}, 1, j, len(SEEDS)
            )
            counts = np.empty((len(draws), len(orders)), dtype=np.int16)
            for length in np.unique(lengths):
                idx = np.flatnonzero(lengths == length)
                group_ranks = np.stack([orders[k] for k in idx])
                counts[:, idx] = count_lists(truth, group_ranks, block, draws)
            per_draw = counts.reshape(len(draws), len(SEEDS), len(METHODS))
            marker_means.append(np.einsum("ri,rih->rh", weights, per_draw))
            cases.extend(
                (
                    1,
                    marker,
                    int(seed),
                    "source_validated",
                    method,
                    int(per_draw[0, i, h]),
                )
                for i, seed in enumerate(SEEDS)
                for h, method in enumerate(METHODS)
            )
    averages = np.stack(marker_means)
    mean = averages.mean(axis=0)
    for marker, values in zip([*markers, "macro"], [*averages, mean], strict=True):
        lo, hi = np.quantile(values[1:], [0.025, 0.975], axis=0)
        yields.extend(
            (1, marker, "source_validated", method, values[0, h], lo[h], hi[h])
            for h, method in enumerate(METHODS)
        )
    broad, extreme = mean[:, 1] - mean[:, 0], mean[:, 3] - mean[:, 2]
    for family, names, effect in [
        (
            "validated_gate_gain",
            ("graded_minus_binary_20", "graded_minus_binary_1"),
            np.column_stack((broad, extreme)),
        ),
        ("validated_interaction", ("wide_minus_narrow",), (broad - extreme)[:, None]),
    ]:
        lo, hi = calibrated_bounds(effect, family)
        contrasts.extend(
            (family, 1, name, effect[0, k], lo[k], hi[k])
            for k, name in enumerate(names)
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
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage", required=True)
    writer = sub.add_parser("pack")
    writer.add_argument("images", type=Path)
    writer.add_argument("run", type=Path)
    writer.add_argument("out", type=Path)
    reader = sub.add_parser("report")
    reader.add_argument("archive", type=Path)
    reader.add_argument("out", type=Path)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "pack":
        pack(args.images, args.run, args.out)
    else:
        report(args.archive, args.out)
