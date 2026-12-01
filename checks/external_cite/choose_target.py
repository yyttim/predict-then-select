"""Select a protein training target using only the 400 labeled source cells."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from prepare import MARKERS
from study import CUTOFFS, METHODS, SEEDS, high_group, hits, ridge, sha
from threadpoolctl import threadpool_limits

MENU = ("raw", "B10", "Z10", "Z20")
COLUMNS = [METHODS.index(method) for method in MENU]


def donor_folds(donors, rng):
    """Three donor-separated folds with a reproducible order."""
    groups = rng.permutation(np.unique(donors))
    if len(groups) < 3:
        raise ValueError("Nested validation requires at least three training donors.")
    folds = np.full(len(donors), -1)
    for fold, part in enumerate(np.array_split(groups, 3)):
        folds[np.isin(donors, part)] = fold
    return folds


def best_target(precision):
    # Fractional ties can differ at the precision of floating-point addition.
    tied = np.flatnonzero(precision.max() - precision <= 1e-12)
    return MENU[tied[0]], len(tied)


def validation_precisions(x, y, donors, pool_size, seed, methods=MENU):
    rng = np.random.default_rng(seed)
    outer = donor_folds(donors, rng)
    columns = [METHODS.index(method) for method in methods]
    precisions = []
    slots = []
    for fold in range(3):
        train = outer != fold
        inner = donor_folds(donors[train], rng)
        weights, _, _ = ridge(x[train], y[train], inner)
        weights = weights.reshape(x.shape[1], len(MARKERS), len(METHODS))[:, :, columns]
        for donor in np.unique(donors[~train]):
            valid = donors == donor
            assert not (train & valid).any()
            n = valid.sum()
            k = max(1, (96 * n + pool_size - 1) // pool_size)
            scores = (x[valid] @ weights.reshape(x.shape[1], -1)).reshape(
                n, len(MARKERS), len(methods)
            )
            for marker in range(len(MARKERS)):
                gold, _ = high_group(y[valid, marker])
                precisions.append(hits(scores[:, marker], gold, k) / k)
            slots.append(k)
    assert len(slots) == 7 and len(precisions) == 7 * len(MARKERS)
    return np.asarray(precisions).reshape(7, len(MARKERS), len(methods)), sum(slots)


def lock_choices(
    prepared, fits, prior_results, out, by_marker=False, gate_curves=False
):
    hashes = json.loads((prior_results / "head_hashes.json").read_text())
    hashes = {Path(p.replace("\\", "/")): digest for p, digest in hashes.items()}
    with np.load(prepared / "cells.npz") as f:
        donors = f["donors"]
    rows = []
    marker_rows = []
    gate_rows = []
    for index, held in enumerate(np.unique(donors)):
        source = np.flatnonzero(donors != held)
        pool_size = len(donors) - len(source)
        with np.load(prepared / "cells.npz") as f:
            y = f["proteins"][source]
        x = np.load(prepared / f"{held}_features.npy", mmap_mode="r")[source]
        for draw, seed in enumerate(SEEDS):
            name = Path(held) / f"{draw:02}.npz"
            if sha(fits / name) != hashes[name]:
                raise ValueError(
                    f"Training fit differs from the original release: {name}"
                )
            with np.load(fits / name) as fit:
                chosen = fit["train"]
                assert int(fit["seed"]) == int(seed)
            expected = np.random.default_rng([int(seed), 9341, index]).choice(
                len(source), 400, replace=False
            )
            np.testing.assert_array_equal(chosen, expected)
            donor_scores, slots = validation_precisions(
                x[chosen].astype(float),
                y[chosen],
                donors[source[chosen]],
                pool_size,
                [int(seed), index, 64120],
                METHODS if gate_curves else MENU,
            )
            if gate_curves:
                mean_precision = donor_scores.mean(axis=(0, 1))
                gate_rows.append((held, draw, *mean_precision))
                donor_scores = donor_scores[:, :, COLUMNS]
            scores = donor_scores.reshape(-1, len(MENU)).mean(axis=0)
            target, ties = best_target(scores)
            rows.append((held, draw, target, slots, ties, *scores))
            if by_marker:
                for marker, values in zip(
                    MARKERS, donor_scores.mean(axis=0), strict=True
                ):
                    chosen, n_tied = best_target(values)
                    marker_rows.append(
                        (held, draw, marker, chosen, slots, n_tied, *values)
                    )
    names = ["held", "draw", "chosen", "source_slots_per_marker", "n_tied_best"]
    choices = pd.DataFrame(rows, columns=names + [f"precision_{m}" for m in MENU])
    choice_file = out / "choice_source.csv"
    choices.to_csv(choice_file, index=False)
    print(
        f"Locked {len(choices)} source choices. SHA256 {sha(choice_file)}", flush=True
    )
    if by_marker:
        columns = ["held", "draw", "marker", *choices.columns[2:]]
        source_file = out / "choice_marker_source.csv"
        pd.DataFrame(marker_rows, columns=columns).to_csv(source_file, index=False)
        print(
            f"Locked {len(marker_rows)} antigen choices. SHA256 {sha(source_file)}",
            flush=True,
        )
    if gate_curves:
        gate_file = out / "rna_source.csv"
        pd.DataFrame(gate_rows, columns=["held", "draw", *METHODS]).to_csv(
            gate_file, index=False
        )
        print(f"Locked source precision curves. SHA256 {sha(gate_file)}", flush=True)
    return choices


def marker_yields(prior_results, methods=MENU):
    cases = pd.read_csv(prior_results / "cases.csv.gz")
    cases = cases[
        (cases.held == cases.protocol)
        & (cases.training_cells == 400)
        & cases.method.isin(methods)
    ]
    assert len(cases) == 8 * len(SEEDS) * len(MARKERS) * len(methods)
    return cases.pivot(
        index=["held", "draw", "marker"], columns="method", values="hits"
    )


def summarize_gate_curves(prior_results, out):
    source = (
        pd.read_csv(out / "rna_source.csv").set_index(["held", "draw"]).sort_index()
    )
    held = marker_yields(prior_results, METHODS).groupby(["held", "draw"]).mean()
    pd.testing.assert_index_equal(source.index, held.index)
    draws = []
    for q in CUTOFFS:
        binary, graded = f"B{q}", f"Z{q}"
        validation = source[graded] - source[binary]
        observed = held[graded] - held[binary]
        draws.append(
            pd.DataFrame(
                {
                    "upper_percent": q,
                    "source_gain_pp": 100 * validation,
                    "held_gain_hits": observed,
                    "held_gain_pp": 100 * observed / 96,
                    "choice_minus_binary_hits": observed.where(validation > 1e-12, 0.0),
                }
            )
        )
    donors = pd.concat(draws).groupby(["held", "upper_percent"]).mean()
    donors.to_csv(out / "rna_donors.csv", float_format="%.8g")
    by_gate = donors.groupby("upper_percent")
    curve = by_gate.mean()
    agrees = donors.source_gain_pp * donors.held_gain_pp > 0
    curve["agreeing_donors"] = agrees.groupby("upper_percent").sum()
    curve.to_csv(out / "rna_curves.csv", float_format="%.8g")


def paired_bootstrap(per_donor):
    # The donor folds overlap. Intervals describe this observed cohort and label budget.
    n_donors, n_draws, n_methods = per_donor.shape
    rng = np.random.default_rng(64121)
    nboot = 1999
    donor_probabilities = np.full(n_donors, 1 / n_donors)
    draw_probabilities = np.full(n_draws, 1 / n_draws)
    weights = rng.multinomial(n_donors, donor_probabilities, nboot) / n_donors
    reps = np.zeros((nboot, n_methods))
    for d, observed in enumerate(per_donor):
        draw_weights = rng.multinomial(n_draws, draw_probabilities, nboot) / n_draws
        reps += weights[:, d, None] * (draw_weights @ observed)
    return reps


def summarize(choices, prior_results, out):
    # Only after writing the source choices, join the original full-donor list yields.
    wide = (
        marker_yields(prior_results)
        .groupby(["held", "draw"])[list(MENU)]
        .mean()
        .reset_index()
    )
    table = choices[["held", "draw", "chosen"]].merge(
        wide, on=["held", "draw"], validate="one_to_one"
    )
    assert len(table) == len(choices) == 8 * len(SEEDS)
    table["selected"] = table[list(MENU)].to_numpy()[
        np.arange(len(table)), pd.Index(MENU).get_indexer(table.chosen)
    ]
    table.to_csv(out / "choice_draws.csv", index=False)
    names = ["selected", *MENU]
    by_donor = table.groupby("held")[names].mean()
    for method in MENU:
        by_donor[f"selected_minus_{method}"] = by_donor.selected - by_donor[method]
        selected = table.chosen == method
        by_donor[f"times_chosen_{method}"] = selected.groupby(table.held).sum()
    by_donor.to_csv(out / "choice_donors.csv")

    donor_results = [g.sort_values("draw")[names] for _, g in table.groupby("held")]
    per_donor = np.stack(donor_results)
    estimates = per_donor.mean(axis=(0, 1))
    reps = paired_bootstrap(per_donor)
    differences = estimates[0] - estimates[1:]
    diff_reps = reps[:, :1] - reps[:, 1:]
    sd = diff_reps.std(axis=0, ddof=1)
    nonzero = sd > 0
    multiplier = 0.0
    if nonzero.any():
        standardized = (diff_reps[:, nonzero] - differences[nonzero]) / sd[nonzero]
        multiplier = np.quantile(np.abs(standardized).max(axis=1), 0.95)
    rows = []
    for i, method in enumerate(names):
        lo, hi = np.quantile(reps[:, i], [0.025, 0.975])
        row = {"method": method, "hits": estimates[i], "hits_lo": lo, "hits_hi": hi}
        if i:
            delta = differences[i - 1]
            half = multiplier * sd[i - 1]
            row.update(
                times_chosen=(table.chosen == method).sum(),
                selected_minus_fixed=delta,
                family_lo=delta - half,
                family_hi=delta + half,
            )
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "choice_summary.csv", index=False)
    wide, binary = names.index("Z20"), names.index("B10")
    delta = per_donor[:, :, wide] - per_donor[:, :, binary]
    lo, hi = np.quantile(reps[:, wide] - reps[:, binary], [0.025, 0.975])
    pd.DataFrame(
        [(delta.mean(), lo, hi, (delta.mean(axis=1) > 0).sum())],
        columns=["Z20_minus_B10", "lo", "hi", "positive_donors"],
    ).to_csv(out / "fixed_gate_contrast.csv", index=False)
    print(summary.round(3).to_string(index=False))


def summarize_marker_choices(prior_results, out):
    marker_choices = pd.read_csv(out / "choice_marker_source.csv")
    marker_choices = marker_choices.set_index(["held", "draw", "marker"]).sort_index()
    case_yields = marker_yields(prior_results)[list(MENU)].sort_index()
    pd.testing.assert_index_equal(marker_choices.index, case_yields.index)
    method_index = pd.Index(MENU).get_indexer(marker_choices.chosen)
    assert (method_index >= 0).all()
    chosen_hits = case_yields.to_numpy()[np.arange(len(method_index)), method_index]
    draw_yields = (
        case_yields.assign(antigen_choice=chosen_hits).groupby(["held", "draw"]).mean()
    )
    shared = pd.read_csv(out / "choice_draws.csv").set_index(["held", "draw"])
    pd.testing.assert_index_equal(draw_yields.index, shared.index)
    draw_yields["shared_choice"] = shared.selected
    by_donor = draw_yields.groupby("held").mean()
    by_donor["antigen_minus_shared"] = by_donor.antigen_choice - by_donor.shared_choice
    by_donor.to_csv(out / "choice_marker_donors.csv")

    names = ["antigen_choice", "shared_choice", *MENU]
    observed = np.stack([g[names].to_numpy() for _, g in draw_yields.groupby("held")])
    assert observed.shape == (8, len(SEEDS), len(names))
    means = observed.mean(axis=(0, 1))
    boot = paired_bootstrap(observed)
    rows = []
    for j, method in enumerate(names[1:], start=1):
        lo, hi = np.quantile(boot[:, 0] - boot[:, j], [0.025, 0.975])
        rows.append(
            (
                method,
                means[0],
                means[j],
                means[0] - means[j],
                lo,
                hi,
                (by_donor.antigen_choice > by_donor[method]).sum(),
            )
        )
    summary = pd.DataFrame(
        rows,
        columns=[
            "comparator",
            "antigen_hits",
            "comparator_hits",
            "antigen_minus_comparator",
            "lo",
            "hi",
            "positive_donors",
        ],
    )
    summary.to_csv(out / "choice_marker_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("prepared", "fits", "prior_results", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument(
        "--by-marker",
        action="store_true",
        help="Also choose a separate target for each antigen in each source draw.",
    )
    parser.add_argument(
        "--gate-curves",
        action="store_true",
        help="Compare source and held gains at all six matched gates.",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        choices = lock_choices(
            args.prepared,
            args.fits,
            args.prior_results,
            args.out,
            args.by_marker,
            args.gate_curves,
        )
        summarize(choices, args.prior_results, args.out)
        if args.by_marker:
            summarize_marker_choices(args.prior_results, args.out)
        if args.gate_curves:
            summarize_gate_curves(args.prior_results, args.out)
