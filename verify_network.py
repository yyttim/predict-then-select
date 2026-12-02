"""Recount the network shortlists and their paired uncertainty from ranked cells."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit


def calibrated_bounds(panel, family):
    """Simultaneous bootstrap intervals using the study's calibrated lower bound on the critical value."""
    calibration_path = (
        Path(__file__).resolve().parent / "data/network_critical_values.json"
    )
    critical = json.loads(calibration_path.read_text())[family]
    sd = panel[1:].std(axis=0, ddof=1)
    scaled = np.abs((panel[1:] - panel[0]) / np.where(sd > 0, sd, 1))
    critical = max(critical, np.quantile(scaled.max(axis=1), 0.95))
    return panel[0] - critical * sd, panel[0] + critical * sd


@njit
def count_lists(truth_order, rankings, groups, spatial_draws):
    n_group = np.bincount(groups)
    truth_rank = np.empty(len(truth_order), np.int32)
    truth_rank[truth_order] = np.arange(len(truth_order))
    hits = np.zeros((len(spatial_draws), len(rankings)), np.uint8)
    for d, copies in enumerate(spatial_draws):
        remaining = ((n_group * copies).sum() + 9) // 10
        last = 0
        while copies[groups[truth_order[last]]] < remaining:
            remaining -= copies[groups[truth_order[last]]]
            last += 1
        for r, order in enumerate(rankings):
            slots = 96
            for cell in order:
                kept = min(slots, copies[groups[cell]])
                if truth_rank[cell] < last:
                    hits[d, r] += kept
                elif truth_rank[cell] == last:
                    hits[d, r] += min(kept, remaining)
                slots -= kept
                if not slots:
                    break
            if slots:
                raise ValueError(
                    "The ranking prefix does not fill this resampled shortlist"
                )
    return hits


def recount(path, *, out=None):
    """Recount overall yields, interactions and individual hits. Write full tables to out."""
    with np.load(path, allow_pickle=False) as data:
        if data["format"].item() != 1:
            raise ValueError("Unrecognized shortlist format")
        masks, markers, methods = (
            data["masks"],
            data["markers"],
            data["methods"].tolist(),
        )
        if data["pool_sizes"].shape != (len(markers),) or not (
            np.array_equal(data["sources"], [1])
            and np.array_equal(data["targets"], [0])
        ):
            raise ValueError("Expected scores from the training encoder on the held-out marker slides")
        if len(set(masks)) != len(masks) or methods != [
            "gate20%",
            "cens_log20%",
            "gate1%",
            "cens_log1%",
        ]:
            raise ValueError("Unexpected training draws or method order")
        repeats = data["resamples"].item()
        yield_rows = []
        all_hits = []
        rg = np.random.default_rng(610232)
        source = rg.multinomial(
            len(masks), np.full(len(masks), 1 / len(masks)), repeats
        )
        source = np.vstack((np.ones(len(masks), dtype=source.dtype), source))
        by_marker = []
        for j, marker in enumerate(markers):
            prefix = f"b1_a{j}_"
            truth, group = data[prefix + "truth"], data[prefix + "groups"]
            ranks = data[prefix + "rankings"]
            n = int(data["pool_sizes"][j])
            if (
                len(group) != n
                or not np.array_equal(np.sort(truth), np.arange(n))
                or ranks.shape[:2] != (len(masks), len(methods))
                or ranks.max() >= n
                or np.any(np.diff(np.sort(ranks, axis=-1), axis=-1) == 0)
            ):
                raise ValueError(f"Invalid candidate ranks for marker {marker}")
            n_groups = int(group.max()) + 1
            rg = np.random.default_rng(75930 + j)
            spatial = rg.multinomial(n_groups, np.full(n_groups, 1 / n_groups), repeats)
            spatial = np.vstack((np.ones(n_groups), spatial)).astype(np.int32)
            flat = ranks.reshape(-1, ranks.shape[-1])
            hits = count_lists(truth, flat, group, spatial).reshape(
                repeats + 1, len(masks), len(methods)
            )
            by_marker.append(np.einsum("rm,rmh->rh", source, hits))
            for i, seed in enumerate(masks):
                for h, method in enumerate(methods):
                    all_hits.append(
                        (1, str(marker), int(seed), method, int(hits[0, i, h]))
                    )
        marker_counts = np.stack(by_marker)
        averages = marker_counts.sum(axis=0) / (len(masks) * len(markers))
        marker_means = marker_counts / len(masks)
        for marker, values in zip([*markers, "macro"], [*marker_means, averages]):
            lo, hi = np.quantile(values[1:], [0.025, 0.975], axis=0)
            for k, method in enumerate(methods):
                yield_rows.append((1, marker, method, values[0, k], lo[k], hi[k]))
    gain20 = averages[:, 1] - averages[:, 0]
    gain1 = averages[:, 3] - averages[:, 2]
    delta = (gain20 - gain1)[:, None]
    interaction_lo, interaction_hi = calibrated_bounds(delta, "fixed_interaction")
    effect_table = pd.DataFrame(
        {
            "source": [1],
            "gain20": [gain20[0]],
            "gain1": [gain1[0]],
            "interaction": delta[0],
            "lo": interaction_lo,
            "hi": interaction_hi,
        }
    )
    cases = pd.DataFrame(
        all_hits, columns=["source", "marker", "mask", "method", "hits96"]
    )
    yields = pd.DataFrame(
        yield_rows, columns=["source", "marker", "method", "hits96", "lo", "hi"]
    )
    if out is not None:
        gains = np.column_stack((gain20, gain1))
        lo, hi = calibrated_bounds(gains, "fixed_gates")
        rows = [
            (1, name, gains[0, j], lo[j], hi[j])
            for j, name in enumerate(("intensity_at_20", "intensity_at_1"))
        ]
        rows.append(
            (1, "interaction", delta[0, 0], interaction_lo[0], interaction_hi[0])
        )
        contrasts = pd.DataFrame(
            rows, columns=["source", "contrast", "gain", "family_lo", "family_hi"]
        )
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        for name, table in (
            ("network_yields", yields),
            ("network_contrasts", contrasts),
            ("network_interaction", effect_table),
            ("network_cases", cases),
        ):
            table.to_csv(out / f"{name}.csv", index=False)
    macro = yields.loc[yields.marker == "macro", ["source", "method", "hits96"]]
    return macro.reset_index(drop=True), effect_table, cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "shortlists",
        type=Path,
        nargs="?",
        default=Path(__file__).parent / "data/network_shortlists.npz",
    )
    parser.add_argument("--out", type=Path, default=Path("reproduced"))
    args = parser.parse_args()
    _, interaction, _ = recount(args.shortlists, out=args.out)
    print(interaction.round(3).to_string(index=False))
