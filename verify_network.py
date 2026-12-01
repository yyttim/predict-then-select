"""Recount the network shortlists and their paired uncertainty from ranked cells."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from reproduce import family_bounds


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
        if len(set(masks)) != len(masks) or methods != [
            "gate20%",
            "cens_log20%",
            "gate1%",
            "cens_log1%",
        ]:
            raise ValueError("Unexpected training draws or method order")
        repeats = data["resamples"].item()
        averages = np.empty((2, repeats + 1, len(methods)))
        yield_rows = []
        all_hits = []
        for b in (0, 1):
            rg = np.random.default_rng(610231 + b)
            source = rg.multinomial(
                len(masks), np.full(len(masks), 1 / len(masks)), repeats
            )
            source = np.vstack((np.ones(len(masks), dtype=source.dtype), source))
            by_marker = []
            for j, marker in enumerate(markers):
                prefix = f"b{b}_a{j}_"
                truth, group = data[prefix + "truth"], data[prefix + "groups"]
                ranks = data[prefix + "rankings"]
                n = int(data["pool_sizes"][b, j])
                if (
                    len(group) != n
                    or not np.array_equal(np.sort(truth), np.arange(n))
                    or ranks.shape[:2] != (len(masks), len(methods))
                    or ranks.max() >= n
                    or np.any(np.diff(np.sort(ranks, axis=-1), axis=-1) == 0)
                ):
                    raise ValueError(
                        f"Invalid ranks for acquisition {b}, marker {marker}"
                    )
                n_groups = int(group.max()) + 1
                rg = np.random.default_rng(75011 + b * 919 + j)
                spatial = rg.multinomial(
                    n_groups, np.full(n_groups, 1 / n_groups), repeats
                )
                spatial = np.vstack((np.ones(n_groups), spatial)).astype(np.int32)
                flat = ranks.reshape(-1, ranks.shape[-1])
                hits = count_lists(truth, flat, group, spatial).reshape(
                    repeats + 1, len(masks), len(methods)
                )
                by_marker.append(np.einsum("rm,rmh->rh", source, hits))
                for i, seed in enumerate(masks):
                    for h, method in enumerate(methods):
                        all_hits.append(
                            (b, str(marker), int(seed), method, int(hits[0, i, h]))
                        )
            # Sum discrete hits across draws and markers before dividing.
            marker_counts = np.stack(by_marker)
            averages[b] = marker_counts.sum(axis=0) / (len(masks) * len(markers))
            marker_means = marker_counts / len(masks)
            for marker, values in zip([*markers, "macro"], [*marker_means, averages[b]]):
                lo, hi = np.quantile(values[1:], [0.025, 0.975], axis=0)
                for k, method in enumerate(methods):
                    yield_rows.append((b, marker, method, values[0, k], lo[k], hi[k]))
    gain20 = averages[:, :, 1] - averages[:, :, 0]
    gain1 = averages[:, :, 3] - averages[:, :, 2]
    delta = (gain20 - gain1).T
    interaction_lo, interaction_hi = family_bounds(delta)
    effect_table = pd.DataFrame(
        {
            "source": [0, 1],
            "gain20": gain20[:, 0],
            "gain1": gain1[:, 0],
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
        # One simultaneous family covers both gate-specific gains in both transfers.
        # The two transfer interactions form their own family.
        gains = np.stack([gain20.T, gain1.T], axis=-1).reshape(repeats + 1, 4)
        lo, hi = family_bounds(gains)
        rows = []
        for b in (0, 1):
            for k, name in enumerate(("intensity_at_20", "intensity_at_1")):
                col = 2 * b + k
                rows.append((b, name, gains[0, col], lo[col], hi[col]))
            rows.append(
                (b, "interaction", delta[0, b], interaction_lo[b], interaction_hi[b])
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
