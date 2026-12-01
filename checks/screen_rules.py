"""Test which screening rules, slide structure and source-only model choices affect yield."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import rankdata, spearmanr
from threadpoolctl import threadpool_limits

from reproduce import (
    CUTOFFS,
    METHODS,
    N_BOOT,
    SEEDS,
    family_bounds,
    field_draw,
    fluorescence_targets,
    open_bundle,
    read_marker,
    ridge_readouts,
)
from verify_network import count_lists

HIT_PERCENT = (2, 5, 10, 20)
EXCLUDED = {"CD19", "CD56", "CD123"}
CHOICE_TARGETS = ("raw", "gate10%", "cens_log10%", "cens_log20%")
CUTOFF_RULES = (
    "cv_hits_shared",
    "cv_spearman_shared",
    "cv_hits_quantitative",
    "cv_hits_per_marker",
    "match_slot_fraction",
    "fixed_upper20",
    "raw",
    "binary10",
    "cv_quantitative_10_or_20",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cv_slopes(x, y, groups, seed):
    """Tune the penalty using only the training side of an outer field fold."""
    rng = np.random.default_rng(seed)
    inner = np.full(len(groups), -1)
    for k, part in enumerate(np.array_split(rng.permutation(np.unique(groups)), 3)):
        inner[np.isin(groups, part)] = k
    return ridge_readouts(x, fluorescence_targets(y), inner)[0]


def prepare(task):
    root, dest, b, j = task
    x, tr = read_marker(root, b, b, j)
    with np.load(root / f"batch{1 - b}_rows.npz") as held:
        pool_size = int((held["marker"] == j).sum())
    all_w, utility, all_rho = [], [], []
    with threadpool_limits(1):
        for seed in SEEDS:
            use, folds = field_draw(tr, seed, j)
            xx, yy = x[use], tr["fluorescence"][use]
            block, uid = tr["block"][use], tr["ids"][use]
            u, rho = [], []
            for h in range(3):
                keep = folds != h
                w = cv_slopes(
                    xx[keep], yy[keep], block[keep], [11817, int(seed), b, j, h]
                )
                scores = xx[~keep] @ w
                values, ids = yy[~keep], uid[~keep]
                high = np.zeros(len(values), bool)
                high[np.lexsort((ids, -values))[: (len(values) + 9) // 10]] = True
                slots = max(1, int(np.ceil(len(values) * 96 / pool_size)))
                u.append([high[np.lexsort((ids, -s))[:slots]].mean() for s in scores.T])
                rr = rankdata(scores, axis=0)
                truth = rankdata(values)
                den = np.sqrt(
                    np.sum((rr - rr.mean(0)) ** 2, axis=0)
                    * np.sum((truth - truth.mean()) ** 2)
                )
                rho.append(
                    np.divide(
                        (truth - truth.mean()) @ (rr - rr.mean(0)),
                        den,
                        out=np.zeros(len(w.T)),
                        where=den > 0,
                    )
                )
            utility.append(np.mean(u, axis=0))
            all_rho.append(np.mean(rho, axis=0))
            all_w.append(ridge_readouts(xx, fluorescence_targets(yy), folds)[0])
    p = dest / f"b{b}_m{j}.npz"
    np.savez_compressed(
        p, weights=all_w, utility=utility, rho=all_rho, pool_size=pool_size
    )
    return p.name, sha(p)


@njit
def count_hits(rankings, gold, group, draws, qs):
    pop = np.bincount(group)
    inv = np.empty_like(gold)
    inv[gold] = np.arange(len(gold))
    out = np.zeros((len(draws), len(rankings), len(qs)), np.int16)
    boundaries = np.empty(len(qs), np.int32)
    remaining = np.empty(len(qs), np.int32)
    for d, weights in enumerate(draws):
        n = (pop * weights).sum()
        pos = 0
        passed = 0
        for h, q in enumerate(qs):
            target = (q * n + 99) // 100
            while passed + weights[group[gold[pos]]] < target:
                passed += weights[group[gold[pos]]]
                pos += 1
            boundaries[h] = pos
            remaining[h] = target - passed
        for z, order in enumerate(rankings):
            left = 96
            for cell in order:
                mult = min(left, weights[group[cell]])
                for h in range(len(qs)):
                    if inv[cell] < boundaries[h]:
                        out[d, z, h] += mult
                    elif inv[cell] == boundaries[h]:
                        out[d, z, h] += min(mult, remaining[h])
                left -= mult
                if left == 0:
                    break
            if left:
                raise ValueError("Incomplete score order")
    return out


def rank_exchanges(graded, control, high, slots=96):
    """Count exchanged cells in ranks k+1 to 2k and past 2k of the other order."""
    entrants = np.setdiff1d(graded[:slots], control[:slots], assume_unique=True)
    departures = np.setdiff1d(control[:slots], graded[:slots], assume_unique=True)
    near_in = np.isin(entrants, control[slots : 2 * slots])
    near_out = np.isin(departures, graded[slots : 2 * slots])
    counts = []
    for entered, left in (
        (entrants[near_in], departures[near_out]),
        (entrants[~near_in], departures[~near_out]),
    ):
        counts.append((len(entered), len(left), high[entered].sum(), high[left].sum()))
    return counts


def assess_one(task):
    root, dest, b, j, shared_u, shared_rho, shared_q, broad_q, four_way = task
    test, held = read_marker(root, b, 1 - b, j)
    uid, y = held["ids"], held["fluorescence"]
    levels, g = np.unique(held["block"], return_inverse=True)
    with np.load(dest / f"b{b}_m{j}.npz") as f:
        ws, local, source_rho = f["weights"], f["utility"], f["rho"]
    high = np.zeros(len(y), bool)
    gold = np.lexsort((uid, -y)).astype(np.int32)
    npos = (len(y) + 9) // 10
    high[gold[:npos]] = True
    residual = np.log(y)
    prevalences = []
    for k in range(len(levels)):
        use = g == k
        residual[use] -= np.median(residual[use])
        prevalences.append(high[use].mean())
    gold_adjust = np.lexsort((uid, -residual)).astype(np.int32)
    rg = np.random.default_rng(75011 + b * 919 + j)
    wb = rg.multinomial(len(levels), np.full(len(levels), 1 / len(levels)), N_BOOT)
    tw = np.vstack([np.ones(len(levels)), wb]).astype(np.int32)
    rs = np.random.default_rng(610231 + b)
    sw = rs.multinomial(len(SEEDS), np.full(len(SEEDS), 1 / len(SEEDS)), N_BOOT)
    weights = np.vstack([np.ones(len(SEEDS)), sw]) / len(SEEDS)
    means = np.zeros((N_BOOT + 1, len(METHODS), len(HIT_PERCENT)))
    endpoints = [
        METHODS.index(m) for m in ("gate20%", "cens_log20%", "gate1%", "cens_log1%")
    ]
    coarse = np.zeros((N_BOOT + 1, 4))
    policy = np.zeros((N_BOOT + 1, len(CUTOFF_RULES) + 1))
    rows = []
    turnovers = []
    index = np.arange(len(uid))
    for z, w in enumerate(ws):
        ranks = np.stack([np.lexsort((uid, -s)) for s in (test @ w).T]).astype(np.int32)
        v = count_hits(ranks, gold, g.astype(np.int32), tw, np.array(HIT_PERCENT))
        withind = count_hits(
            ranks[endpoints], gold_adjust, g.astype(np.int32), tw, np.array([10])
        )[:, :, 0]
        means += v * weights[:, z, None, None]
        coarse += withind * weights[:, z, None]
        closest = CUTOFFS[
            np.argmin(np.abs(np.log(np.asarray(CUTOFFS) / (9600 / len(uid)))))
        ]
        candidates = [
            shared_u[z],
            shared_rho[z],
            shared_q[z],
            int(local[z].argmax()),
            METHODS.index(f"cens_log{closest}%"),
            METHODS.index("cens_log20%"),
            0,
            METHODS.index("gate10%"),
            broad_q[z],
            four_way[z],
        ]
        policy += v[:, candidates, 2] * weights[:, z, None]
        for q in CUTOFFS:
            graded = ranks[METHODS.index(f"cens_log{q}%")]
            controls = [f"gate{q}%"]
            if q == 20:
                controls.append("raw")
            for name in controls:
                control = ranks[METHODS.index(name)]
                counts = rank_exchanges(graded, control, high)
                assert sum(e - l for _, _, e, l in counts) == (
                    high[graded[:96]].sum() - high[control[:96]].sum()
                )
                for band, row in zip(("97-192", "193+"), counts, strict=True):
                    turnovers.append((b, q, name, band, *row))
        for h, (method, order) in enumerate(zip(METHODS, ranks)):
            hit = int(v[0, h, 2])
            invs = float(index[high[order]].sum() - npos * (npos - 1) / 2)
            cross = (96 - hit) * (npos - hit)
            top = high[order[:96]]
            within = float(index[:96][top].sum() - hit * (hit - 1) / 2)
            rows.append(
                (
                    b,
                    j,
                    int(SEEDS[z]),
                    method,
                    hit,
                    cross / invs if invs else 0,
                    (invs - cross - within) / invs if invs else 0,
                )
            )
    return (
        b,
        j,
        means,
        coarse,
        policy,
        rows,
        float(source_rho[:, 0].mean()),
        min(prevalences),
        max(prevalences),
        turnovers,
    )


def network_sensitivity(out):
    """Keep training draws paired when leaving each marker out of the neural result."""
    with np.load(
        Path(__file__).resolve().parents[1] / "data/network_shortlists.npz"
    ) as bank:
        markers = bank["markers"].tolist()
        n = int(bank["resamples"])
        assert list(bank["methods"]) == [
            "gate20%",
            "cens_log20%",
            "gate1%",
            "cens_log1%",
        ]
        cases = []
        for b in (0, 1):
            source = np.random.default_rng(610231 + b).multinomial(
                len(SEEDS), np.full(len(SEEDS), 1 / len(SEEDS)), n
            )
            source = np.vstack((np.ones(len(SEEDS)), source)) / len(SEEDS)
            per = []
            for j in range(len(markers)):
                stem = f"b{b}_a{j}_"
                ranks = bank[stem + "rankings"]
                groups = bank[stem + "groups"]
                gold = bank[stem + "truth"]
                ng = int(groups.max()) + 1
                boot = np.random.default_rng(75011 + 919 * b + j).multinomial(
                    ng, np.full(ng, 1 / ng), n
                )
                boot = np.vstack((np.ones(ng), boot)).astype(np.int32)
                hits = count_lists(
                    gold, ranks.reshape(-1, ranks.shape[-1]), groups, boot
                ).reshape(n + 1, len(SEEDS), 4)
                avg = np.einsum("dm,dmh->dh", source, hits)
                per.append(avg[:, 1] - avg[:, 0] - avg[:, 3] + avg[:, 2])
            arr = np.stack(per)
            cases.extend((arr.sum(0) - row) / (len(markers) - 1) for row in arr)
        vals = np.stack(cases, axis=1)
        lo, hi = family_bounds(vals)
        pd.DataFrame(
            [
                (b, m, vals[0, i], lo[i], hi[i])
                for i, (b, m) in enumerate((b, m) for b in (0, 1) for m in markers)
            ],
            columns=["source", "omitted", "interaction", "lo", "hi"],
        ).to_csv(out / "network_leave_one_out.csv", index=False)


def run(inputs, out, jobs, reuse):
    out.mkdir(parents=True, exist_ok=True)
    heads = out / "heads"
    heads.mkdir(exist_ok=True)
    with open_bundle(inputs) as (root, markers):
        tasks = [(root, heads, b, j) for b in range(2) for j in range(len(markers))]
        if reuse:
            hashes = json.loads((out / "lock.json").read_text())["heads"]
        else:
            with ProcessPoolExecutor(jobs) as ex:
                hashes = dict(ex.map(prepare, tasks))
        picks = []
        four_way_choices = []
        tests = []
        for b in range(2):
            utility = []
            rho = []
            for j in range(len(markers)):
                p = heads / f"b{b}_m{j}.npz"
                assert sha(p) == hashes[p.name]
                with np.load(p) as f:
                    utility.append(f["utility"])
                    rho.append(f["rho"])
            util = np.mean(utility, axis=0)
            corr = np.mean(rho, axis=0)
            # In ties keep raw first, then the wider training fraction.
            first = util.argmax(axis=1)
            second = corr.argmax(axis=1)
            third = 2 + 2 * util[:, 2::2].argmax(axis=1)
            broad_indices = np.array(
                [METHODS.index("cens_log20%"), METHODS.index("cens_log10%")]
            )
            broad = broad_indices[util[:, broad_indices].argmax(axis=1)]
            choice_indices = np.array([METHODS.index(name) for name in CHOICE_TARGETS])
            choice_precision = util[:, choice_indices]
            # Arithmetic ties can differ by a last bit after averaging fold precisions.
            tied = np.isclose(
                choice_precision,
                choice_precision.max(axis=1, keepdims=True),
                atol=1e-12,
                rtol=0,
            )
            four_way = choice_indices[tied.argmax(axis=1)]
            for i, seed in enumerate(SEEDS):
                four_way_choices.append(
                    (b, seed, METHODS[four_way[i]], tied[i].sum(), *choice_precision[i])
                )
                picks.append(
                    (
                        b,
                        seed,
                        METHODS[first[i]],
                        METHODS[second[i]],
                        METHODS[third[i]],
                        METHODS[broad[i]],
                    )
                )
            tests.extend(
                [
                    (root, heads, b, j, first, second, third, broad, four_way)
                    for j in range(len(markers))
                ]
            )
        choices = pd.DataFrame(
            picks,
            columns=[
                "source",
                "mask",
                "cv_hits",
                "cv_spearman",
                "cv_hits_quantitative",
                "cv_quantitative_10_or_20",
            ],
        )
        choices.to_csv(out / "source_choices.csv", index=False)
        pd.DataFrame(
            four_way_choices,
            columns=["source", "draw", "selected", "n_tied", *CHOICE_TARGETS],
        ).to_csv(out / "choice_draws.csv", index=False)
        (out / "lock.json").write_text(
            json.dumps(
                {
                    "heads": hashes,
                    "choices": sha(out / "source_choices.csv"),
                    "four_way_choices": sha(out / "choice_draws.csv"),
                    "cutoffs": list(CUTOFFS),
                    "hit_percent": HIT_PERCENT,
                    "slots": 96,
                    "source_only": "Outer source spatial folds, inner spatial CV, same labeled cells, mean held precision or Spearman across all 8 source markers.",
                },
                indent=2,
            )
        )
        with ProcessPoolExecutor(jobs) as ex:
            output = list(ex.map(assess_one, tests))
    data = np.stack([r[2] for r in output]).reshape(
        2, 8, N_BOOT + 1, len(METHODS), len(HIT_PERCENT)
    )
    overall = data.mean(axis=1)
    gap = overall[:, :, 2::2, :] - overall[:, :, 1::2, :]
    effects = gap[:, :, 0, :] - gap[:, :, -1, :]
    ints = effects.transpose(1, 0, 2).reshape(N_BOOT + 1, -1)
    lo, hi = family_bounds(ints)
    pd.DataFrame(
        [
            (b, h, ints[0, z], lo[z], hi[z])
            for z, (b, h) in enumerate((b, h) for b in (0, 1) for h in HIT_PERCENT)
        ],
        columns=["source", "test_high_percent", "interaction", "lo", "hi"],
    ).to_csv(out / "hit_definitions.csv", index=False)
    pd.DataFrame(
        [
            (b, h, q, gap[b, 0, k, t])
            for b in (0, 1)
            for t, h in enumerate(HIT_PERCENT)
            for k, q in enumerate(CUTOFFS)
        ],
        columns=["source", "test_high_percent", "training_upper_percent", "gain"],
    ).to_csv(out / "cutoff_grid.csv", index=False)
    expected = np.array([8.775, 10.1625])
    np.testing.assert_allclose(effects[:, 0, 2], expected, atol=1e-8)
    loc = np.stack([r[3] for r in output]).reshape(2, 8, N_BOOT + 1, 4)
    l = loc.mean(1)
    adj = l[:, :, 1] - l[:, :, 0] - l[:, :, 3] + l[:, :, 2]
    subset = data[:, [m not in EXCLUDED for m in markers]].mean(1)[:, :, :, 2]
    exc = subset[:, :, 2] - subset[:, :, 1] - subset[:, :, -1] + subset[:, :, -2]
    joint = np.stack((adj, exc), axis=2).transpose(1, 0, 2).reshape(N_BOOT + 1, 4)
    lo, hi = family_bounds(joint)
    pd.DataFrame(
        [
            (b, s, joint[0, z], lo[z], hi[z])
            for z, (b, s) in enumerate(
                (b, s)
                for b in (0, 1)
                for s in ("block_median_centered_hits", "omit_CD19_CD123_CD56")
            )
        ],
        columns=["source", "check", "interaction", "lo", "hi"],
    ).to_csv(out / "spatial_check.csv", index=False)
    policies = np.stack([r[4] for r in output]).reshape(2, 8, N_BOOT + 1, -1).mean(1)
    names = CUTOFF_RULES
    pm = policies[:, :, :-1]
    delta = pm - pm[:, :, [5]]
    mat = delta.transpose(1, 0, 2).reshape(N_BOOT + 1, 2 * len(names))
    lo, hi = family_bounds(mat)
    pd.DataFrame(
        [
            (
                b,
                n,
                pm[b, 0, k],
                mat[0, len(names) * b + k],
                lo[len(names) * b + k],
                hi[len(names) * b + k],
            )
            for b in (0, 1)
            for k, n in enumerate(names)
        ],
        columns=["source", "rule", "hits", "delta_vs_fixed_upper20", "lo", "hi"],
    ).to_csv(out / "cutoff_choice.csv", index=False)
    selected = pm[:, :, -1] - pm[:, :, 4]
    lo, hi = family_bounds(selected.T)
    pd.DataFrame(
        {
            "source": [0, 1],
            "source_cv_minus_slot_fraction": selected[:, 0],
            "lo": lo,
            "hi": hi,
        }
    ).to_csv(out / "cutoff_choice_contrast.csv", index=False)
    fixed = overall[:, :, [METHODS.index(name) for name in CHOICE_TARGETS], 2]
    chosen = policies[:, :, -1]
    choice_delta = (chosen[:, :, None] - fixed).transpose(1, 0, 2)
    lo, hi = family_bounds(choice_delta.reshape(N_BOOT + 1, -1))
    pd.DataFrame(
        {
            "choice_hits": np.repeat(chosen[:, 0], len(CHOICE_TARGETS)),
            "fixed_hits": fixed[:, 0, :].ravel(),
            "choice_minus_fixed": choice_delta[0].ravel(),
            "sim_lo": lo,
            "sim_hi": hi,
        },
        index=pd.MultiIndex.from_product(
            [(0, 1), CHOICE_TARGETS], names=["source", "fixed"]
        ),
    ).to_csv(out / "choice_contrasts.csv")
    boundary = pd.DataFrame(
        [row for r in output for row in r[5]],
        columns=[
            "source",
            "marker",
            "mask",
            "method",
            "hits",
            "cross_pair_error_share",
            "below_list_error_share",
        ],
    )
    boundary["marker"] = boundary.marker.map(dict(enumerate(markers)))
    boundary.groupby(["source", "method"])[
        ["hits", "cross_pair_error_share", "below_list_error_share"]
    ].mean().to_csv(out / "rank_errors.csv")
    turns = pd.DataFrame(
        [row for result in output for row in result[9]],
        columns=[
            "source",
            "upper_percent",
            "control",
            "other_rank",
            "entered",
            "left",
            "high_entered",
            "high_left",
        ],
    )
    groups = turns.groupby(["source", "upper_percent", "control", "other_rank"])
    totals = groups[["entered", "left", "high_entered", "high_left"]].sum()
    totals.insert(0, "paired_lists", groups.size())
    totals["net_hits_per_list"] = (
        totals.high_entered - totals.high_left
    ) / totals.paired_lists
    totals.to_csv(out / "rank_exchanges.csv")

    matched = totals.reset_index().query("control != 'raw'")
    keys = ["source", "upper_percent"]
    distance = matched.pivot(
        index=keys, columns="other_rank", values="net_hits_per_list"
    )
    distance = distance[["97-192", "193+"]].set_axis(
        ["next_96_net_hits", "past_192_net_hits"], axis=1
    )
    entered = matched.groupby(keys).entered.sum()
    distance["exchanged"] = entered / matched.groupby(keys).paired_lists.first()
    distance.to_csv(out / "boundary_distance.csv")
    signal = []
    for b, j, v, _, _, _, s, small, big, _ in output:
        signal.append(
            (
                b,
                markers[j],
                s,
                v[0, 0, 2],
                v[0, 2, 2] - v[0, 1, 2],
                v[0, -1, 2] - v[0, -2, 2],
                small,
                big,
            )
        )
    frame = pd.DataFrame(
        signal,
        columns=[
            "source",
            "marker",
            "source_cv_spearman",
            "external_raw_hits",
            "gain20",
            "gain1",
            "block_min_high_fraction",
            "block_max_high_fraction",
        ],
    )
    frame.to_csv(out / "marker_signal.csv", index=False)
    associations = []
    for name, f in [
        ("pooled_16", frame),
        ("A_to_B", frame.query("source==0")),
        ("B_to_A", frame.query("source==1")),
        ("eight_marker_means", frame.groupby("marker").mean(numeric_only=True)),
    ]:
        for var in ("source_cv_spearman", "external_raw_hits"):
            for q in ("gain1", "gain20"):
                associations.append((name, var, q, spearmanr(f[var], f[q]).statistic))
    pd.DataFrame(
        associations, columns=["summary", "signal_proxy", "outcome", "spearman"]
    ).to_csv(out / "associations.csv", index=False)
    network_sensitivity(out)
    print(pd.read_csv(out / "hit_definitions.csv").round(2).to_string(index=False))
    print(pd.read_csv(out / "spatial_check.csv").round(2).to_string(index=False))
    print(pd.read_csv(out / "cutoff_choice.csv").round(2).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--reuse-heads",
        action="store_true",
        help="Verify and reuse the previously fitted source heads",
    )
    args = parser.parse_args()
    with threadpool_limits(1):
        run(args.inputs, args.out, args.jobs, args.reuse_heads)
