"""Independent RNA-to-antibody replication of the fixed-capacity PBMC screen."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from prepare import MARKERS, get_splits
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

CUTOFFS = (20, 10, 5, 3, 2, 1)
METHODS = ("raw",) + tuple(name for q in CUTOFFS for name in (f"B{q}", f"Z{q}"))
ALPHAS = np.array([0.0005, 0.005, 0.05, 0.5])
SEEDS = np.random.default_rng(9520401).choice(10**8, 40, replace=False)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def gate(y, ref, q):
    n = len(ref)
    h = (n * q + 99) // 100
    ordered = np.sort(ref, axis=0)
    lower, upper = ordered[-h - 1], ordered[-h]
    floor = (np.log1p(lower) + np.log1p(upper)) / 2
    high = (y >= upper).astype(float)
    tied = lower == upper
    if tied.any():
        threshold = upper[tied]
        frac = (h - (ref[:, tied] > threshold).sum(0)) / (
            ref[:, tied] == threshold
        ).sum(0)
        high[:, tied] = (y[:, tied] > threshold) + (y[:, tied] == threshold) * frac
    return high, np.maximum(np.log1p(y) - floor, 0)


def labels(y, ref):
    cols = [y]
    for pct in CUTOFFS:
        b, z = gate(y, ref, pct)
        cols.extend([b, z])
    return np.stack(cols, axis=2).reshape(len(y), -1)


def ridge(x, y, fold):
    loss = np.zeros((4, len(MARKERS) * len(METHODS)))
    for h in (0, 1, 2, None):
        use = np.ones(len(y), bool) if h is None else fold != h
        xt = x[use]
        center = xt.mean(0)
        xt = xt - center
        t = labels(y[use], y[use])
        mu = t.mean(0)
        eig, v = eigh(xt.T @ xt / len(xt), check_finite=False)
        rhs = v.T @ (xt.T @ (t - mu) / len(xt))
        if h is None:
            selected = ALPHAS[loss.argmin(axis=0)]
            return (
                v @ (rhs / (eig[:, None] + selected)),
                selected.reshape(len(MARKERS), -1),
                xt,
            )
        held = (x[~use] - center) @ v
        valid = labels(y[~use], y[use])
        for j, alpha in enumerate(ALPHAS):
            err = held @ (rhs / (eig[:, None] + alpha)) + mu - valid
            loss[j] += (err * err).sum(0)


def shuffled(x, y, penalties, q, seed):
    """Randomize only measured positive grades; freeze the binary target penalty."""
    high, excess = gate(y, y, q)
    h = (len(y) * q + 99) // 100
    np.testing.assert_allclose(high.sum(0), h)
    nperm = h * ((16 + h - 1) // h)
    weights = []
    n = len(x)
    eigen, vec = eigh(x.T @ x / n, check_finite=False)
    op = vec.T @ x.T / n
    qc = []
    rng = np.random.default_rng([int(seed), q, 32805])
    for j in range(y.shape[1]):
        m = excess[:, j].sum() / h
        b = high[:, j]
        z = excess[:, j] / m if m > 0 else excess[:, j]
        one = np.flatnonzero(b == 1)
        tie = np.flatnonzero((b > 0) & (b < 1))
        extra = h - len(one)
        assert extra == 0 or (len(tie) > extra and np.all(z[tie] == 0))
        values = np.r_[z[one], np.zeros(extra)]
        t = np.empty((n, nperm + 2))
        t[:, 0] = b
        t[:, 1] = z
        t[:, 2:] = 0
        for start in range(0, nperm, h):
            ix = rng.permutation(h)
            val = rng.permutation(values)
            for i in range(h):
                add = (
                    rng.choice(tie, extra, replace=False) if extra else np.empty(0, int)
                )
                chosen = np.r_[one, add][ix]
                t[chosen, start + 2 + i] = np.roll(val, i)
        if not extra and m > 0:
            np.testing.assert_allclose(t[:, 2:].mean(axis=1), b, atol=5e-12)
        if m > 0:
            np.testing.assert_allclose(t[:, 2:].sum(axis=0), h, atol=1e-10)
        alpha = penalties[j, METHODS.index(f"B{q}")]
        weights.append(vec @ ((op @ t) / (eigen[:, None] + alpha)))
        qc.append((len(tie), int(extra), int(np.count_nonzero(z)), nperm))
    return np.stack(weights), qc


def fit_source(task):
    prepared, cache, name, index = task
    with np.load(prepared / "cells.npz") as f:
        donors, batches = f["donors"], f["batches"]
        tr, _ = get_splits(donors, batches)[name]
        y = f["proteins"][tr]
    x = np.load(prepared / f"{name}_features.npy", mmap_mode="r")[tr].astype(float)
    group = donors[tr]
    dest = cache / name
    dest.mkdir(exist_ok=True, parents=True)
    qc = []
    with threadpool_limits(2):
        for i, seed in enumerate([*SEEDS, 0]):
            rng = np.random.default_rng([int(seed), 9341, index])
            keep = (
                rng.choice(len(y), 400, replace=False)
                if i < len(SEEDS)
                else np.arange(len(y))
            )
            order = rng.permutation(np.unique(group[keep]))
            folds = np.empty(len(keep), int)
            for h, part in enumerate(np.array_split(order, 3)):
                folds[np.isin(group[keep], part)] = h
            assert len(np.unique(folds)) == 3
            weight, alpha, xx = ridge(x[keep], y[keep], folds)
            output = {"coef": weight, "penalties": alpha, "seed": seed, "train": keep}
            if i < len(SEEDS) and not name.startswith("source_"):
                for q in (20, 1):
                    output[f"perms{q}"], checks = shuffled(xx, y[keep], alpha, q, seed)
                    qc.extend(
                        (name, i, MARKERS[j], q, *check)
                        for j, check in enumerate(checks)
                    )
            np.savez(dest / f"{i:02}.npz", **output)
    return name, qc


def high_group(y):
    k = (len(y) + 9) // 10
    c = np.partition(y, len(y) - k)[len(y) - k]
    gt = y > c
    eq = y == c
    frac = (k - gt.sum()) / eq.sum()
    return gt + eq * frac, (int(eq.sum()), float(frac))


def hits(scores, high, k=96):
    """Expected top-k intersections with uniform choices within a tied boundary."""
    cut = np.partition(scores, len(scores) - k, axis=0)[len(scores) - k]
    gt = scores > cut
    eq = scores == cut
    rem = (k - gt.sum(0)) / eq.sum(0)
    return high @ gt + (high @ eq) * rem


def assess_source(task):
    prepared, cache, name = task
    with np.load(prepared / "cells.npz") as v:
        donors, batches = v["donors"], v["batches"]
        test = get_splits(donors, batches)[name][1]
        all_y = v["proteins"][test]
        all_d = donors[test]
    all_x = np.load(prepared / f"{name}_features.npy", mmap_mode="r")[test].astype(
        float
    )
    rows = []
    perm_rows = []
    ties = []
    with threadpool_limits(2):
        for d in np.unique(all_d):
            use = all_d == d
            x = all_x[use]
            y = all_y[use]
            gold = [high_group(z) for z in y.T]
            ties.extend(
                (name, d, MARKERS[j], len(x), *g[1]) for j, g in enumerate(gold)
            )
            for i in range(len(SEEDS) + 1):
                with np.load(cache / name / f"{i:02}.npz") as f:
                    limits = (x @ f["coef"]).reshape(len(x), len(MARKERS), len(METHODS))
                    for j, mark in enumerate(MARKERS):
                        counts = hits(limits[:, j, :], gold[j][0])
                        rows.extend(
                            (name, d, i, len(f["train"]), mark, m, float(c))
                            for m, c in zip(METHODS, counts)
                        )
                    for q in (20, 1):
                        if f"perms{q}" not in f:
                            continue
                        for j, w in enumerate(f[f"perms{q}"]):
                            yy = hits(x @ w, gold[j][0])
                            np.testing.assert_allclose(
                                yy[0],
                                hits(
                                    limits[:, j, [METHODS.index(f"B{q}")]].reshape(
                                        -1, 1
                                    ),
                                    gold[j][0],
                                )[0],
                                atol=1e-7,
                            )
                            perm_rows.append(
                                (
                                    name,
                                    d,
                                    i,
                                    MARKERS[j],
                                    q,
                                    yy[0],
                                    yy[1],
                                    yy[2:].mean(),
                                    len(yy) - 2,
                                )
                            )
    return rows, perm_rows, ties


def aggregate(cases, perms, out):
    cases["method"] = pd.Categorical(cases.method, categories=METHODS)
    pivot = cases.pivot(
        index=["protocol", "held", "draw", "marker"], columns="method", values="hits"
    )
    for q in CUTOFFS:
        pivot[f"gain{q}"] = pivot[f"Z{q}"] - pivot[f"B{q}"]
    pivot["interaction"] = pivot["gain20"] - pivot["gain1"]
    pivot = pivot.reset_index()
    pivot["transfer"] = np.where(
        pivot.protocol.str.startswith("source_"), "batch_holdout", "donor_holdout"
    )
    pivot["budget"] = np.where(pivot.draw == len(SEEDS), "all", "400")
    names = [*METHODS, *[f"gain{q}" for q in CUTOFFS], "interaction"]
    donor = pivot.groupby(["transfer", "budget", "held"])[names].mean().reset_index()
    donor.to_csv(out / "donors.csv", index=False)
    pivot.groupby(["transfer", "budget", "marker"])[names].mean().to_csv(
        out / "markers.csv"
    )
    rng = np.random.default_rng(910725)
    results = []
    for (transfer, budget), grp in pivot.groupby(["transfer", "budget"]):
        g = grp.groupby(["held", "draw"])[names].mean()
        val = np.stack(
            [v.to_numpy() for _, v in g.groupby(level="held")]
        )  # donor, fitted draw, statistic
        both = np.zeros((1999, len(names)))
        dw = rng.multinomial(len(val), np.full(len(val), 1 / len(val)), 1999) / len(val)
        for d, x in enumerate(val):
            sw = rng.multinomial(len(x), np.full(len(x), 1 / len(x)), 1999) / len(x)
            both += dw[:, d, None] * (sw @ x)
        mid = val.mean(axis=(0, 1))
        for j, col in enumerate(names):
            lo, hi = np.quantile(both[:, j], [0.025, 0.975])
            results.append(
                (
                    transfer,
                    budget,
                    col,
                    mid[j],
                    lo,
                    hi,
                    int((val.mean(axis=1)[:, j] > 0).sum()),
                )
            )
    pd.DataFrame(
        results,
        columns=[
            "transfer",
            "budget",
            "statistic",
            "mean",
            "lo",
            "hi",
            "positive_donors",
        ],
    ).to_csv(out / "summary.csv", index=False)
    perms["observed_minus_shuffled"] = perms.observed - perms.shuffled
    perms["shuffled_minus_binary"] = perms.shuffled - perms.binary
    keys = [
        "binary",
        "observed",
        "shuffled",
        "observed_minus_shuffled",
        "shuffled_minus_binary",
    ]
    pdon = perms.groupby(["training_upper_percent", "held"])[keys].mean().reset_index()
    pdon.to_csv(out / "pairing_donors.csv", index=False)
    pdon.groupby("training_upper_percent")[keys].mean().to_csv(out / "pairing.csv")
    rng = np.random.default_rng(849120)
    intervals = []
    for fraction, grp in perms.groupby("training_upper_percent"):
        cols = ["observed_minus_shuffled", "shuffled_minus_binary"]
        by_draw = grp.groupby(["held", "draw"])[cols].mean()
        by_donor = np.stack([v.to_numpy() for _, v in by_draw.groupby(level="held")])
        n_donors, n_draws, _ = by_donor.shape
        resamples = np.zeros((1999, len(cols)))
        donor_prob = np.full(n_donors, 1 / n_donors)
        draw_prob = np.full(n_draws, 1 / n_draws)
        donor_weight = rng.multinomial(n_donors, donor_prob, len(resamples)) / n_donors
        for i, values in enumerate(by_donor):
            draws = rng.multinomial(n_draws, draw_prob, len(resamples)) / n_draws
            resamples += donor_weight[:, i, None] * (draws @ values)
        for j, col in enumerate(cols):
            estimate = by_donor[:, :, j].mean()
            low, high = np.quantile(resamples[:, j], [0.025, 0.975])
            intervals.append((fraction, col, estimate, low, high))
    pd.DataFrame(
        intervals, columns=["training_upper_percent", "contrast", "mean", "lo", "hi"]
    ).to_csv(out / "pairing_intervals.csv", index=False)


def run(prepared, cache, out, jobs):
    out.mkdir(exist_ok=True, parents=True)
    cache.mkdir(exist_ok=True, parents=True)
    spec = Path(__file__).resolve().parent
    for f in ("design.json", "pairing_design.json"):
        path = out / f
        if path.exists():
            assert sha(path) == sha(spec / f)
        else:
            path.write_bytes((spec / f).read_bytes())
    with np.load(prepared / "cells.npz") as f:
        names = list(get_splits(f["donors"], f["batches"]))
    if not (out / "head_hashes.json").exists():
        with ProcessPoolExecutor(jobs) as ex:
            qc = []
            for key, rows in ex.map(
                fit_source, [(prepared, cache, key, i) for i, key in enumerate(names)]
            ):
                qc.extend(rows)
                print("Fitted", key, flush=True)
        pd.DataFrame(
            qc,
            columns=[
                "protocol",
                "draw",
                "marker",
                "training_upper_percent",
                "tied_cells",
                "tied_slots",
                "nonzero_grades",
                "assignments",
            ],
        ).to_csv(out / "training_support.csv", index=False)
        (out / "head_hashes.json").write_text(
            json.dumps(
                {
                    str(p.relative_to(cache)): sha(p)
                    for p in sorted(cache.glob("*/*.npz"))
                },
                sort_keys=True,
            )
        )
    hashes = json.loads((out / "head_hashes.json").read_text())
    assert len(hashes) == len(names) * (len(SEEDS) + 1)
    for p, h in hashes.items():
        assert sha(cache / p) == h
    print(
        "Verified all frozen source coefficients; now evaluating held protein measurements.",
        flush=True,
    )
    rows = []
    perms = []
    ties = []
    with ProcessPoolExecutor(jobs) as ex:
        for a, b, c in ex.map(
            assess_source, [(prepared, cache, name) for name in names]
        ):
            rows += a
            perms += b
            ties += c
    cases = pd.DataFrame(
        rows,
        columns=[
            "protocol",
            "held",
            "draw",
            "training_cells",
            "marker",
            "method",
            "hits",
        ],
    )
    pairing = pd.DataFrame(
        perms,
        columns=[
            "protocol",
            "held",
            "draw",
            "marker",
            "training_upper_percent",
            "binary",
            "observed",
            "shuffled",
            "permutations",
        ],
    )
    cases.to_csv(out / "cases.csv.gz", index=False)
    pairing.to_csv(out / "pairing_cases.csv.gz", index=False)
    pd.DataFrame(
        ties,
        columns=[
            "protocol",
            "held",
            "marker",
            "candidates",
            "tied_at_hit_gate",
            "fractional_hit",
        ],
    ).to_csv(out / "test_ties.csv", index=False)
    aggregate(cases, pairing, out)
    print(
        pd.read_csv(out / "summary.csv")
        .query("statistic in ('gain20','gain1','interaction','raw')")
        .round(3)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prepared", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    run(args.prepared, args.cache, args.out, args.jobs)
