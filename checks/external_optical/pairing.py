"""Hold the binary fit penalty and upper-group histogram fixed in the optical transfer."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from study import (
    MARKERS,
    SEEDS,
    TEST,
    TRAIN,
    compensated,
    digest,
    encode,
    hits_curve,
    lock,
    temporal_blocks,
)
from threadpoolctl import threadpool_limits


def fit(inputs, run):
    design = {
        "samples": "Primary 400 labels",
        "cutoffs": [20, 1],
        "minimum_randomizations": 32,
        "rule": "Uniform positive-group grade permutation in balanced rounds. Hold binary-target penalty fixed for all arms, normalize excess to mean one among all high cells.",
        "blocks": "Same held temporal and source trial draws as the original comparison.",
    }
    lock(run, "pairing_protocol.json", design)
    with np.load(run / "trained_400.npz") as ref:
        coefs, penalties = ref["coef"], ref["penalties"]
    masks = [np.load(run / (s + "_recorded.npy")) for s in TRAIN]
    xs = [
        np.load(run / (s + "_features.npy"))[keep].astype(float)
        for s, keep in zip(TRAIN, masks)
    ]
    ys = [compensated(inputs / (s + ".rtdc"))[keep] for s, keep in zip(TRAIN, masks)]
    x, y = np.concatenate(xs), np.concatenate(ys)
    runid = np.concatenate([np.full(len(t), i) for i, t in enumerate(ys)])
    result = {}
    for z, seed in enumerate(SEEDS):
        rg = np.random.default_rng(seed)
        ix = np.concatenate(
            [rg.permutation(np.flatnonzero(runid == i))[:200] for i in (0, 1)]
        )
        xx = x[ix] - x[ix].mean(0)
        gram = xx.T @ xx / len(xx)
        for j in range(2):
            vals, _ = encode(y[ix, j])
            for q, b in ((20, 1), (1, 3)):
                status, t = vals[:, b], vals[:, b + 1]
                hi = np.flatnonzero(status)
                if t[hi].mean() <= 1e-12:
                    raise ValueError("No graded variance")
                grades = t[hi] / t[hi].mean()
                h = len(hi)
                rounds = (32 + h - 1) // h
                cols = np.zeros((len(t), 2 + h * rounds))
                cols[:, 0] = status
                cols[hi, 1] = grades
                rng = np.random.default_rng([85109, int(seed), j, q])
                for i in range(rounds):
                    order = rng.permutation(hi)
                    perm = rng.permutation(grades)
                    for v in range(h):
                        cols[order, 2 + h * i + v] = np.roll(perm, v)
                np.testing.assert_allclose(cols[:, 2:].mean(1), status, atol=1e-10)
                mat = gram.copy()
                mat.flat[:: len(mat) + 1] += penalties[z, j * 5 + b]
                weights = cho_solve(
                    cho_factor(mat, check_finite=False),
                    xx.T @ cols / len(xx),
                    check_finite=False,
                )
                np.testing.assert_allclose(
                    weights[:, 0], coefs[z, :, j * 5 + b], atol=1e-10
                )
                result[f"j{j}_q{q}_z{z}"] = weights
    path = run / "pairing_coefs.npz"
    np.savez_compressed(path, **result)
    lock(run, "pairing_lock.json", {"coefficients": digest(path)})


def top_ranks(scores, ids, n=680):
    out = []
    for s in scores.T:
        ix = np.argpartition(s, -n)[-n:]
        minimum = s[ix].min()
        if (s == minimum).sum() > (s[ix] == minimum).sum():
            ix = np.lexsort((ids, -s))[:n]
        else:
            ix = ix[np.lexsort((ids[ix], -s[ix]))]
        out.append(ix)
    return np.asarray(out, np.int32)


def evaluate(inputs, run):
    baselines = (
        pd.read_csv(run / "lists.csv")
        .query("budget==400")
        .set_index(["sample", "marker", "draw", "method"])
        .hits
    )
    curves = {}
    rows = []
    source = np.random.default_rng(8129).multinomial(40, np.full(40, 1 / 40), 1999)
    source = np.vstack([np.ones(40), source]) / 40
    with np.load(run / "pairing_coefs.npz") as f:
        for k, s in enumerate(TEST):
            keep = np.load(run / (s + "_recorded.npy"))
            x = np.load(run / (s + "_features.npy"))[keep].astype(float)
            y = compensated(inputs / (s + ".rtdc"))[keep]
            ids = np.arange(len(x))
            g = temporal_blocks(len(x)).astype(np.int32)
            w = np.random.default_rng(68191 + k).multinomial(
                32, np.full(32, 1 / 32), 1999
            )
            draws = np.vstack([np.ones(32), w]).astype(np.int32)
            for j, m in enumerate(MARKERS):
                gold = np.lexsort((ids, -y[:, j])).astype(np.int32)
                for q in (20, 1):
                    avg = np.zeros((2000, 3))
                    for z in range(len(SEEDS)):
                        score = x @ f[f"j{j}_q{q}_z{z}"]
                        ranked = top_ranks(score, ids)
                        try:
                            v = hits_curve(gold, ranked, g, draws)
                        except ValueError:
                            v = hits_curve(
                                gold,
                                np.stack(
                                    [np.lexsort((ids, -v)) for v in score.T]
                                ).astype(np.int32),
                                g,
                                draws,
                            )
                        cols = np.c_[v[:, 0], v[:, 1], v[:, 2:].mean(1)]
                        assert cols[0, 0] == baselines[s, m, z, f"binary{q}"]
                        rows.append((s, m, q, z, cols[0, 0], cols[0, 1], cols[0, 2]))
                        avg += cols * source[:, z, None]
                    curves[s, m, q] = avg
    records = []
    for scope in ("individual", "macro"):
        keys = []
        values = []
        for s in TEST:
            for m in MARKERS if scope == "individual" else ("both",):
                for q in (20, 1):
                    v = (
                        curves[s, m, q]
                        if m != "both"
                        else (curves[s, MARKERS[0], q] + curves[s, MARKERS[1], q]) / 2
                    )
                    for name, d in (
                        ("correct_minus_shuffled", v[:, 1] - v[:, 2]),
                        ("shuffled_minus_binary", v[:, 2] - v[:, 0]),
                        ("correct_minus_binary", v[:, 1] - v[:, 0]),
                    ):
                        keys.append((s, m, q, name))
                        values.append(d)
        mat = np.stack(values, axis=1)
        sd = mat[1:].std(0, ddof=1)
        scaled = abs((mat[1:] - mat[0]) / np.maximum(sd, 1e-12))
        critical = np.quantile(scaled.max(axis=1), 0.95)
        for i, key in enumerate(keys):
            records.append(
                (
                    *key,
                    mat[0, i],
                    mat[0, i] - critical * sd[i],
                    mat[0, i] + critical * sd[i],
                    len(keys),
                )
            )
    result = pd.DataFrame(
        records,
        columns=[
            "sample",
            "marker",
            "cutoff",
            "contrast",
            "estimate",
            "lo",
            "hi",
            "family",
        ],
    )
    result.to_csv(run / "pairing.csv", index=False)
    pd.DataFrame(
        rows,
        columns=["sample", "marker", "cutoff", "draw", "binary", "correct", "shuffled"],
    ).to_csv(run / "pairing_cases.csv", index=False)
    print(result.query("marker=='both'").round(2).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(2):
        fit(args.inputs, args.out)
        evaluate(args.inputs, args.out)
