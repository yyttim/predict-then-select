"""Cross-acquisition optical replication on the public Nawaz et al. soRT-FDC data."""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from numba import njit
from scipy.linalg import eigh
from scipy.spatial.distance import cdist, pdist
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

TRAIN = ("Figure3_Blood_DNN_Training_1", "Figure3_Blood_DNN_Training_2")
TEST = (
    "Figure3_Blood_DNN_Validation",
    "Figure3d_Blood_Initial",
    "Figure2g_Blood_Initial",
)
MARKERS = ("CD66", "CD14")
BUDGETS = (400, 1600, -1)
METHODS = ("raw", "binary20", "grade20", "binary1", "grade1")
PENALTIES = np.array([0.0005, 0.005, 0.05, 0.5])
SEEDS = np.random.default_rng(5192026).choice(10_000_000, 40, replace=False) + 100000
MORPH = (
    "area_msd",
    "area_ratio",
    "aspect",
    "bright_avg",
    "bright_sd",
    "circ",
    "deform",
    "inert_ratio_cvx",
    "inert_ratio_raw",
    "size_x",
    "size_y",
)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def lock(out, name, obj):
    path = out / name
    if path.exists() and json.loads(path.read_text()) != obj:
        raise RuntimeError(f"Existing {name} differs")
    path.write_text(json.dumps(obj, indent=2) + "\n")


def optical(path):
    with h5py.File(path) as f:
        ev = f["events"]
        n = len(ev["image"])
        h, w = ev["image"].shape[1:]
        marker_free = np.empty((n, 2 * 24 * 24), np.float32)
        morph = np.column_stack([ev[k][:] for k in MORPH])
        posx = ev["pos_x"][:] / f.attrs["imaging:pixel size"]
        posy = ev["pos_y"][:] / f.attrs["imaging:pixel size"]
        side = np.arange(-24, 24)
        for s in range(0, n, 192):
            e = min(s + 192, n)
            raw = ev["image"][s:e]
            mask = ev["mask"][s:e] > 0
            yy = np.rint(posy[s:e]).astype(int)[:, None] + side
            xx = np.rint(posx[s:e]).astype(int)[:, None] + side
            good = (
                (yy[:, :, None] >= 0)
                & (yy[:, :, None] < h)
                & (xx[:, None, :] >= 0)
                & (xx[:, None, :] < w)
            )
            i = np.arange(e - s)[:, None, None]
            yi = np.clip(yy, 0, h - 1)[:, :, None]
            xi = np.clip(xx, 0, w - 1)[:, None, :]
            cut = raw[i, yi, xi].astype(np.float32)
            foreground = mask[i, yi, xi] & good
            center = np.median(cut, axis=(1, 2))[:, None, None]
            contrast = (cut - center) * foreground / 32

            def reduce(z):
                return (
                    z.reshape(len(z), 24, 2, 24, 2)
                    .mean(axis=(2, 4))
                    .reshape(len(z), -1)
                )

            marker_free[s:e] = np.c_[reduce(contrast), reduce(foreground)]
        assert np.isfinite(marker_free).all()
        meta = {
            "events": n,
            "date": str(f.attrs["experiment:date"]),
            "start": str(f.attrs["experiment:time"]),
            "height": h,
            "width": w,
            "setup": str(f.attrs["setup:identifier"]),
            "missing_morphology_entries": int((~np.isfinite(morph)).sum()),
        }
    return marker_free, morph, meta


def compensated(path):
    with h5py.File(path) as f:
        raw = np.stack([f["events/fl2_max"][:], f["events/fl3_max"][:]]).astype(float)
        # Authors' correction: spill 2->3 is 0.025, and 3->2 is 0.100.
        out = np.linalg.solve(np.array([[1.0, 0.100], [0.025, 1.0]]), raw).T
        assert np.isfinite(out).all()
        return out


def recorded(path):
    """An all-zero digitized trace in both fluorescence channels carries no assay."""
    with h5py.File(path) as f:
        events = f["events"]
        keep = np.empty(len(events["image"]), dtype=bool)
        for start in range(0, len(keep), 512):
            sl = slice(start, start + 512)
            a = events["trace/fl2_raw"][sl]
            b = events["trace/fl3_raw"][sl]
            keep[sl] = np.any(a != 0, axis=1) | np.any(b != 0, axis=1)
        return keep


def features(src, out):
    meta = []
    for stem in (*TRAIN, *TEST):
        image, morph, record = optical(src / (stem + ".rtdc"))
        np.save(out / (stem + "_pixels.npy"), image)
        np.save(out / (stem + "_morph.npy"), morph)
        keep = recorded(src / (stem + ".rtdc"))
        np.save(out / (stem + "_recorded.npy"), keep)
        meta.append(
            dict(
                sample=stem,
                assayed=int(keep.sum()),
                absent_trace=int((~keep).sum()),
                **record,
            )
        )

    def read(stem):
        return np.load(out / (stem + "_pixels.npy"), mmap_mode="r"), np.load(
            out / (stem + "_morph.npy")
        )

    xx = np.concatenate([read(s)[0] for s in TRAIN])
    mm = np.concatenate([read(s)[1] for s in TRAIN])
    scales = xx.reshape(len(xx), 2, -1).std(axis=(0, 2)).repeat(24 * 24)
    pca = PCA(
        n_components=56, svd_solver="randomized", iterated_power=3, random_state=520
    )
    pca.fit(xx / scales)
    x = pca.transform(xx / scales)
    del xx
    median = np.nanmedian(np.where(np.isfinite(mm), mm, np.nan), axis=0)
    mm = np.where(np.isfinite(mm), mm, median)
    scaler = StandardScaler().fit(np.c_[x, mm])
    base = np.clip(scaler.transform(np.c_[x, mm]), -9, 9).astype(np.float32)
    centers = base[np.random.default_rng(256).choice(len(base), 256, replace=False)]
    gamma = 0.8 / np.median(pdist(centers, metric="sqeuclidean"))

    def augment(x):
        return np.c_[
            x,
            np.exp(-gamma * cdist(x, centers, metric="sqeuclidean")).astype(np.float32),
        ]

    expanded = augment(base)
    normal = StandardScaler().fit(expanded)
    final = PCA(
        n_components=128, svd_solver="randomized", iterated_power=4, random_state=95
    )
    final.fit(normal.transform(expanded))
    scale = np.sqrt(final.explained_variance_ + 0.02 * final.explained_variance_.mean())
    for stem in (*TRAIN, *TEST):
        x, m = read(stem)
        pieces = []
        m = np.where(np.isfinite(m), m, median)
        for i in range(0, len(m), 4096):
            z = pca.transform(x[i : i + 4096] / scales)
            base = np.clip(scaler.transform(np.c_[z, m[i : i + 4096]]), -9, 9)
            pieces.append(final.transform(normal.transform(augment(base))) / scale)
        v = np.concatenate(pieces).astype(np.float32)
        np.save(out / (stem + "_features.npy"), v)
    pd.DataFrame(meta).to_csv(out / "acquisitions.csv", index=False)


def encode(y):
    ordered = np.sort(y)
    log = np.log(np.maximum(y, 0.001))
    result = [y]
    stats = []
    for q in (20, 1):
        c = ordered[-max(2, (q * len(y) + 99) // 100)]
        b = y >= c
        z = np.maximum(log - np.log(max(c, 0.001)), 0)
        result.extend((b, z))
        stats.append((q, c, b.sum(), (z > 0).sum(), np.sum(y == c)))
    return np.column_stack(result), stats


def ridge(x, t, fold):
    risk = np.zeros((len(PENALTIES), len(t.T)))
    for k in (0, 1, 2, None):
        use = np.ones(len(x), bool) if k is None else fold != k
        c = x[use].mean(0)
        z = x[use] - c
        avg = t[use].mean(0)
        a, v = eigh(z.T @ z / use.sum(), check_finite=False)
        cov = v.T @ (z.T @ (t[use] - avg) / use.sum())
        if k is None:
            penalty = PENALTIES[risk.argmin(0)]
            return v @ (cov / (a[:, None] + penalty)), penalty
        held = (x[~use] - c) @ v
        for p, al in enumerate(PENALTIES):
            risk[p] += ((held @ (cov / (a[:, None] + al)) + avg - t[~use]) ** 2).sum(0)


def temporal_blocks(n):
    return np.arange(n) * 32 // n


def train(src, out):
    masks = [np.load(out / (s + "_recorded.npy")) for s in TRAIN]
    x = np.concatenate(
        [np.load(out / (s + "_features.npy"))[keep] for s, keep in zip(TRAIN, masks)]
    ).astype(float)
    ys = [compensated(src / (s + ".rtdc"))[keep] for s, keep in zip(TRAIN, masks)]
    y = np.concatenate(ys)
    runs = np.concatenate([np.full(len(v), i) for i, v in enumerate(ys)])
    blocks = np.concatenate(
        [32 * i + temporal_blocks(len(v)) for i, v in enumerate(ys)]
    )
    stats = []
    for n in BUDGETS:
        ws = []
        ps = []
        for seed in SEEDS if n > 0 else SEEDS[:1]:
            rg = np.random.default_rng(seed)
            ix = np.concatenate(
                [
                    rg.permutation(np.flatnonzero(runs == i))[
                        : n // 2 if n > 0 else None
                    ]
                    for i in (0, 1)
                ]
            )
            fold = np.full(len(ix), -1)
            for k, grp in enumerate(
                np.array_split(rg.permutation(np.unique(blocks[ix])), 3)
            ):
                fold[np.isin(blocks[ix], grp)] = k
            targets = []
            for j, m in enumerate(MARKERS):
                labels, info = encode(y[ix, j])
                targets.append(labels)
                stats.extend((n, seed, m, *row) for row in info)
            w, p = ridge(x[ix], np.column_stack(targets), fold)
            ws.append(w)
            ps.append(p)
        np.savez_compressed(out / f"trained_{n}.npz", coef=ws, penalties=ps)
    pd.DataFrame(
        stats,
        columns=[
            "budget",
            "draw",
            "marker",
            "pct",
            "cutoff",
            "positive_cells",
            "positive_grades",
            "tied",
        ],
    ).to_csv(out / "label_support.csv", index=False)
    lock(
        out,
        "model_lock.json",
        {p.name: digest(p) for p in sorted(out.glob("trained_*.npz"))},
    )


@njit(cache=True)
def hits_curve(truth, rank, group, draws):
    inv = np.empty_like(truth)
    inv[truth] = np.arange(len(truth))
    counts = np.bincount(group)
    result = np.empty((len(draws), len(rank)), np.int16)
    for b, freq in enumerate(draws):
        m = ((freq * counts).sum() + 9) // 10
        k = 0
        while freq[group[truth[k]]] < m:
            m -= freq[group[truth[k]]]
            k += 1
        for h, order in enumerate(rank):
            slots = 96
            hits = 0
            for i in order:
                t = min(slots, freq[group[i]])
                hits += t if inv[i] < k else min(t, m) if inv[i] == k else 0
                slots -= t
                if slots == 0:
                    break
            if slots:
                raise ValueError("Short prefix")
            result[b, h] = hits
    return result


def score(src, out):
    lock_info = json.loads((out / "model_lock.json").read_text())
    for p, h in lock_info.items():
        assert digest(out / p) == h
    yield_rows = []
    curves = {}
    profiling = []
    qc = []
    for run, s in enumerate(TEST):
        keep = np.load(out / (s + "_recorded.npy"))
        x = np.load(out / (s + "_features.npy"))[keep].astype(float)
        y = compensated(src / (s + ".rtdc"))[keep]
        ids = np.arange(len(x))
        group = temporal_blocks(len(x)).astype(np.int32)
        # The two markers share a common pool and the very same bootstrap blocks.
        freq = np.random.default_rng(68191 + run).multinomial(
            32, np.full(32, 1 / 32), 1999
        )
        draws = np.vstack([np.ones(32), freq]).astype(np.int32)
        for j, m in enumerate(MARKERS):
            truth = np.lexsort((ids, -y[:, j])).astype(np.int32)
            kth = (len(ids) + 9) // 10
            cut = y[truth[kth - 1], j]
            qc.append(
                (
                    s,
                    m,
                    len(x),
                    kth,
                    cut,
                    (y[:, j] <= 0.001).sum(),
                    np.sum(y[:, j] == cut),
                    np.sum(y[:, j] > cut),
                )
            )
            for n in BUDGETS:
                w = np.load(out / f"trained_{n}.npz")["coef"][:, :, j * 5 : (j + 1) * 5]
                B = len(w)
                rw = np.random.default_rng(8129).multinomial(B, np.full(B, 1 / B), 1999)
                rw = np.vstack([np.ones(B), rw]) / B
                total = np.zeros((2000, 5))
                corr = []
                for it, coeff in enumerate(w):
                    scores = x @ coeff
                    ranks = np.stack([np.lexsort((ids, -v)) for v in scores.T]).astype(
                        np.int32
                    )
                    hs = hits_curve(truth, ranks, group, draws)
                    direct = np.isin(ranks[:, :96], truth[:kth]).sum(1)
                    np.testing.assert_array_equal(hs[0], direct)
                    total += rw[:, it, None] * hs
                    for h, meth in enumerate(METHODS):
                        yield_rows.append((s, m, n, it, meth, int(hs[0, h])))
                    if n == 400:
                        cv = []
                        for frac, col in ((0.20, 2), (0.01, 4)):
                            cells = truth[: int(np.ceil(frac * len(x)))]
                            cv.append(
                                spearmanr(scores[cells, col], y[cells, j]).statistic
                            )
                        corr.append(cv)
                curves[n, s, m] = total
                if corr:
                    profiling.append((s, m, *np.nanmean(corr, axis=0)))
    pd.DataFrame(
        qc,
        columns=[
            "sample",
            "marker",
            "candidate_events",
            "high_events",
            "cutoff",
            "nonpositive_or_floor",
            "tied_at_cut",
            "number_strictly_above",
        ],
    ).to_csv(out / "test_quality.csv", index=False)
    pd.DataFrame(
        yield_rows, columns=["sample", "marker", "budget", "draw", "method", "hits"]
    ).to_csv(out / "lists.csv", index=False)
    pd.DataFrame(
        profiling,
        columns=[
            "sample",
            "marker",
            "upper20_within_spearman",
            "upper1_within_spearman",
        ],
    ).to_csv(out / "within_group.csv", index=False)
    data = []
    effects = []
    for n in BUDGETS:
        family = []
        keys = []
        for s in TEST:
            for m in (*MARKERS, "both"):
                t = (
                    curves[n, s, m]
                    if m != "both"
                    else (curves[n, s, MARKERS[0]] + curves[n, s, MARKERS[1]]) / 2
                )
                for h, meth in enumerate(METHODS):
                    data.append((s, m, n, meth, t[0, h]))
                for name, d in (
                    ("gain20", t[:, 2] - t[:, 1]),
                    ("gain1", t[:, 4] - t[:, 3]),
                    ("interaction", t[:, 2] - t[:, 1] - t[:, 4] + t[:, 3]),
                    ("wide_minus_raw", t[:, 2] - t[:, 0]),
                ):
                    keys.append((s, m, n, name))
                    family.append(d)
        family = np.stack(family, axis=1)
        for mscope in ("individual", "both"):
            for c in ["gains", "interaction", "wide_minus_raw"]:
                sel = [
                    i
                    for i, k in enumerate(keys)
                    if (k[1] == "both") == (mscope == "both")
                    and (k[3] in ("gain20", "gain1") if c == "gains" else k[3] == c)
                ]
                v = family[:, sel]
                sd = v[1:].std(0, ddof=1)
                q = np.quantile(
                    np.max(np.abs((v[1:] - v[0]) / np.maximum(sd, 1e-12)), axis=1), 0.95
                )
                for k, i in enumerate(sel):
                    effects.append(
                        (
                            *keys[i],
                            v[0, k],
                            v[0, k] - q * sd[k],
                            v[0, k] + q * sd[k],
                            len(sel),
                        )
                    )
    pd.DataFrame(data, columns=["sample", "marker", "budget", "method", "hits"]).to_csv(
        out / "means.csv", index=False
    )
    df = pd.DataFrame(
        effects,
        columns=[
            "sample",
            "marker",
            "budget",
            "contrast",
            "estimate",
            "lo",
            "hi",
            "family",
        ],
    )
    df.to_csv(out / "effects.csv", index=False)
    print(
        df.query("budget==400 and marker=='both'").round(2).to_string(index=False),
        flush=True,
    )


def main(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    design = {
        "study": "Nawaz et al. (2020), doi:10.1038/s41592-020-0831-y; CC0 data doi:10.6084/m9.figshare.11302595",
        "source": list(TRAIN),
        "candidate": list(TEST),
        "markers": list(MARKERS),
        "decision": "96 candidates per marker/run; measured top-tenth is high; deterministic event-index ties",
        "fluorescence": "Linear inverse spill matrix for FL2/CD66 and FL3/CD14 maximum; raw compensated fluorescence, binary upper 20/1 or positive log excess floored at 0.001",
        "features": "Source-only optical map from 48-pixel brightfield crops with mask contrast/silhouette pooled to 24x24, 56 PCs plus 11 published nonfluorescent morphometrics; standardized 256 RBF expansion and 128 regularized PCs",
        "training": "Both author source files equally represented: 400 labels, 40 deterministic samples, secondary 1600 and all source events. Three disjoint acquisition-time-block folds tune ridge at original four penalties. Source fluorescence cutoffs use only the drawn cells.",
        "eligibility": "For supervision and evaluation require a recorded fluorescence waveform in either assay; both all-zero raw traces indicate absent paired measurements. Optical representation uses every unlabeled source event.",
        "timing": "Three listed held samples selected on documented unsorted acquisition role before evaluation; two dates, donor IDs unavailable. Missing-waveform rule added at quality control after the first unfiltered run.",
        "uncertainty": "1999 paired bootstraps of 32 contiguous held acquisition-order blocks and 40 paired training draws. Shared draws across methods and two markers; within-budget families separate interactions/gains and macro/individual. Conditional on the runs and learned feature map.",
    }
    lock(out, "design.json", design)
    features(args.inputs, out)
    print("Features ready", flush=True)
    train(args.inputs, out)
    print("Source heads locked", flush=True)
    score(args.inputs, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("--out", type=Path, required=True)
    with threadpool_limits(4):
        main(p.parse_args())
