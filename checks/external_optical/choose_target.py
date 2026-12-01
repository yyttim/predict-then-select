"""Choose a regression target on source acquisitions before ranking held brightfield runs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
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
    ridge,
    temporal_blocks,
)
from threadpoolctl import threadpool_limits

OPTIONS = ("raw", "B10", "Z10", "Z20")
N_BLOCKS = 32
N_BOOT = 1999


def response(y):
    """Columns follow the fixed tie order within each marker."""
    markers = []
    for values in y.T:
        original, _ = encode(values)
        cut = np.sort(values)[-int(np.ceil(len(values) / 10))]
        excess = np.maximum(
            np.log(np.maximum(values, 0.001)) - np.log(max(cut, 0.001)), 0.0
        )
        markers.append(np.column_stack((values, values >= cut, excess, original[:, 2])))
    return np.column_stack(markers)


def folds(blocks, rng):
    groups = np.array_split(rng.permutation(np.unique(blocks)), 3)
    return np.select([np.isin(blocks, group) for group in groups], [0, 1, 2], -1)


def load_acquisition(raw, prepared, name):
    keep = np.load(prepared / f"{name}_recorded.npy")
    x = np.load(prepared / f"{name}_features.npy", mmap_mode="r")[keep].astype(float)
    return x, compensated(raw / f"{name}.rtdc")[keep]


def validation_hits(x, y, ids, coefficients, slots):
    """Return pooled hits for the two markers, breaking ties by acquisition order."""
    scores = (x @ coefficients).reshape(len(x), len(MARKERS), len(OPTIONS))
    out = np.zeros((len(slots), len(OPTIONS)), dtype=int)
    for j in range(len(MARKERS)):
        high = np.zeros(len(x), bool)
        high[np.lexsort((ids, -y[:, j]))[: int(np.ceil(len(x) / 10))]] = True
        for h, col in enumerate(scores[:, j, :].T):
            ordered = high[np.lexsort((ids, -col))]
            out[:, h] += np.cumsum(ordered)[slots - 1]
    return out


def fit(raw, prepared, out):
    # The count of eligible candidate events is the only held-run input to this stage.
    sizes = np.array([np.load(prepared / f"{s}_recorded.npy").sum() for s in TEST])
    slots = np.ceil(200 * 96 / sizes).astype(int)
    design = {
        "choices_in_tie_order": list(OPTIONS),
        "held": dict(zip(TEST, sizes.tolist())),
        "validation_slots_per_source_acquisition": slots.tolist(),
        "selection": "For each original 200+200 source draw, leave either acquisition out. "
        "Tune each marker and target by squared loss in three time-block folds of the other "
        "acquisition. Create targets from that training acquisition's purchased cells, "
        "as in the original ridge protocol. Average precision across two markers and two "
        "validation acquisitions at ceil(200*96/N) places. Use the first maximum.",
        "final_fit": "Refit on the original pooled 400 cells with the original block folds.",
        "inference": "1999 paired resamples of training draws and 32 held acquisition-order "
        "blocks. One simultaneous 95% interval family for all 12 policy-versus-fixed "
        "comparisons. Conditional on the study acquisitions and source optical map.",
        "timing": "Retrospective extension following analysis of these acquisitions. "
        "The four options and evaluation rules were fixed before fitting this policy.",
    }
    lock(out, "choice_design.json", design)
    source = [load_acquisition(raw, prepared, name) for name in TRAIN]
    x = np.concatenate([v[0] for v in source])
    y = np.concatenate([v[1] for v in source])
    n = len(source[0][0])
    blocks = np.concatenate(
        [i * N_BLOCKS + temporal_blocks(len(v[0])) for i, v in enumerate(source)]
    )
    coefs, picks, rows = [], [], []
    for draw, seed in enumerate(SEEDS):
        rng = np.random.default_rng(seed)
        ix = np.r_[rng.permutation(n)[:200], n + rng.permutation(len(x) - n)[:200]]
        fold = folds(blocks[ix], rng)
        w, _ = ridge(x[ix], response(y[ix]), fold)
        coefs.append(w)
        total_hits = np.zeros((len(TEST), len(OPTIONS)), int)
        for fitting in (0, 1):
            fit_ix = ix[(ix >= n) == bool(fitting)]
            val_ix = ix[(ix >= n) != bool(fitting)]
            inner_rng = np.random.default_rng([111041, int(seed), fitting])
            w, _ = ridge(
                x[fit_ix], response(y[fit_ix]), folds(blocks[fit_ix], inner_rng)
            )
            total_hits += validation_hits(x[val_ix], y[val_ix], val_ix, w, slots)
        choice = total_hits.argmax(axis=1)
        picks.append(choice)
        for i, name in enumerate(TEST):
            rows.append(
                (
                    name,
                    draw,
                    int(seed),
                    slots[i],
                    OPTIONS[choice[i]],
                    np.sum(total_hits[i] == total_hits[i].max()),
                    *(total_hits[i] / (4 * slots[i])),
                )
            )
    pd.DataFrame(
        rows,
        columns=[
            "sample",
            "draw",
            "seed",
            "validation_slots",
            "choice",
            "tied_maxima",
            *OPTIONS,
        ],
    ).to_csv(out / "choice_source.csv", index=False)
    np.savez_compressed(out / "choice_fits.npz", coefficients=coefs, picks=picks)
    lock(
        out,
        "choice_lock.json",
        {
            name: digest(out / name)
            for name in ("choice_design.json", "choice_source.csv", "choice_fits.npz")
        },
    )


def simultaneous_widths(delta):
    """95% maximum-standardized-deviation widths for one family of paired contrasts."""
    sd = delta[1:].std(axis=0, ddof=1)
    z = abs(delta[1:] - delta[0]) / np.where(sd > 0, sd, 1)
    return np.quantile(z.reshape(len(z), -1).max(axis=1), 0.95) * sd


def evaluate(raw, prepared, out):
    for name, sha in json.loads((out / "choice_lock.json").read_text()).items():
        if digest(out / name) != sha:
            raise ValueError(f"Changed source result: {name}")
    with np.load(out / "choice_fits.npz") as saved:
        ws, picks = saved["coefficients"], saved["picks"]
    n_draws = len(SEEDS)
    weights = np.random.default_rng(8129).multinomial(
        n_draws, np.full(n_draws, 1 / n_draws), N_BOOT
    )
    weights = np.vstack((np.ones(n_draws), weights)) / n_draws
    curves = np.zeros((N_BOOT + 1, len(TEST), len(OPTIONS) + 1))
    lists = []
    for r, name in enumerate(TEST):
        x, y = load_acquisition(raw, prepared, name)
        ids = np.arange(len(y))
        blocks = temporal_blocks(len(y)).astype(np.int32)
        freq = np.random.default_rng(68191 + r).multinomial(
            N_BLOCKS, np.full(N_BLOCKS, 1 / N_BLOCKS), N_BOOT
        )
        boot = np.vstack((np.ones(N_BLOCKS), freq)).astype(np.int32)
        for j, marker in enumerate(MARKERS):
            truth = np.lexsort((ids, -y[:, j])).astype(np.int32)
            cols = slice(j * len(OPTIONS), (j + 1) * len(OPTIONS))
            for d, w in enumerate(ws):
                ranks = np.stack(
                    [np.lexsort((ids, -v)) for v in (x @ w[:, cols]).T]
                ).astype(np.int32)
                hits = hits_curve(truth, ranks, blocks, boot)
                direct = np.isin(ranks[:, :96], truth[: int(np.ceil(len(y) / 10))]).sum(
                    axis=1
                )
                np.testing.assert_array_equal(hits[0], direct)
                chosen = picks[d, r]
                cases = np.column_stack((hits, hits[:, chosen]))
                curves[:, r, :] += weights[:, d, None] * cases / len(MARKERS)
                lists.append((name, marker, d, OPTIONS[chosen], *cases[0]))
    frame = pd.DataFrame(
        lists, columns=["sample", "marker", "draw", "choice", *OPTIONS, "policy"]
    )
    frame.to_csv(out / "choice_lists.csv", index=False)
    # Reproduce all 480 existing raw and Z20 lists, without using them to fit or select.
    archived = pd.read_csv(prepared / "lists.csv").query("budget == 400")
    key = ["sample", "marker", "draw"]
    orig = archived.pivot(index=key, columns="method", values="hits").sort_index()
    replay = frame.set_index(key).sort_index()
    pd.testing.assert_index_equal(replay.index, orig.index)
    np.testing.assert_array_equal(replay[["raw", "Z20"]], orig[["raw", "grade20"]])
    delta = curves[:, :, [-1]] - curves[:, :, :-1]
    width = simultaneous_widths(delta)
    rows = []
    for r, s in enumerate(TEST):
        for h, method in enumerate(OPTIONS):
            effect = delta[0, r, h]
            rows.append(
                (
                    s,
                    method,
                    (picks[:, r] == h).sum(),
                    n_draws,
                    curves[0, r, -1],
                    curves[0, r, h],
                    effect,
                    effect - width[r, h],
                    effect + width[r, h],
                )
            )
    result = pd.DataFrame(
        rows,
        columns=[
            "sample",
            "fixed_target",
            "times_chosen",
            "draws",
            "policy_hits",
            "fixed_hits",
            "policy_minus_fixed",
            "lo",
            "hi",
        ],
    )
    result.to_csv(out / "choice_contrasts.csv", index=False)
    graded = curves[:, :, OPTIONS.index("Z20")]
    binary = curves[:, :, OPTIONS.index("B10")]
    fixed_delta = graded - binary
    fixed_width = simultaneous_widths(fixed_delta)
    pd.DataFrame(
        {
            "sample": TEST,
            "Z20": graded[0],
            "B10": binary[0],
            "Z20_minus_B10": fixed_delta[0],
            "lo": fixed_delta[0] - fixed_width,
            "hi": fixed_delta[0] + fixed_width,
        }
    ).to_csv(out / "fixed_grade20_binary10.csv", index=False, float_format="%.6f")
    print(result.round(2).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "evaluate"))
    parser.add_argument("inputs", type=Path, help="Directory of the five .rtdc files")
    parser.add_argument("prepared", type=Path, help="Output directory of study.py")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(2):
        (fit if args.stage == "fit" else evaluate)(args.inputs, args.prepared, args.out)
