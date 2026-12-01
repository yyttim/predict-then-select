"""Evaluate the optical scores from a complete end-to-end retraining run."""

import argparse
import json
from pathlib import Path

import numpy as np

from reproduce import N_BOOT, SEEDS
from verify_network import count_lists, recount

METHODS = ("gate20%", "cens_log20%", "gate1%", "cens_log1%")


def build_shortlists(inputs, scores, output):
    manifest = json.loads((inputs / "manifest.json").read_text())
    markers = manifest["markers"]
    packed = {
        "format": 1,
        "masks": SEEDS,
        "markers": markers,
        "methods": METHODS,
        "resamples": N_BOOT,
    }
    sizes = np.empty((2, len(markers)), dtype=int)
    for b in (0, 1):
        source_hash = None
        original = manifest.get("sha256", {}).get(f"encoder{b}.pt", "")
        with np.load(inputs / f"batch{1 - b}_rows.npz") as rows:
            ids, measured, tags, blocks = [
                rows[k] for k in ("ids", "fluorescence", "marker", "block")
            ]
        pools = [np.flatnonzero(tags == j) for j in range(len(markers))]
        ranks = []
        for idx in pools:
            if len(idx) > np.iinfo(np.uint16).max + 1:
                raise ValueError("Candidate pool exceeds the shortlist index format")
            ranks.append(
                np.empty((len(SEEDS), len(METHODS), len(idx)), dtype=np.uint16)
            )
        for m, seed in enumerate(SEEDS):
            for k, method in enumerate(METHODS):
                file = scores / f"b{b}_d{m:02}_{method}.npz"
                with np.load(file) as result:
                    encoder_hash = str(result.get("encoder_sha256", original))
                    if source_hash is not None and encoder_hash != source_hash:
                        raise ValueError(
                            f"Source {b} has scores from different starting encoders"
                        )
                    source_hash = encoder_hash
                    np.testing.assert_array_equal(result["ids"], ids)
                    assert result["seed"].item() == seed
                    prediction = result["scores"]
                    if (
                        prediction.shape != ids.shape
                        or not np.isfinite(prediction).all()
                    ):
                        raise ValueError(f"Invalid candidate scores in {file}")
                for idx, table in zip(pools, ranks):
                    table[m, k] = np.lexsort((ids[idx], -prediction[idx]))
        for j, (idx, table) in enumerate(zip(pools, ranks)):
            gold = np.lexsort((ids[idx], -measured[idx])).astype(np.uint16)
            groups, group = np.unique(blocks[idx], return_inverse=True)
            rng = np.random.default_rng(75011 + b * 919 + j)
            spatial = rng.multinomial(
                len(groups), np.full(len(groups), 1 / len(groups)), N_BOOT
            )
            spatial = np.vstack((np.ones(len(groups)), spatial)).astype(np.int32)
            width = min(256, len(idx))
            while True:
                selected = np.ascontiguousarray(table[:, :, :width])
                try:
                    count_lists(
                        gold,
                        selected.reshape(-1, width),
                        group.astype(np.int32),
                        spatial,
                    )
                    break
                except ValueError:
                    if width == len(idx):
                        raise
                    width = min(width * 2, len(idx))
            prefix = f"b{b}_a{j}_"
            packed[prefix + "truth"] = gold
            packed[prefix + "groups"] = group.astype(np.int32)
            packed[prefix + "rankings"] = selected
            sizes[b, j] = len(idx)
    packed["pool_sizes"] = sizes
    np.savez_compressed(output, **packed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path, help="Extracted cell-screening-images bundle")
    cli.add_argument("scores", type=Path, help="Output directory from finetune.py")
    cli.add_argument("--out", type=Path, default=Path("reproduced"))
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    archive = args.out / "refit_shortlists.npz"
    build_shortlists(args.inputs, args.scores, archive)
    _, effects, _ = recount(archive, out=args.out)
    print(effects.round(3).to_string(index=False))
