"""Refit the quarter-field encoder on the recorded source cells at the full update budget."""

import argparse
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from pretrain_encoder import SEED, embeddings, fit_map, normalize, train_stage


def fit(cocktail, selection, out):
    if not torch.cuda.is_available():
        raise ValueError("Encoder training requires CUDA")
    with np.load(cocktail) as src, np.load(selection) as subset:
        source = int(src["source"])
        eligible = src["block"] % 4 != 1
        ids = src["ids"]
        selected = np.isin(ids, subset["ids"])
        np.testing.assert_array_equal(ids[eligible], subset["eligible_source_ids"])
        np.testing.assert_array_equal(ids[selected], subset["ids"])
        if np.any(selected & ~eligible) or selected.sum() != (1970, 5125)[source]:
            raise ValueError("The selection does not match the source cocktail bank")
        images = normalize(src["images"], "cuda")
        targets = src["targets"][selected]
    epochs = (66, 68)[source]
    labeled = np.ones(len(targets), dtype=bool)
    network, _, mean, sd = train_stage(
        images[torch.from_numpy(selected).to(images.device)],
        targets,
        labeled,
        ~labeled,
        epochs,
        examples_per_epoch=int(eligible.sum()),
    )
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state": {k: v.cpu() for k, v in network.state_dict().items()},
            "seed": SEED,
            "epoch": epochs,
            "mu": mean.tolist(),
            "sd": sd.tolist(),
        },
        out / f"encoder{source}.pt",
    )
    # Feature normalization and projection use all eligible unlabeled source images.
    hidden = embeddings(network, images[eligible])
    with threadpool_limits(3):
        mapping = fit_map(hidden)
    np.savez_compressed(out / f"encoder{source}.npz", **mapping)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cocktail", type=Path)
    cli.add_argument("selection", type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    fit(args.cocktail, args.selection, args.out)
