"""Train the four fluorescence objectives and rank complete held-out image pools."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from vendor.reference_model import OptimizedHybridMultiTaskModel

METHODS = ("gate20%", "cens_log20%", "gate1%", "cens_log1%")
SEEDS = np.random.default_rng(5192026).choice(10_000_000, 40, replace=False) + 100000


def training_sample(rows, seed):
    indices, values, counts = [], [], []
    for j in range(8):
        fit = rows["fit"] & (rows["marker"] == j)
        fields = np.unique(rows["field"][fit])
        chosen = np.random.default_rng(seed + j * 551).permutation(fields)[:64]
        ix = np.flatnonzero(fit & np.isin(rows["field"], chosen))
        y = rows["fluorescence"][ix].astype(float)
        ordered = np.sort(y)
        log_values = np.log(np.maximum(y, 1e-3))
        labels = []
        for percent in (20, 1):
            cutoff = ordered[-max(2, (len(y) * percent + 99) // 100)]
            labels.extend(
                (y >= cutoff, np.maximum(log_values - np.log(max(cutoff, 1e-3)), 0))
            )
        target = np.column_stack(labels)
        scale = target.std(axis=0)
        values.append((target - target.mean(axis=0)) / np.where(scale > 0, scale, 1))
        indices.append(ix)
        counts.append(len(ix))
    return np.concatenate(indices), np.concatenate(values), np.asarray(counts)


def normalized_images(images, flip=0):
    if flip & 1:
        images = images.flip(-1)[:, [1, 0, 2, 3]]
    if flip & 2:
        images = images.flip(-2)[:, [0, 1, 3, 2]]
    return (
        images.float()
        .div_(255)
        .sub_(0.5)
        .div_(0.5)
        .contiguous(memory_format=torch.channels_last)
    )


def initialize(checkpoint):
    torch.manual_seed(42)
    model = OptimizedHybridMultiTaskModel(num_proteins=8)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)[
        "state"
    ].copy()
    final = ["regressor.regressor.8.weight", "regressor.regressor.8.bias"]
    for key in final:
        assert state.pop(key).shape[0] == 6
    missing, extra = model.load_state_dict(state, strict=False)
    assert set(missing) == set(final) and not extra
    return model.to(device="cuda", memory_format=torch.channels_last)


def train(checkpoint, seed, images, tags, values, counts):
    model = initialize(checkpoint)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-4, weight_decay=0.01, fused=True
    )
    weights = torch.tensor(len(tags) / (8 * counts), dtype=torch.float32, device="cuda")
    tags = torch.as_tensor(tags, dtype=torch.long, device="cuda")
    target = torch.as_tensor(values.copy(), dtype=torch.float32, device="cuda")
    for _ in range(20):
        model.train()
        order = rng.permutation(len(target))
        for part in np.array_split(order, (len(order) + 255) // 256):
            flip = int(rng.integers(4))
            ix = torch.as_tensor(part, device="cuda")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                predictions = model(normalized_images(images[ix], flip))[1]
            score = predictions.float().gather(1, tags[ix, None]).reshape(-1)
            error = target[ix] - score
            (weights[tags[ix]] * error.square()).mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    return model.eval()


@torch.inference_mode()
def score(model, images, tags):
    values = []
    for start in range(0, len(images), 384):
        part = slice(start, start + 384)
        tensor = torch.from_numpy(images[part].copy()).to("cuda")
        markers = torch.tensor(tags[part], dtype=torch.long, device="cuda")
        predictions = model(normalized_images(tensor))[1]
        values.append(predictions.gather(1, markers[:, None]).ravel().cpu().numpy())
    result = np.concatenate(values)
    assert np.isfinite(result).all()
    return result


def run(inputs, out, sources, draws, methods, encoders=None):
    manifest = json.loads((inputs / "manifest.json").read_text())
    if manifest["format"] != 1:
        raise ValueError("Unsupported image bundle")
    for name, expected in manifest["sha256"].items():
        with (inputs / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Input checksum failed for {name}")
    out.mkdir(parents=True, exist_ok=True)
    for b in sources:
        name = f"encoder{b}.pt"
        checkpoint = (encoders or inputs) / name
        original = manifest["sha256"][name]
        encoder_hash = original
        if encoders is not None:
            with checkpoint.open("rb") as f:
                encoder_hash = hashlib.file_digest(f, "sha256").hexdigest()
        for saved in out.glob(f"b{b}_d*_*.npz"):
            with np.load(saved) as prior:
                trained_from = str(prior.get("encoder_sha256", original))
                if trained_from != encoder_hash:
                    raise ValueError(
                        f"{saved} uses a different encoder. Use a separate --out directory."
                    )
        with np.load(inputs / f"batch{b}_rows.npz") as bank:
            source = dict(bank)
        with np.load(inputs / f"batch{1 - b}_rows.npz") as bank:
            candidate_ids, candidate_markers = bank["ids"], bank["marker"]
        source_images = np.load(inputs / f"batch{b}_images.npy", mmap_mode="r")
        test_images = np.load(inputs / f"batch{1 - b}_images.npy", mmap_mode="r")
        for draw in draws:
            seed = int(SEEDS[draw])
            ix, target, counts = training_sample(source, seed)
            images = torch.from_numpy(source_images[ix]).to("cuda")
            for method in methods:
                path = out / f"b{b}_d{draw:02}_{method}.npz"
                if path.exists():
                    with np.load(path) as prior:
                        np.testing.assert_array_equal(prior["ids"], candidate_ids)
                        saved_scores = prior["scores"]
                        if (
                            prior["seed"].item() != seed
                            or saved_scores.shape != candidate_ids.shape
                            or not np.isfinite(saved_scores).all()
                        ):
                            raise ValueError(f"Invalid saved fit in {path}")
                    continue
                net = train(
                    checkpoint,
                    47021 + 733 * b + seed,
                    images,
                    source["marker"][ix],
                    target[:, METHODS.index(method)],
                    counts,
                )
                scores = score(net, test_images, candidate_markers)
                tmp = path.with_name(f".{path.stem}.{os.getpid()}.npz")
                np.savez_compressed(
                    tmp,
                    ids=candidate_ids,
                    scores=scores,
                    seed=seed,
                    encoder_sha256=encoder_hash,
                )
                tmp.replace(path)
                print(f"Source {b}, draw {draw}, {method}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path, help="Extracted cell-screening-images bundle")
    cli.add_argument("--out", type=Path, default=Path("network-runs"))
    cli.add_argument(
        "--encoders", type=Path, help="Directory of optional source checkpoints"
    )
    cli.add_argument("--sources", type=int, choices=(0, 1), nargs="+", default=(0, 1))
    cli.add_argument(
        "--draws", type=int, choices=range(40), nargs="+", default=range(40)
    )
    cli.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    args = cli.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run(args.inputs, args.out, args.sources, args.draws, args.methods, args.encoders)
