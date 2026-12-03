"""Recover a source-cocktail encoder and its optical feature map from BSCCMNIST."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist, pdist
from sklearn.preprocessing import StandardScaler

from vendor.reference_model import OptimizedHybridMultiTaskModel

CHANNELS = ("DPC_Left", "DPC_Right", "DPC_Top", "DPC_Bottom")
SEED = 42
EPOCHS = 80


def spatial_blocks(rows):
    blocks = np.empty(len(rows), dtype=np.int32)
    for _, slide in rows.groupby("data_path"):
        fields = slide[["fov_center_x", "fov_center_y"]].drop_duplicates()
        axes = []
        for axis in fields:
            edges = pd.qcut(fields[axis], 8, retbins=True)[1]
            edges[0], edges[-1] = -np.inf, np.inf
            axes.append(pd.cut(slide[axis], edges, labels=False).to_numpy())
        blocks[slide.index] = 8 * axes[0] + axes[1]
    return blocks


def planes(path, channels):
    """Decode the release's channel-wise Zarr v2 chunks, including edge padding."""
    from numcodecs import get_codec

    spec = json.loads((path / ".zarray").read_text())
    if (
        spec["zarr_format"] != 2
        or spec["shape"][1:] != [28, 28]
        or spec["chunks"] != [1, 96, 96]
        or spec["order"] != "C"
        or spec["filters"]
        or spec.get("dimension_separator", ".") != "."
    ):
        raise ValueError(f"Unexpected BSCCMNIST array layout at {path}")
    codec = get_codec(spec["compressor"])
    images = []
    for channel in channels:
        chunk = codec.decode((path / f"{channel}.0.0").read_bytes())
        image = np.frombuffer(chunk, dtype=spec["dtype"]).reshape(96, 96)
        images.append(image[:28, :28])
    return np.stack(images)


def prepare(raw, out):
    metadata = json.loads((raw / "BSCCM_global_metadata.json").read_text())
    channels = [metadata["led_array"]["channel_names"].index(name) for name in CHANNELS]
    columns = [
        "global_index",
        "batch",
        "antibodies",
        "data_path",
        "fov_center_x",
        "fov_center_y",
    ]
    with (raw / "BSCCM_index.csv").open("rb") as index_file:
        index = pd.read_csv(index_file, usecols=columns)
    rows = index[(index.batch == 1) & (index.antibodies == "all")].reset_index(
        drop=True
    )
    if len(rows) != 27074 or not rows.global_index.is_unique:
        raise ValueError("Expected the complete 28 × 28 BSCCMNIST cocktail slides")
    blocks = spatial_blocks(rows)
    images = np.empty((len(rows), 4, 28, 28), np.uint8)
    targets = np.full((len(rows), 6), np.nan, np.float32)
    y, x = np.indices((28, 28)) - 13.5
    inside = x * x + y * y <= 14**2
    store = raw / "BSCCM_images.zarr"
    for i, row in enumerate(rows.itertuples(index=False)):
        slide = store / row.data_path
        name = f"cell_{row.global_index}"
        image = planes(slide / "led_array" / name, channels)
        if image.max() > 255:
            raise ValueError(f"Unexpected optical range in {name}")
        images[i] = image
        if blocks[i] % 4 != 1:
            bands = planes(slide / "fluor" / name, range(6)).astype(np.float32)
            targets[i] = bands[:, inside].mean(1) - bands[:, ~inside].mean(1)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "batch1.npz",
        ids=rows.global_index.to_numpy(),
        images=images,
        targets=targets,
        block=blocks,
        source=1,
    )


def normalize(images, device):
    return (
        torch.as_tensor(images, device=device, dtype=torch.float32)
        .div_(255)
        .sub_(0.5)
        .div_(0.5)
    )


def reflect(images, flip):
    if flip & 1:
        images = images.flip(-1)[:, [1, 0, 2, 3]]
    if flip & 2:
        images = images.flip(-2)[:, [0, 1, 3, 2]]
    return images


def init_model(device):
    torch.manual_seed(SEED)
    return OptimizedHybridMultiTaskModel(num_proteins=6).to(device)


def train_stage(
    images, targets, training, validation, epochs, *, examples_per_epoch=None
):
    device = images.device
    ids = torch.as_tensor(np.flatnonzero(training), device=device)
    held = torch.as_tensor(np.flatnonzero(validation), device=device)
    y = targets[training].astype(np.float64)
    mu, sd = y.mean(0), y.std(0)
    labels = torch.as_tensor((targets - mu) / sd, device=device, dtype=torch.float32)
    model = init_model(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.0003, weight_decay=0.01, fused=True
    )
    generator = torch.Generator(device=device).manual_seed(SEED + 1081)
    augment = np.random.default_rng(SEED + 1819)
    best_error, best_epoch = np.inf, 0
    for epoch in range(epochs):
        cosine = 0.05 + 0.95 * (1 + np.cos(np.pi * epoch / EPOCHS)) / 2
        optimizer.param_groups[0]["lr"] = 0.0003 * min(1, (epoch + 1) / 4) * cosine
        model.train()
        torch.manual_seed(SEED + epoch * 7651)
        draws = len(ids) if examples_per_epoch is None else examples_per_epoch
        batches = [
            torch.randperm(len(ids), device=device, generator=generator)
            for _ in range((draws + len(ids) - 1) // len(ids))
        ]
        for take in torch.cat(batches)[:draws].split(128):
            ix = ids[take]
            pred = model(reflect(images[ix], int(augment.integers(4))))[1]
            loss = torch.nn.functional.mse_loss(pred, labels[ix])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
        if len(held):
            model.eval()
            with torch.inference_mode():
                pred = torch.cat([model(images[ix])[1] for ix in held.split(256)])
                rmse = (pred - labels[held]).square().mean(0).sqrt()
                error = rmse.square().mean().sqrt().item()
            if error < best_error:
                best_error, best_epoch = error, epoch + 1
        if (epoch + 1) % 20 == 0 or epoch + 1 == epochs:
            print(f"Epoch {epoch + 1}/{epochs}", flush=True)
    return model, best_epoch, mu, sd


@torch.inference_mode()
def embeddings(model, images):
    model.eval()
    return np.concatenate(
        [
            model(x, return_features=True)[2]["shared_features"].cpu().numpy()
            for x in images.split(256)
        ]
    )


def fit_map(training, components=128):
    subset = training[
        np.random.default_rng(442).choice(len(training), 1800, replace=False)
    ]
    standard = StandardScaler().fit(subset)
    basis = standard.transform(subset)
    centers = basis[np.random.default_rng(155).choice(len(basis), 384, replace=False)]
    gamma = 0.8 / np.median(pdist(centers, "sqeuclidean"))

    def radial(x):
        return np.exp(-gamma * cdist(x, centers, "sqeuclidean")).astype(np.float32)

    kernel_scale = StandardScaler().fit(radial(basis))
    design = []
    for part in np.array_split(training, int(np.ceil(len(training) / 384))):
        x = standard.transform(part).clip(-9, 9)
        design.append(np.column_stack((x, kernel_scale.transform(radial(x)))))
    expanded = np.concatenate(design).astype(np.float64)
    center = expanded.mean(0)
    expanded -= center
    values, vectors = np.linalg.eigh(expanded.T @ expanded / len(expanded))
    ev = values[::-1]
    # Fix the original whitening floor so the two widths share their first 128 coordinates.
    floor = 0.02 * ev[:128].mean()
    projection = vectors[:, ::-1][:, :components] / np.sqrt(ev[:components] + floor)
    return {
        "center": center,
        "projection": projection,
        "kernel_centers": centers,
        "kernel_gamma": gamma,
        "h_mean": standard.mean_,
        "h_scale": standard.scale_,
        "kernel_mean": kernel_scale.mean_,
        "kernel_scale": kernel_scale.scale_,
    }


def fit(data, out, checkpoint, device, components=128):
    with np.load(data) as bank:
        if int(bank["source"]) != 1:
            raise ValueError("Expected cocktail-stained cells from the training preparation")
        images = normalize(bank["images"], device)
        targets, blocks = bank["targets"], bank["block"]
    eligible = blocks % 4 != 1
    training_y = targets[eligible].astype(np.float64)
    if len(training_y) != 20178 or not np.isfinite(training_y).all():
        raise ValueError(
            "Source cocktail training cells or fluorescence readings do not match"
        )
    out.mkdir(parents=True, exist_ok=True)
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        np.testing.assert_allclose(training_y.mean(0), state["mu"], rtol=0, atol=1e-8)
        np.testing.assert_allclose(training_y.std(0), state["sd"], rtol=0, atol=1e-8)
        model = init_model(device)
        model.load_state_dict(state["state"])
    else:
        if images.device.type != "cuda":
            raise ValueError("Source encoder training uses CUDA")
        held_blocks = np.random.default_rng(83026).permutation(
            np.unique(blocks[eligible])
        )[:8]
        held = eligible & np.isin(blocks, held_blocks)
        selected, epoch, _, _ = train_stage(
            images, targets, eligible & ~held, held, EPOCHS
        )
        del selected
        print(
            f"Epoch {epoch} selected; refitting on {eligible.sum()} training cells",
            flush=True,
        )
        model, _, mu, sd = train_stage(
            images, targets, eligible, np.zeros_like(held), epoch
        )
        torch.save(
            {
                "state": {k: v.cpu() for k, v in model.state_dict().items()},
                "seed": SEED,
                "epoch": epoch,
                "mu": mu.tolist(),
                "sd": sd.tolist(),
            },
            out / "encoder1.pt",
        )
    mapping = fit_map(embeddings(model, images)[eligible], components)
    projection = mapping["projection"]
    mapping["projection"] = projection[:, :128]
    np.savez_compressed(out / "encoder1.npz", **mapping)
    if components == 640:
        np.savez_compressed(out / "encoder1_extension.npz", projection=projection[:, 128:],
                            base_sha256=hashlib.sha256(mapping["projection"].tobytes()).hexdigest())
    print(
        f"Saved feature map from {eligible.sum()} cocktail-stained training cells",
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    prep = commands.add_parser(
        "prepare", help="Read the original 28 × 28 BSCCMNIST cocktail slides"
    )
    prep.add_argument("raw", type=Path)
    run = commands.add_parser(
        "fit", help="Train a source encoder and fit its feature map"
    )
    run.add_argument("data", type=Path, help="Cocktail-stained cells from the training preparation (batch1.npz)")
    run.add_argument(
        "--checkpoint", type=Path, help="Skip training and fit a map for these weights"
    )
    run.add_argument("--components", type=int, choices=(128, 640), default=128,
                     help="Number of principal components to save from the source cocktail fit")
    run.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    for command in (prep, run):
        command.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.command == "prepare":
        prepare(args.raw, args.out)
    else:
        torch.set_num_threads(3)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        fit(args.data, args.out, args.checkpoint, args.device, args.components)
