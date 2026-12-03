"""Rebuild the fixed optical features from the source encoder and its saved projection."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist

from vendor.reference_model import OptimizedHybridMultiTaskModel


def project(embeddings, mapping):
    x = embeddings.copy()
    x -= mapping["h_mean"].astype(x.dtype)
    x /= mapping["h_scale"].astype(x.dtype)
    np.clip(x, -9, 9, out=x)
    distance = cdist(x, mapping["kernel_centers"], metric="sqeuclidean")
    radial = np.exp(-mapping["kernel_gamma"] * distance).astype(np.float32)
    radial -= mapping["kernel_mean"].astype(radial.dtype)
    radial /= mapping["kernel_scale"].astype(radial.dtype)
    expanded = np.column_stack((x, radial))
    return ((expanded - mapping["center"]) @ mapping["projection"]).astype(np.float32)


def load_map(directory, components=128):
    with np.load(directory / "encoder1.npz") as archive:
        mapping = dict(archive)
    if components == 128:
        return mapping
    if components != 640:
        raise ValueError("Choose 128 or 640 image components")
    base = mapping["projection"]
    with np.load(directory / "encoder1_extension.npz") as extra:
        if hashlib.sha256(base.tobytes()).hexdigest() != extra["base_sha256"].item():
            raise ValueError("The projection extension does not match the base map")
        mapping["projection"] = np.column_stack((base, extra["projection"]))
    if mapping["projection"].shape != (640, 640):
        raise ValueError("Expected a full 640-dimensional projection")
    return mapping


@torch.inference_mode()
def extract(inputs, out, encoders=None, maps=None, components=128):
    out.mkdir(parents=True, exist_ok=True)
    map_dir = maps or encoders or Path(__file__).parent / "data/feature_maps"
    encoder_dir = encoders or inputs
    source = json.loads((inputs / "manifest.json").read_text())
    shutil.copyfile(inputs / "MODEL_LICENSE.txt", out / "MODEL_LICENSE.txt")
    files = ["MODEL_LICENSE.txt"]
    net = OptimizedHybridMultiTaskModel(num_proteins=6).cuda().eval()
    state = torch.load(
        encoder_dir / "encoder1.pt", weights_only=True, map_location="cpu"
    )
    net.load_state_dict(state["state"])
    mapping = load_map(map_dir, components)
    for batch in (0, 1):
        row_file = f"batch{batch}_rows.npz"
        shutil.copyfile(inputs / row_file, out / row_file)
        files.append(row_file)
        images = np.load(inputs / f"batch{batch}_images.npy", mmap_mode="r")
        name = f"encoder1_batch{batch}.npy"
        result = np.lib.format.open_memmap(
            out / name, mode="w+", dtype=np.float32, shape=(len(images), components)
        )
        for i in range(0, len(images), 1024):
            embeddings = []
            for part in range(i, min(i + 1024, len(images)), 256):
                x = torch.tensor(
                    images[part : part + 256], dtype=torch.float32, device="cuda"
                )
                x.div_(255).sub_(0.5).div_(0.5)
                embeddings.append(
                    net(x, return_features=True)[2]["shared_features"].cpu().numpy()
                )
            block = project(np.concatenate(embeddings), mapping)
            result[i : i + len(block)] = block
        del result
        files.append(name)
        print(name, flush=True)
    hashes = {}
    for name in files:
        with (out / name).open("rb") as f:
            hashes[name] = hashlib.file_digest(f, "sha256").hexdigest()
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "format": 1,
                "markers": source["markers"],
                "sha256": hashes,
                "training_source_id": 1,
                "held_out_source_id": 0,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path, help="Extracted cell-screening-images bundle")
    cli.add_argument("--out", type=Path, default=Path("reproduced/features"))
    cli.add_argument(
        "--encoders",
        type=Path,
        help="Directory of optional source checkpoints and maps",
    )
    cli.add_argument(
        "--maps", type=Path, help="Override the directory of source projection maps"
    )
    cli.add_argument("--components", choices=(128, 640), type=int, default=128,
                     help="Number of saved principal components to extract")
    args = cli.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    extract(args.inputs, args.out, args.encoders, args.maps, args.components)
