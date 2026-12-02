"""Encode three reflected versions of each cell using the original network and optical map."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from extract_features import project
from pretrain_encoder import normalize, reflect
from vendor.reference_model import OptimizedHybridMultiTaskModel


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def project_on_device(h, m):
    """Match project(): double-precision distances and final matrix product."""
    x = ((h - m["h_mean"].float()) / m["h_scale"].float()).clamp(-9, 9)
    distances = torch.cdist(x.double(), m["kernel_centers"].double()).square()
    radial = torch.exp(-m["kernel_gamma"] * distances).float()
    radial = (radial - m["kernel_mean"].float()) / m["kernel_scale"].float()
    design = torch.cat((x, radial), dim=1).double() - m["center"].double()
    return (design @ m["projection"].double()).float()


@torch.inference_mode()
def encode(images, out, maps):
    expected = json.loads((images / "manifest.json").read_text())["sha256"]
    for name in expected:
        if checksum(images / name) != expected[name]:
            raise ValueError(f"Input checksum failed for {name}")
    out.mkdir(parents=True, exist_ok=True)
    metadata = {"rows": {}, "encoders": {}, "maps": {}, "sha256": {}}
    for b in (0, 1):
        name = f"batch{b}_rows.npz"
        metadata["rows"][name] = expected[name]
    manifest = out / "manifest.json"
    if manifest.exists():
        manifest.unlink()
    identity_samples = {}
    for source in (0, 1):
        model = OptimizedHybridMultiTaskModel(num_proteins=6).cuda().eval()
        weight_file = f"encoder{source}.pt"
        model.load_state_dict(
            torch.load(images / weight_file, map_location="cpu", weights_only=True)[
                "state"
            ]
        )
        map_file = maps / f"encoder{source}.npz"
        metadata["encoders"][weight_file] = expected[weight_file]
        metadata["maps"][map_file.name] = checksum(map_file)
        with np.load(map_file) as f:
            cpu_map = dict(f)
        mapping = {k: torch.as_tensor(v, device="cuda") for k, v in cpu_map.items()}
        for target in (0, 1):
            raw = np.load(images / f"batch{target}_images.npy", mmap_mode="r")
            rows = np.linspace(0, len(raw) - 1, 32, dtype=int)
            original = normalize(raw[rows].copy(), "cuda")
            original = model(original, return_features=True)[2]["shared_features"]
            identity_samples[f"encoder{source}_batch{target}"] = project(
                original.cpu().numpy(), cpu_map
            )
            paths = [
                out / f"encoder{source}_batch{target}_flip{g}.npy" for g in (1, 2, 3)
            ]
            temps = [path.with_suffix(".partial.npy") for path in paths]
            arrays = [
                np.lib.format.open_memmap(
                    path, mode="w+", dtype="float32", shape=(len(raw), 128)
                )
                for path in temps
            ]
            for i in range(0, len(raw), 256):
                x = normalize(raw[i : i + 256].copy(), "cuda")
                for g, arr in enumerate(arrays, 1):
                    features = model(reflect(x, g), return_features=True)[2][
                        "shared_features"
                    ]
                    encoded = project_on_device(features, mapping).cpu().numpy()
                    if i == 0:
                        np.testing.assert_allclose(
                            encoded,
                            project(features.cpu().numpy(), cpu_map),
                            atol=2e-5,
                            rtol=2e-5,
                        )
                    if not np.isfinite(encoded).all():
                        raise ValueError("Nonfinite image features")
                    arr[i : i + len(x)] = encoded
            for arr in arrays:
                arr.flush()
            del arr, arrays
            for path, tmp in zip(paths, temps, strict=True):
                tmp.replace(path)
                metadata["sha256"][path.name] = checksum(path)
            print(f"Encoder {source}, preparation {target}", flush=True)
    np.savez_compressed(out / "identity_samples.npz", **identity_samples)
    metadata["sha256"]["identity_samples.npz"] = checksum(out / "identity_samples.npz")
    staged = manifest.with_suffix(".tmp")
    staged.write_text(json.dumps(metadata, indent=2))
    staged.replace(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--maps",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data/feature_maps",
    )
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    encode(args.images, args.out, args.maps)
