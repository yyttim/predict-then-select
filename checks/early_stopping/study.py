"""Validate the downstream training duration on acquired source spatial blocks."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from finetune import METHODS, SEEDS, initialize, normalized_images, training_sample

EPOCHS = (5, 10, 20, 30)
DESIGN = {
    "epochs": EPOCHS,
    "selection": "Earliest minimum of unweighted marker-mean standardized target MSE on one source-only holdout",
    "holdout": "Sample one fourth of pooled distinct acquired spatial blocks without replacement, shared across markers and objectives; require every marker on each side",
    "seed": "Draw seed + 331410 for the source spatial split",
    "fold_targets": "Marker cutoffs, means and standard deviations from the inner training cells only, applied unchanged to validation",
    "refit": "Refit each selected duration on all originally acquired fields using original initialization, optimizer and weighting",
    "comparison": "Four targets, 40 paired draws of training fields, eight held-out marker slides",
    "reuse": "When 20 is selected, reuse the released epoch-20 rankings for the identical draw and target",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, **fields):
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.npz")
    np.savez_compressed(tmp, **fields)
    tmp.replace(path)


def validation_mask(blocks, tags, seed):
    choices = np.unique(blocks)
    count = max(1, (len(choices) + 2) // 4)
    generator = np.random.default_rng(seed)
    for _ in range(1000):
        valid = np.isin(blocks, generator.choice(choices, count, replace=False))
        if np.unique(tags[valid]).size == np.unique(tags[~valid]).size == 8:
            return valid
    raise ValueError("Could not put all markers on both sides of the spatial split")


def fold_targets(values, tags, train):
    target = np.empty((len(tags), len(METHODS)))
    cuts = np.empty((8, 2))
    for j in range(8):
        select = tags == j
        fit = train[select]
        y = values[select]
        ref = np.sort(y[fit])
        logy = np.log(np.maximum(y, 1e-3))
        bands = []
        for col, percent in enumerate((20, 1)):
            cut = ref[-max(2, (len(ref) * percent + 99) // 100)]
            cuts[j, col] = cut
            bands.extend((y >= cut, np.maximum(logy - np.log(max(cut, 1e-3)), 0)))
        raw = np.column_stack(bands)
        scale = raw[fit].std(axis=0)
        target[select] = (raw - raw[fit].mean(axis=0)) / np.where(scale > 0, scale, 1)
    return target, cuts


@torch.inference_mode()
def predict(model, images, tags):
    """Match released full-precision inference and batch size on ordered input cells."""
    model.eval()
    scores = []
    for start in range(0, len(tags), 384):
        span = slice(start, start + 384)
        prediction = model(normalized_images(images[span]))[1]
        scores.append(prediction.gather(1, tags[span, None]).ravel().cpu().numpy())
    result = np.concatenate(scores)
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite optical prediction")
    return result


def train(checkpoint, seed, images, tags, values, epochs, validate=None):
    """Original per-marker weighted training loop; optional source validation at endpoints."""
    model = initialize(checkpoint)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-4, weight_decay=0.01, fused=True
    )
    weights = torch.tensor(
        len(tags) / (8 * np.bincount(tags, minlength=8)),
        dtype=torch.float32,
        device="cuda",
    )
    tags = torch.as_tensor(tags, dtype=torch.long, device="cuda")
    target = torch.as_tensor(values.copy(), dtype=torch.float32, device="cuda")
    losses = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(target))
        for part in np.array_split(order, (len(order) + 255) // 256):
            flip = int(rng.integers(4))
            ix = torch.as_tensor(part, device="cuda")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = model(normalized_images(images[ix], flip))[1]
            score = prediction.float().gather(1, tags[ix, None]).reshape(-1)
            (weights[tags[ix]] * (target[ix] - score).square()).mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if validate is not None and epoch in EPOCHS:
            valid_images, valid_tags, valid_target, marker = validate
            residual = predict(model, valid_images, valid_tags) - valid_target
            losses.append(
                np.bincount(marker, weights=residual**2) / np.bincount(marker)
            )
    return model, np.asarray(losses)


def configure(inputs, out):
    manifest = json.loads((inputs / "manifest.json").read_text())
    for name, expected in manifest["sha256"].items():
        with (inputs / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Input checksum failed for {name}")
    design = dict(
        DESIGN, inputs=manifest["sha256"], code=digest(Path(__file__).read_bytes())
    )
    description = json.dumps(design, indent=2) + "\n"
    path = out / "design.json"
    out.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() != description:
        raise ValueError("Existing results use a different design or implementation")
    if not path.exists():
        path.write_text(description)


def run(inputs, out, stage, draws):
    configure(inputs, out)
    destination = out / stage
    destination.mkdir(exist_ok=True)
    rows, banks = {}, {}
    for b in (0, 1):
        with np.load(inputs / f"batch{b}_rows.npz") as packed:
            rows[b] = dict(packed)
        images = np.load(inputs / f"batch{b}_images.npy", mmap_mode="r")
        banks[b] = torch.from_numpy(np.array(images)).to("cuda")
    for draw in draws:
        seed = int(SEEDS[draw])
        source = rows[1]
        ix, full_targets, _ = training_sample(source, seed)
        ids, tags, y, blocks = [
            source[key][ix] for key in ("ids", "marker", "fluorescence", "block")
        ]
        valid = validation_mask(blocks, tags, seed + 331410)
        if np.intersect1d(blocks[valid], blocks[~valid]).size:
            raise AssertionError("A held block overlaps the fitting blocks")
        full, _ = fold_targets(y, tags, np.ones(len(tags), bool))
        np.testing.assert_allclose(full_targets, full, rtol=1e-13, atol=1e-13)
        values, cuts = fold_targets(y, tags, ~valid)
        split_id = digest(ids[valid].astype("<i8").tobytes())
        input_images = banks[1][torch.as_tensor(ix, device="cuda")]
        fit_images = input_images[torch.as_tensor(~valid, device="cuda")]
        val_images = input_images[torch.as_tensor(valid, device="cuda")]
        val_tags = torch.as_tensor(tags[valid], dtype=torch.long, device="cuda")
        for h, method in enumerate(METHODS):
            name = f"b1_d{draw:02}_{method}.npz"
            path = destination / name
            if path.exists():
                with np.load(path) as done:
                    assert str(done["split"]) == split_id and int(done["seed"]) == seed
                continue
            started = time.perf_counter()
            settings = (inputs / "encoder1.pt", 47754 + seed)
            if stage == "selection":
                holdout = (val_images, val_tags, values[valid, h], tags[valid])
                _, losses = train(
                    *settings,
                    fit_images,
                    tags[~valid],
                    values[~valid, h],
                    max(EPOCHS),
                    holdout,
                )
                if losses.shape != (len(EPOCHS), 8) or not np.isfinite(losses).all():
                    raise ValueError("Invalid source validation losses")
                chosen = EPOCHS[int(losses.mean(axis=1).argmin())]
                save(
                    path,
                    seed=seed,
                    split=split_id,
                    epochs=EPOCHS,
                    selected=chosen,
                    marker_losses=losses,
                    validation_blocks=np.unique(blocks[valid]),
                    train_counts=np.bincount(tags[~valid]),
                    valid_counts=np.bincount(tags[valid]),
                    training_cutoffs=cuts,
                )
            else:
                with np.load(out / "selection" / name) as choice:
                    assert (
                        int(choice["seed"]) == seed and str(choice["split"]) == split_id
                    )
                    chosen = int(choice["selected"])
                if chosen == 20:
                    save(
                        path,
                        seed=seed,
                        split=split_id,
                        selected=chosen,
                        reuse_original=True,
                    )
                else:
                    model, _ = train(
                        *settings, input_images, tags, full_targets[:, h], chosen
                    )
                    candidate = rows[0]
                    candidate_tags = torch.as_tensor(
                        candidate["marker"], dtype=torch.long, device="cuda"
                    )
                    score = predict(model, banks[0], candidate_tags)
                    save(
                        path,
                        seed=seed,
                        split=split_id,
                        selected=chosen,
                        reuse_original=False,
                        ids=candidate["ids"],
                        scores=score,
                    )
            print(
                f"{stage} draw {draw:02} {method} epoch {chosen} "
                f"({time.perf_counter() - started:.1f}s)",
                flush=True,
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--stage", choices=("selection", "refit", "both"), default="both")
    cli.add_argument(
        "--draws", type=int, choices=range(40), nargs="+", default=range(40)
    )
    args = cli.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for stage in ("selection", "refit") if args.stage == "both" else (args.stage,):
        run(args.inputs, args.out, stage, args.draws)
