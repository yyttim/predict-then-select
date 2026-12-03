"""Image normalization, training draws and initialization for CNN-ViT fine-tuning."""

import numpy as np
import torch

from vendor.reference_model import OptimizedHybridMultiTaskModel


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
