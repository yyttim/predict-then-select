import json

import numpy as np
import pytest

from evaluate_refits import METHODS, build_shortlists
from reproduce import SEEDS


def test_mixed_starting_encoders_cannot_be_pooled(tmp_path):
    markers = ["CD3"]
    (tmp_path / "manifest.json").write_text(
        json.dumps({"markers": markers, "sha256": {"encoder0.pt": "original"}})
    )
    ids = np.arange(100)
    np.savez(
        tmp_path / "batch1_rows.npz",
        ids=ids,
        marker=np.zeros_like(ids),
        block=np.zeros_like(ids),
        fluorescence=ids,
    )
    scores = {"ids": ids, "seed": SEEDS[0], "scores": ids.astype(float)}
    # The earlier format used the checkpoint in the image bundle.
    np.savez(tmp_path / f"b0_d00_{METHODS[0]}.npz", **scores)
    np.savez(tmp_path / f"b0_d00_{METHODS[1]}.npz", **scores, encoder_sha256="refit")
    with pytest.raises(ValueError, match="different starting encoders"):
        build_shortlists(tmp_path, tmp_path, tmp_path / "ranks.npz")
