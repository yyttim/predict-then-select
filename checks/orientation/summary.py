"""Summarize matched orientation fits and resampled screening yields."""

import pandas as pd

from reproduce import family_bounds

ARMS = ("original", "test_average", "supervised_views")
TARGETS = ("raw", "Z20")


def summarize(panel, fields, out):
    rows = []
    contrasts = []
    for k, n in enumerate(fields):
        scores = panel[:, :, k]
        for source in (0, 1):
            for a, arm in enumerate(ARMS):
                for t, target in enumerate(TARGETS):
                    rows.append((source, n, arm, target, scores[0, source, a, t]))
        settings = [(a, t, 0, t) for a in (1, 2) for t in (0, 1)]
        settings.extend([(2, t, 1, t) for t in (0, 1)])
        settings.extend([(a, 1, a, 0) for a in (0, 1, 2)])
        for a, t, b, u in settings:
            diff = scores[:, :, a, t] - scores[:, :, b, u]
            lo, hi = family_bounds(diff)
            for s in (0, 1):
                contrasts.append(
                    (
                        s,
                        n,
                        ARMS[a],
                        TARGETS[t],
                        ARMS[b],
                        TARGETS[u],
                        diff[0, s],
                        lo[s],
                        hi[s],
                    )
                )
    pd.DataFrame(rows, columns=["source", "fields", "view", "target", "hits"]).to_csv(
        out / "yields.csv", index=False, float_format="%.8g"
    )
    pd.DataFrame(
        contrasts,
        columns=[
            "source",
            "fields",
            "view",
            "target",
            "ref_view",
            "ref_target",
            "gain",
            "lo",
            "hi",
        ],
    ).to_csv(out / "contrasts.csv", index=False, float_format="%.8g")
