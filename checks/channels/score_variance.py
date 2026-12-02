"""Count high cells in a fixed-size shortlist."""

import numpy as np


def shortlist_hits(scores, ids, high):
    """Count hits with the released global-ID tie break at the selection boundary."""
    result = np.empty(scores.shape[1], dtype=int)
    for j, values in enumerate(scores.T):
        cutoff = np.partition(values, -96)[-96]
        greater = values > cutoff
        tied = np.flatnonzero(values == cutoff)
        slots = 96 - greater.sum()
        chosen = tied if len(tied) == slots else tied[np.argsort(ids[tied])[:slots]]
        result[j] = high[greater].sum() + high[chosen].sum()
    return result
