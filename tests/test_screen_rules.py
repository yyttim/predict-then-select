import numpy as np

from checks.reference_gate import fixed_gate_hits
from checks.screen_rules import count_hits, rank_exchanges


def test_resampled_hits_match_explicit_cell_copies():
    rng = np.random.default_rng(195)
    group = (np.arange(180) % 9).astype(np.int32)
    gold = rng.permutation(len(group)).astype(np.int32)
    order = np.stack([gold[::-1], rng.permutation(len(group)), gold]).astype(np.int32)
    draws = np.array([[1] * 9, [0, 2, 0, 0, 3, 1, 2, 0, 1]], dtype=np.int32)
    levels = np.array([2, 5, 10, 20])
    found = count_hits(order, gold, group, draws, levels)
    # A reference cutoff fixes each cell's hit status before resampling the pool.
    fixed_high = np.isin(np.arange(len(group)), gold[:47])
    reference = fixed_gate_hits(order, fixed_high, group, draws)
    for i, w in enumerate(draws):
        for j, ranks in enumerate(order):
            entrants = np.repeat(ranks, w[group[ranks]])[:96]
            assert reference[i, j] == fixed_high[entrants].sum()
        true_order = np.repeat(gold, w[group[gold]])
        for q, level in enumerate(levels):
            k_high = (level * len(true_order) + 99) // 100
            relevant = np.bincount(true_order[:k_high], minlength=len(group))
            for j, ranks in enumerate(order):
                picks = np.repeat(ranks, w[group[ranks]])[:96]
                selected = np.bincount(picks, minlength=len(group))
                assert found[i, j, q] == np.minimum(relevant, selected).sum()


def test_rank_exchange_counts_use_the_other_models_order():
    control = np.arange(10)
    graded = np.array([2, 3, 6, 1, 8, 4, 7, 0, 5, 9])
    high = np.isin(control, [0, 3, 6])
    # At k=3, cells 3 and 6 enter from ranks 4 and 7; 1 and 0 fall to ranks 4 and 8.
    assert rank_exchanges(graded, control, high, slots=3) == [
        (1, 1, 1, 0),
        (1, 1, 1, 1),
    ]
    assert rank_exchanges(control, graded, high, slots=3) == [
        (1, 1, 0, 1),
        (1, 1, 1, 1),
    ]
    assert rank_exchanges(graded, graded, high, slots=3) == [(0, 0, 0, 0)] * 2
