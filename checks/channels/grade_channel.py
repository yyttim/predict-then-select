"""Check the finite-sample value of grade information in a two-stratum screen."""

import argparse
import io
import json
from functools import partial
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.fft import irfft, next_fast_len, rfft
from scipy.optimize import brentq
from scipy.special import expit, logit

FRACTIONS = (0.20, 0.01)
N_PER_TYPE = (16, 64, 256, 1024)
MIXING = (0.0, 0.25, 0.50, 0.75, 1.0)
MAX_GRADE = 64
P_TYPE_GIVEN_HIGH = 0.58
REPEATS = 5000
SEED = 521730
POOL_PER_TYPE = 1000
TRUE_HIGH = (150, 50)
K = 96


def distribution(y, q):
    """Joint distribution of binary status and quantized source log excess."""
    n = len(y)
    cutoff = np.sort(y)[-int(np.ceil(q * n))]
    binary = y >= cutoff
    positive = np.maximum(np.log(y) - np.log(cutoff), 0.0)
    grade = np.rint(MAX_GRADE * positive / positive.max()).astype(int)
    mass = np.bincount(grade[binary], minlength=MAX_GRADE + 1) / n
    prior = binary.mean()
    # Uniform prior on optical types; .58 of gated cells belong to the hit-prone type.
    below = (0.5 - prior * P_TYPE_GIVEN_HIGH) / (1 - prior)
    intercept = logit(below)

    def excess_prob(slope):
        return expit(intercept + slope * np.arange(MAX_GRADE + 1))

    strength = brentq(
        lambda b: mass @ excess_prob(b) / prior - P_TYPE_GIVEN_HIGH, 0, 20
    )
    return prior, mass, below, excess_prob(strength)


def targets(prior, mass, below, graded_p, rho):
    """Class-conditional positive grades, gate probabilities and full grade masses."""
    p = (1 - rho) * P_TYPE_GIVEN_HIGH + rho * graded_p
    full, within, gates = [], [], []
    for pos_prob, neg_prob in ((p, below), (1 - p, 1 - below)):
        high = 2 * mass * pos_prob
        gate = high.sum()
        probs = high.copy()
        probs[0] += 2 * (1 - prior) * neg_prob
        np.testing.assert_allclose(probs.sum(), 1, atol=5e-13)
        full.append(probs / probs.sum())
        within.append(high / gate)
        gates.append(gate)
    return np.array(full), np.array(within), np.array(gates)


def correct_probability(p, n):
    """Probability the larger sample mean belongs to type +, with fair ties."""
    width = n * (p.shape[1] - 1)
    size = next_fast_len(2 * width + 1, real=True)
    characteristic = rfft(p[0], size) * np.conj(rfft(p[1], size))
    difference = irfft(characteristic**n, size)
    assert difference.min() > -1e-11 and abs(difference.sum() - 1) < 1e-10
    return float(np.clip(difference[1 : width + 1].sum() + 0.5 * difference[0], 0, 1))


def sum_grades(counts, p, rng):
    """Independent grade sums conditional on each matching gate count."""
    index = np.r_[0, counts.cumsum()]
    cdf = np.cumsum(p)
    cdf[-1] = 1
    codes = np.searchsorted(cdf, rng.random(index[-1]), side="right")
    sums = np.r_[0, codes.cumsum()]
    return np.diff(sums[index])


def orientation_gain(rho, params, gate_rates, n, binary_correct):
    grade_laws, _, current = targets(*params, rho)
    np.testing.assert_allclose(current, gate_rates, atol=1e-12)
    return correct_probability(grade_laws, n) - binary_correct


def exact_check():
    a = np.array([[0.36, 0.19, 0.20, 0.25], [0.47, 0.30, 0.15, 0.08]])
    combos = list(product(range(a.shape[1]), repeat=3))
    truth = 0.0
    for u in combos:
        for v in combos:
            uval, vval = sum(u), sum(v)
            truth += (
                np.prod(a[0, list(u)])
                * np.prod(a[1, list(v)])
                * ((uval > vval) + 0.5 * (uval == vval))
            )
    np.testing.assert_allclose(correct_probability(a, 3), truth, atol=1e-12)
    return truth


def experiment(archive, destination):
    destination.mkdir(parents=True, exist_ok=True)
    exact_check()
    design = {
        "upper_fractions": FRACTIONS,
        "n_per_type": N_PER_TYPE,
        "mixing": MIXING,
        "grade_levels": int(MAX_GRADE + 1),
        "p_type_given_high": P_TYPE_GIVEN_HIGH,
        "simulation_repetitions": REPEATS,
        "seed": SEED,
        "test_pool_per_type": POOL_PER_TYPE,
        "test_hits_per_type": TRUE_HIGH,
        "k": K,
        "source": "All fitting single-stain fluorescence readings, each marker in each isolation separately",
        "scope": "Real fluorescence marginals. Optical strata and test group compositions are controlled. No real held-out outcome used.",
    }
    (destination / "design.json").write_text(json.dumps(design, indent=2) + "\n")
    outputs, critical, cases = [], [], []
    with ZipFile(archive) as z:
        names = json.loads(z.read("manifest.json"))["markers"]
        for b in range(2):
            with np.load(io.BytesIO(z.read(f"batch{b}_rows.npz"))) as frame:
                fids, fluorescence, training = (
                    frame["marker"],
                    frame["fluorescence"],
                    frame["fit"],
                )
                for j, marker in enumerate(names):
                    source = fluorescence[training & (fids == j)]
                    assert (source > 0).all()
                    for q in FRACTIONS:
                        params = distribution(source, q)
                        _, _, g = targets(*params, 0)
                        binary = np.stack((1 - g, g), axis=1)
                        for n in N_PER_TYPE:
                            pb = correct_probability(binary, n)

                            gain = partial(
                                orientation_gain,
                                params=params,
                                gate_rates=g,
                                n=n,
                                binary_correct=pb,
                            )
                            seq = np.array([gain(r) for r in MIXING])
                            assert (
                                seq[0] < 1e-10
                                and seq[-1] > -1e-10
                                and np.diff(seq).min() > -1e-10
                            )
                            crossing = (
                                brentq(gain, 0, 1) if seq[0] < 0 < seq[-1] else np.nan
                            )
                            critical.append((b, marker, q, n, crossing))
                            cases.append((b, j, marker, q, n, params, g, pb, seq))
                            for r, d in zip(MIXING, seq):
                                outputs.append(
                                    (
                                        b,
                                        marker,
                                        q,
                                        n,
                                        r,
                                        pb,
                                        pb + d,
                                        d,
                                        K
                                        * (TRUE_HIGH[0] - TRUE_HIGH[1])
                                        / POOL_PER_TYPE
                                        * d,
                                    )
                                )
    columns = [
        "source",
        "marker",
        "upper_fraction",
        "n_per_type",
        "association",
        "binary_correct",
        "graded_correct",
        "delta_correct",
        "predicted_extra_hits",
    ]
    pred = pd.DataFrame(outputs, columns=columns)
    pred.to_csv(destination / "exact.csv", index=False)
    pd.DataFrame(
        critical,
        columns=[
            "source",
            "marker",
            "upper_fraction",
            "n_per_type",
            "crossover_association",
        ],
    ).to_csv(destination / "crossings.csv", index=False)
    simulation = []
    # Use independently sampled training pairs and test pools, never a draw from the FFT-predicted choice probabilities.
    for b, j, m, q, n, params, g, pb, seq in cases:
        rng = np.random.default_rng([SEED, b, j, int(100 * q), n])
        count = rng.binomial(n, g[:, None], size=(2, REPEATS))
        coins = rng.random(REPEATS) < 0.5
        choose_b = (count[0] > count[1]) | ((count[0] == count[1]) & coins)
        hit_pos, hit_neg = [
            rng.hypergeometric(h, POOL_PER_TYPE - h, K, REPEATS) for h in TRUE_HIGH
        ]
        for r, d in zip(MIXING, seq):
            _, within, _ = targets(*params, r)
            x = sum_grades(count[0], within[0], rng)
            y = sum_grades(count[1], within[1], rng)
            choose_q = (x > y) | ((x == y) & coins)
            diff = choose_q.astype(float) - choose_b
            found = diff * (hit_pos - hit_neg)
            simulation.append(
                (
                    b,
                    m,
                    q,
                    n,
                    r,
                    diff.mean(),
                    diff.var(ddof=1) / REPEATS,
                    found.mean(),
                    found.var(ddof=1) / REPEATS,
                )
            )
    sim = pd.DataFrame(
        simulation,
        columns=[
            "source",
            "marker",
            "upper_fraction",
            "n_per_type",
            "association",
            "simulated_delta_correct",
            "variance_delta_correct",
            "simulated_extra_hits",
            "variance_extra_hits",
        ],
    )
    sim.to_csv(destination / "simulation.csv", index=False)
    group = ["upper_fraction", "n_per_type", "association"]
    combined = pred.merge(
        sim, how="inner", validate="one_to_one", on=["source", "marker", *group]
    )
    ag = combined.groupby(group, sort=True)
    out = ag[
        [
            "binary_correct",
            "graded_correct",
            "delta_correct",
            "simulated_delta_correct",
            "predicted_extra_hits",
            "simulated_extra_hits",
        ]
    ].mean()
    for key in ("delta_correct", "extra_hits"):
        out["mc_se_" + key] = np.sqrt(ag["variance_" + key].sum()) / ag.size()
    out.reset_index().to_csv(destination / "summary.csv", index=False)
    for predicted, observed, se in [
        ("delta_correct", "simulated_delta_correct", "mc_se_delta_correct"),
        ("predicted_extra_hits", "simulated_extra_hits", "mc_se_extra_hits"),
    ]:
        assert np.all(abs(out[observed] - out[predicted]) <= 5 * out[se] + 1e-8)
    print(
        out.reset_index()
        .query("n_per_type==64 and association in (0, .5, 1)")
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    experiment(args.archive, args.out)
