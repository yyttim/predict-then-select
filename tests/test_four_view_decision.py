from itertools import combinations

import numpy as np
import pytest
from scipy.optimize import minimize

pytest.importorskip("clarabel")
from checks.decision.four_view_loss import FourViewMajorant, ridge_start
from checks.decision.loss import fit_ramp, initializer, ramp_loss
from checks.decision.spo import fit as fit_spo
from checks.decision.spo import loss as spo_loss


def test_identical_orientations_reproduce_single_list_solutions():
    rng = np.random.default_rng(1421)
    x = rng.normal(size=(45, 7))
    labels = (x[:, 0] + rng.normal(size=len(x)) > 0.5).astype(float)
    k, penalty = 3, 0.1
    shared = FourViewMajorant([x] * 4, labels, k)
    initial = ridge_start([x] * 4, labels)
    np.testing.assert_allclose(initial, initializer(x, labels), atol=1e-10)
    w, _, gap = shared.solve(shared.spo_anchor(), penalty, np.zeros(x.shape[1]))
    other, _, _ = fit_spo(x, labels, k, penalty)
    assert gap < 8e-6

    def regularized(w, loss):
        return loss(x @ w, labels, k) + penalty * (w @ w) / 2

    np.testing.assert_allclose(
        regularized(w, spo_loss), regularized(other, spo_loss), atol=2e-5
    )
    w, gap, _ = shared.ramp(penalty, initial)
    other, _, _ = fit_ramp(x, labels, k, penalty, initial)
    assert gap < 8e-6
    np.testing.assert_allclose(
        regularized(w, ramp_loss), regularized(other, ramp_loss), atol=3e-5
    )


def test_spo_uses_one_list_per_view_and_a_joint_zero_certificate():
    rng = np.random.default_rng(4821)
    x = [rng.normal(size=(7, 3)) for _ in range(4)]
    labels = (np.arange(7) < 3).astype(float)
    k, penalty = 2, 0.2
    joint = FourViewMajorant(x, labels, k)
    # Enumerate every possible shortlist for each view in an independent convex solve.
    subsets = np.array(list(combinations(range(7), k)))
    rows, constants = [], []
    anchor = joint.spo_anchor()
    for view, features in enumerate(joint.x):
        matrix = np.zeros((len(subsets), 7))
        matrix[:, :3] = -features[subsets].mean(axis=1)
        matrix[:, 3 + view] = 1
        rows.append(matrix)
        constants.append((1 - labels[subsets]).mean(axis=1))
    a, b = np.vstack(rows), np.concatenate(constants)
    oracle = minimize(
        lambda u: penalty * (u[:3] @ u[:3]) / 2 - anchor @ u[:3] + u[3:].mean(),
        np.r_[np.zeros(3), np.ones(4)],
        jac=lambda u: np.r_[penalty * u[:3] - anchor, np.full(4, 0.25)],
        constraints=[{"type": "ineq", "fun": lambda u: a @ u - b, "jac": lambda u: a}],
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    _, value, gap = joint.solve(anchor, penalty, np.zeros(3))
    assert oracle.success and gap < 8e-6
    np.testing.assert_allclose(value, oracle.fun, atol=8e-6)

    # The two negatives exchange places between views. Averaging their features
    # first would erase the active alternatives and produce a different objective.
    v = np.array([[-1.0], [1.0], [0.75], [0.75]])
    mirrored = v.copy()
    mirrored[:2] = -v[:2]
    labels = np.array([0, 0, 1, 1], float)
    shared = FourViewMajorant([v, mirrored, v, mirrored], labels, 1)
    collapsed = FourViewMajorant([(v + mirrored) / 2], labels, 1)
    assert shared.can_certify_zero(shared.spo_anchor())
    assert not collapsed.can_certify_zero(collapsed.spo_anchor())


def test_shortlist_losses_share_hit_label_reference_and_interval_family(tmp_path):
    import pandas as pd

    from checks.orientation.benchmark import METHODS, write_results

    rng = np.random.default_rng(845)
    hits = rng.uniform(18, 60, (101, len(METHODS)))
    write_results(tmp_path, hits, np.linspace(0, 3, 100))
    results = pd.read_csv(tmp_path / "decision_contrasts.csv")
    assert results["method"].tolist() == ["ramp_topk", "spo_uniform"]
    assert (results["reference"] == "binary_10").all()
    scores = {m: hits[:, METHODS.index(m)] for m in METHODS}
    differences = np.column_stack(
        [(scores[m] - scores["binary_10"]) / 0.96 for m in results["method"]]
    )
    se = differences[1:].std(axis=0, ddof=1)
    critical = np.quantile(
        np.max(np.abs(differences[1:] - differences[0]) / se, axis=1), 0.95
    )
    expected = np.column_stack(
        (differences[0], differences[0] - critical * se, differences[0] + critical * se)
    )
    np.testing.assert_allclose(
        results[["gain_pp", "lo_pp", "hi_pp"]], expected, rtol=1e-7
    )
