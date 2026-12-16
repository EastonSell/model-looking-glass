"""Task #20: independent CPU counterexamples, separate from Phase 2 oracles."""
import json

import numpy as np
import pytest
import torch

from geometry_false_positive_oracles import anchor_support, counterexample_report, linear_cka, similarity_baselines
from looking_glass.bridge_analysis import BridgeCapture, CAPTURE_FORMAT, analyze_bridge
from test_bridge_artifact import artifact


def unbiased_hsic_scalar(x, y):
    """Independent off-diagonal scalar U-statistic, with no U-centering helper."""
    n = len(x)
    k, l = x @ x.T, y @ y.T
    pair, sum_k, sum_l, row_product = 0., 0., 0., 0.
    for i in range(n):
        row_k, row_l = 0., 0.
        for j in range(n):
            if i != j:
                pair += k[i, j] * l[i, j]
                row_k += k[i, j]
                row_l += l[i, j]
        sum_k += row_k
        sum_l += row_l
        row_product += row_k * row_l
    return (pair + sum_k * sum_l / ((n - 1) * (n - 2)) - 2 * row_product / (n - 2)) / (n * (n - 3))


@pytest.mark.parametrize("rows,width_x,width_y", [(4, 2, 3), (9, 3, 5), (12, 18, 21)])
def test_cka_matches_independent_feature_and_scalar_ustatistic_oracles(rows, width_x, width_y):
    rng = np.random.default_rng(412)
    x, y = rng.normal(size=(rows, width_x)), rng.normal(size=(rows, width_y))
    xc, yc = x - x.mean(0), y - y.mean(0)
    biased = np.linalg.norm(xc.T @ yc) ** 2 / (np.linalg.norm(xc.T @ xc) * np.linalg.norm(yc.T @ yc))
    debiased = unbiased_hsic_scalar(x, y) / np.sqrt(unbiased_hsic_scalar(x, x) * unbiased_hsic_scalar(y, y))
    assert linear_cka(x, y) == pytest.approx(biased, abs=2e-14)
    assert linear_cka(x, y, debiased=True) == pytest.approx(debiased, abs=2e-14)


@pytest.fixture(scope="module")
def report():
    return counterexample_report()


def test_identical_hidden_states_and_perfect_probe_do_not_fix_opposite_readout(report):
    result = report["opposite_readouts"]
    assert result["similarity"]["biased_cka"] == pytest.approx(1.)
    assert result["similarity"]["debiased_cka"] == pytest.approx(1.)
    assert result["mean_hidden_cosine"] == result["external_probe_accuracy"] == 1.
    assert result["receiver_prediction_agreement"] == result["receiver_accuracy"] == 0.
    assert result["similarity"]["shuffled_biased"]["mean"] < .2
    assert report["causal_transfer_status"] == "inconclusive"


def test_independent_wide_features_have_high_biased_cka_and_matching_shuffle_null(report):
    result = report["independent_wide_features"]["similarity"]
    assert result["biased_cka"] > .97
    assert result["shuffled_biased"]["minimum"] > .97
    assert abs(result["biased_cka"] - result["shuffled_biased"]["mean"]) < .003
    assert abs(result["debiased_cka"]) < .15
    assert abs(result["shuffled_debiased"]["mean"]) < .04
    assert result["shuffled_debiased"]["minimum"] < 0  # do not clip signed evidence


def test_anchor_agreement_leaves_opposite_unseen_complement(report):
    result = report["unsupported_complement"]
    assert result["fit_max_error"] == 0.
    assert result["unseen_mean_cosine"] == -1.
    for name, energy in [("anchors", 1.), ("unseen", 0.), ("mixed", .5)]:
        support = result[name]
        assert support["numerical_anchor_rank"] == 8
        assert support["participation_rank"] == pytest.approx(8.)
        assert support["supported_energy_fraction"] == pytest.approx(energy)
        assert "fit_does_not_identify_unseen_complement" in support["warnings"]
    assert "evaluation_contains_unsupported_directions" in result["unseen"]["warnings"]
    assert "evaluation_contains_unsupported_directions" in result["mixed"]["warnings"]


@pytest.mark.parametrize("seed", [0, 7, 20261215])
def test_consistent_rotations_preserve_support_cka_and_readout_behavior(seed):
    rng = np.random.default_rng(seed)
    x, y = rng.normal(size=(24, 7)), rng.normal(size=(24, 5))
    qx, _ = np.linalg.qr(rng.normal(size=(7, 7)))
    qy, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    for debiased in (False, True):
        assert linear_cka(x @ qx + 13., -3. * y @ qy - 7., debiased=debiased) == pytest.approx(
            linear_cka(x, y, debiased=debiased), abs=3e-14)
    anchors = np.eye(7)[:3]
    original, rotated = anchor_support(anchors, x), anchor_support(anchors @ qx, x @ qx)
    for key in ("numerical_anchor_rank", "participation_rank", "supported_energy_fraction"):
        assert rotated[key] == pytest.approx(original[key], abs=2e-14)
    assert rotated["warnings"] == original["warnings"]
    head = rng.normal(size=(7, 4))
    np.testing.assert_allclose((x @ qx) @ (qx.T @ head), x @ head, atol=2e-14)
    # Opposite complement maps remain indistinguishable on rotated anchors.
    m1, m2 = np.eye(7), np.diag([1.] * 3 + [-1.] * 4)
    r1, r2 = qx.T @ m1 @ qx, qx.T @ m2 @ qx
    np.testing.assert_allclose((anchors @ qx) @ r1.T, (anchors @ qx) @ r2.T, atol=2e-15)
    unseen = np.eye(7)[3:] @ qx
    np.testing.assert_allclose(unseen @ r1.T, -unseen @ r2.T, atol=2e-15)


@pytest.mark.parametrize("atol,rtol,rank", [(0., 1e-10, 3), (.02, 0., 2), (0., .2, 1), (11., 0., 0)])
def test_rank_cutoffs_and_supported_energy_have_known_diagonal_oracle(atol, rtol, rank):
    anchors = np.diag([10., 1., .01, 0.])
    result = anchor_support(anchors, np.eye(4), atol=atol, rtol=rtol)
    assert result["numerical_anchor_rank"] == rank
    assert result["applied_cutoff"] == max(atol, rtol * 10.)
    assert result["supported_energy_fraction"] == pytest.approx(rank / 4.)
    assert result["participation_rank"] == pytest.approx((100 + 1 + .0001) ** 2 / (10000 + 1 + 1e-8))


def test_zero_and_degenerate_denominators_are_explicitly_undefined():
    constant = np.tile([.1, .7, 1.3], (6, 1))
    for debiased in (False, True):
        assert linear_cka(constant, constant, debiased=debiased) is None
    # A regular simplex has only diagonal/constant similarity after centering.
    assert linear_cka(np.eye(6), np.eye(6), debiased=True) is None
    assert linear_cka(np.eye(6), np.eye(6)) == pytest.approx(1.)
    result = anchor_support(np.zeros((3, 4)), np.zeros((2, 4)))
    assert result["numerical_anchor_rank"] == 0
    assert result["participation_rank"] is result["supported_energy_fraction"] is None
    assert "zero_evaluation_energy_fraction_undefined" in result["warnings"]
    null = similarity_baselines(constant, constant, shuffles=4)
    assert null["shuffled_biased"]["mean"] is null["shuffled_debiased"]["mean"] is None
    json.dumps(null, allow_nan=False)


def test_shuffled_baselines_are_invariant_to_separate_feature_basis_rotations():
    rng = np.random.default_rng(112)
    x, y = rng.normal(size=(12, 4)), rng.normal(size=(12, 6))
    qx, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    qy, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    original = similarity_baselines(x, y, shuffles=8)
    rotated = similarity_baselines(x @ qx, y @ qy, shuffles=8)
    for key in ("biased_cka", "debiased_cka"):
        assert rotated[key] == pytest.approx(original[key], abs=2e-14)
    for key in ("shuffled_biased", "shuffled_debiased"):
        assert rotated[key] == pytest.approx(original[key], abs=2e-14)


def test_similarity_baselines_are_deterministic_and_leave_inputs_and_global_rng_unchanged():
    rng = np.random.default_rng(24)
    x, y = rng.normal(size=(10, 3)), rng.normal(size=(10, 6))
    before_x, before_y = x.copy(), y.copy()
    before_rng = np.random.get_state()
    a = similarity_baselines(x, y, shuffles=8)
    assert a == similarity_baselines(x, y, shuffles=8)
    assert a != similarity_baselines(x, y, seed=3, shuffles=8)
    np.testing.assert_array_equal(x, before_x)
    np.testing.assert_array_equal(y, before_y)
    after_rng = np.random.get_state()
    assert before_rng[0] == after_rng[0] and before_rng[2:] == after_rng[2:]
    np.testing.assert_array_equal(before_rng[1], after_rng[1])


@pytest.mark.parametrize("x,y,debiased", [([], [], False), ([[1., 2.]], [[1.]], False),
    (np.ones((3, 2)), np.ones((4, 2)), False), (np.ones((3, 2)), np.ones((3, 2)), True),
    ([[np.nan], [1.]], [[1.], [2.]], False), ([[1j], [2j]], [[1.], [2.]], False)])
def test_cka_rejects_malformed_or_unpaired_inputs(x, y, debiased):
    with pytest.raises(ValueError):
        linear_cka(x, y, debiased=debiased)


@pytest.mark.parametrize("atol,rtol", [(-1., 0.), (0., float("nan")), (True, 0.), (0., float("inf"))])
def test_support_rejects_invalid_cutoffs(atol, rtol):
    with pytest.raises(ValueError):
        anchor_support(np.eye(4), np.eye(4), atol=atol, rtol=rtol)


def test_perfect_saved_bridge_geometry_with_perfect_external_probe_cannot_manufacture_transfer():
    bridge = artifact(source=8, target=8, rank=8, numerical=8)
    # The artifact fixture is exactly -I at this setting; receiver behavior is
    # intentionally absent. Geometry and an external probe cannot fill that gap.
    rng = np.random.default_rng(42)
    rows = torch.from_numpy(rng.normal(size=(16, 8)))
    predicted = bridge.apply(rows)
    captures = []
    for endpoint, values in ((bridge.manifest["source"], rows), (bridge.manifest["target"], predicted)):
        captures.append(BridgeCapture(dict(format=CAPTURE_FORMAT, endpoint=endpoint,
            dataset_fingerprint="c" * 64, row_ids=[f"row-{i}" for i in range(16)],
            group_ids=[f"group-{i // 2}" for i in range(16)], weights=[1.] * 16), values))
    source, target = captures
    assert linear_cka(predicted.numpy(), target.rows.numpy()) == pytest.approx(1.)
    labels = (rows[:, 0] > 0).long()
    assert float(((-predicted[:, 0] > 0).long() == labels).double().mean()) == 1.
    report = analyze_bridge(bridge, source, target, expected_source=bridge.manifest["source"],
        expected_target=bridge.manifest["target"], source_capture_fingerprint=source.fingerprint,
        target_capture_fingerprint=target.fingerprint)
    assert report["geometry"]["weighted_squared_error"] == 0.
    assert report["geometry"]["source_supported_energy_fraction"] == pytest.approx(1.)
    assert report["behavior"]["status"] == "inconclusive"
    assert report["behavior"]["decision"] is None
    assert report["behavior"]["issues"] == ["missing_behavioral_evaluation"]


@pytest.mark.parametrize("rotation_seed", [None, 15])
def test_saved_bridge_support_matches_analytic_unseen_energy_and_stays_inconclusive(rotation_seed):
    from looking_glass.bridge_artifact import BridgeArtifact
    bridge = artifact(source=6, target=6, rank=3, numerical=3)
    rows = torch.eye(6, dtype=torch.float64)
    if rotation_seed is not None:
        rng = np.random.default_rng(rotation_seed)
        q = torch.from_numpy(np.linalg.qr(rng.normal(size=(6, 6)))[0])
        bridge = BridgeArtifact(bridge.manifest, {k: q.T @ v for k, v in bridge.tensors.items()})
        rows = rows @ q
    target_rows = bridge.apply(rows)
    captures = []
    for endpoint, values in ((bridge.manifest["source"], rows), (bridge.manifest["target"], target_rows)):
        captures.append(BridgeCapture(dict(format=CAPTURE_FORMAT, endpoint=endpoint,
            dataset_fingerprint="c" * 64, row_ids=[f"row-{i}" for i in range(6)],
            group_ids=[f"group-{i}" for i in range(6)], weights=[1.] * 6), values))
    source, target = captures
    result = analyze_bridge(bridge, source, target, expected_source=bridge.manifest["source"],
        expected_target=bridge.manifest["target"], source_capture_fingerprint=source.fingerprint,
        target_capture_fingerprint=target.fingerprint)
    assert result["geometry"]["weighted_squared_error"] == pytest.approx(0., abs=1e-28)
    assert result["geometry"]["source_supported_energy_fraction"] == pytest.approx(.5)
    assert result["geometry"]["target_supported_energy_fraction"] == pytest.approx(1.)
    assert result["behavior"]["status"] == "inconclusive"


def test_fixture_report_is_finite_json_and_reproducible(report):
    assert json.dumps(report, sort_keys=True, allow_nan=False) == json.dumps(
        counterexample_report(), sort_keys=True, allow_nan=False)
    assert report["behavioral_evidence"] == "not_supplied"
