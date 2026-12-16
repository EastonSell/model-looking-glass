"""Independent dense NumPy and analytic oracles for supplied-factor rotation."""
import copy
import json
import math

import numpy as np
import pytest
import torch

from looking_glass import readout_rotation as rotation


def provenance(width=4, *, prompts=1, outputs=None, scope="full_output"):
    outputs = list(range(width)) if outputs is None else outputs
    base = dict(model_fingerprint="tiny-base-weights", prompt_set_hash="ordered-token-sequences-hash",
                prompt_ids=[f"p{i}" for i in range(prompts)], prompt_weights=[1.] * prompts,
                output_basis="final-block residual before final norm", output_indices=outputs,
                output_weights=[1.] * len(outputs), output_scope=scope,
                source_site="post_block_residual", position_reduction="target sum/source mean; skip_first=0, skip_last=1",
                estimator="prompt_second_moment", condition={"kind": "base"})
    adapted = copy.deepcopy(base)
    adapted["condition"] = dict(kind="adapter", adapter_fingerprint="tiny-adapter-weights",
                                scale=.7, rank_slice=None)
    return base, adapted


def compare(a, b, *, metadata=None, **options):
    pa, pb = provenance(a.shape[1]) if metadata is None else metadata
    return rotation.compare_readout_sensitivity({0: a}, {0: b}, base_provenance=pa,
                                                adapted_provenance=pb, **options)


def dense_oracle(a, b, rank):
    """Form ambient G independently; eigh rather than factor-SVD/union-QR."""
    ga, gb = a.numpy().T @ a.numpy(), b.numpy().T @ b.numpy()
    ea, va = np.linalg.eigh(ga)
    eb, vb = np.linalg.eigh(gb)
    va, vb = va[:, ::-1][:, :rank], vb[:, ::-1][:, :rank]
    cosines = np.linalg.svd(va.T @ vb, compute_uv=False).clip(0., 1.)
    return dict(change=np.linalg.norm(gb - ga), relative=np.linalg.norm(gb - ga) / np.linalg.norm(ga),
                spectrum=np.linalg.norm(eb - ea) / np.linalg.norm(ga),
                overlap=np.mean(cosines ** 2), angles=np.arccos(cosines))


@pytest.mark.parametrize("scale", [1., 1e-9, 1e9])
def test_known_pure_basis_rotation_dense_oracle_and_rank_curves(scale):
    a = torch.diag(torch.tensor([3., 2., 1., 0.], dtype=torch.float64)) * scale
    theta = math.pi / 6
    q = torch.eye(4, dtype=torch.float64)
    q[0, 0] = q[3, 3] = math.cos(theta)
    q[0, 3], q[3, 0] = -math.sin(theta), math.sin(theta)
    b = a @ q.T
    report = compare(a, b, ranks=[1, 2, 3, 4], relative_cutoffs=[1e-8, .2])
    layer = report["layers"][0]
    expected = dense_oracle(a, b, 1)
    assert layer["operator_frobenius_change"] == pytest.approx(expected["change"], rel=1e-12)
    assert layer["relative_operator_frobenius_change"] == pytest.approx(expected["relative"], rel=1e-12)
    assert layer["relative_sorted_spectrum_change"] < 1e-14
    assert layer["trace_ratio"] == pytest.approx(1.)
    for point in layer["curves"]:
        k = point["requested_rank"]
        support = 3 if point["relative_eigenvalue_cutoff"] < .2 else 2
        assert point["base_supported_rank"] == point["adapted_supported_rank"] == support
        if k > support:
            assert point["grassmann_overlap"] is point["principal_angles_radians"] is None
            assert point["undefined_reason"] == "rank_exceeds_supported_subspace"
        else:
            assert point["undefined_reason"] is None
            assert point["grassmann_overlap"] == pytest.approx(1. - math.sin(theta) ** 2 / k)
            oracle = dense_oracle(a, b, k)
            np.testing.assert_allclose(point["principal_angles_radians"], oracle["angles"], atol=3e-8)
            assert point["projector_frobenius_distance"] == pytest.approx(math.sqrt(2.) * math.sin(theta))
    assert report["behavioral_verification"] == "not_evaluated"
    json.dumps(report, allow_nan=False)


def test_pure_spectrum_rescaling_has_no_rotation():
    a = torch.diag(torch.tensor([4., 2., .5, 0.], dtype=torch.float64))
    layer = compare(a, 3. * a, ranks=[1, 2, 3], relative_cutoffs=[1e-8])["layers"][0]
    assert layer["relative_operator_frobenius_change"] == pytest.approx(8.)
    assert layer["relative_sorted_spectrum_change"] == pytest.approx(8.)
    assert layer["trace_ratio"] == pytest.approx(9.)
    for point in layer["curves"]:
        assert point["grassmann_overlap"] == pytest.approx(1.)
        assert point["principal_angles_radians"] == pytest.approx([0.] * point["requested_rank"], abs=3e-8)
        assert point["sorted_singular_value_ratios"] == [3., 3., 3., None]


@pytest.mark.parametrize("output_gauge", [False, True])
def test_identical_operator_and_output_basis_gauge_control(output_gauge):
    rng = np.random.default_rng(20261215)
    a = torch.from_numpy(rng.normal(size=(4, 4)))
    orthogonal, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    b = torch.from_numpy(orthogonal) @ a if output_gauge else a.clone()
    layer = compare(a, b, ranks=[1, 2, 4], relative_cutoffs=[1e-10])["layers"][0]
    assert layer["relative_operator_frobenius_change"] == pytest.approx(0., abs=2e-15)
    if not output_gauge:
        assert layer["operator_frobenius_change"] == 0.
    for point in layer["curves"]:
        assert point["grassmann_overlap"] == pytest.approx(1., abs=1e-14)


def test_nearly_identical_operator_change_is_resolved_without_cancellation():
    a = torch.diag(torch.tensor([4., 2., 1., .5], dtype=torch.float64))
    b = a.clone()
    b[0, 1] += 1e-10
    layer = compare(a, b, ranks=[1], relative_cutoffs=[1e-8])["layers"][0]
    assert layer["operator_frobenius_change"] == pytest.approx(dense_oracle(a, b, 1)["change"], rel=1e-5)
    assert layer["operator_frobenius_change"] > 0.


@pytest.mark.parametrize("which", ["both", "base", "adapted"])
def test_zero_operator_nulls_and_absolute_change(which):
    active = torch.diag(torch.tensor([3., 2., 0., 0.], dtype=torch.float64))
    a = torch.zeros_like(active) if which in ("both", "base") else active
    b = torch.zeros_like(active) if which in ("both", "adapted") else active
    layer = compare(a, b, ranks=[1, 2], relative_cutoffs=[0., 1e-8])["layers"][0]
    if which in ("both", "base"):
        assert layer["relative_operator_frobenius_change"] is None
        assert layer["relative_sorted_spectrum_change"] is None
        assert layer["trace_ratio"] is None
    else:
        assert layer["relative_operator_frobenius_change"] == pytest.approx(1.)
        assert layer["trace_ratio"] == 0.
    assert layer["operator_frobenius_change"] == pytest.approx(0. if which == "both" else math.sqrt(97.))
    for point in layer["curves"]:
        assert point["grassmann_overlap"] is point["principal_angles_radians"] is None
        assert point["sorted_singular_value_ratios"] == [None] * 4


@pytest.mark.parametrize("separation", [0., 1e-12])
def test_degenerate_top_k_boundary_is_not_a_measured_rotation(separation):
    a = torch.diag(torch.tensor([3., 3. - separation, 1., 0.], dtype=torch.float64))
    points = compare(a, a, ranks=[1, 2, 3], relative_cutoffs=[1e-8])["layers"][0]["curves"]
    assert points[0]["undefined_reason"] == "ambiguous_top_k_boundary"
    assert points[0]["grassmann_overlap"] is None
    assert points[1]["grassmann_overlap"] == points[2]["grassmann_overlap"] == 1.


@pytest.mark.parametrize("noise,options", [(6e-8, {}), (4e-3, {"boundary_gap_rtol": 1e-2})])
def test_independent_rounding_noise_does_not_turn_a_tie_into_rotation(noise, options):
    rng = np.random.default_rng(122)
    tied = np.diag([3., 3., 1., .2])
    a, b = (torch.from_numpy(tied + noise * rng.normal(size=tied.shape)) for _ in range(2))
    report = compare(a, b, ranks=[1, 2], relative_cutoffs=[1e-8], **options)
    rank1, rank2 = report["layers"][0]["curves"]
    assert report["boundary_gap_rtol"] == options.get("boundary_gap_rtol", 1e-5)
    for name in ("base_boundary_relative_gap", "adapted_boundary_relative_gap"):
        assert 1e-10 < rank1[name] <= report["boundary_gap_rtol"]
    assert rank1["undefined_reason"] == "ambiguous_top_k_boundary"
    assert rank1["grassmann_overlap"] is rank1["principal_angles_radians"] is None
    assert rank2["undefined_reason"] is None
    assert rank2["grassmann_overlap"] == pytest.approx(1., abs=1e-4)


def test_per_prompt_weighted_second_moment_preserves_cancelling_rows_and_selected_scope():
    j = torch.tensor([[3., 0., 0., 0.], [0., 2., 0., 0.]], dtype=torch.float64)
    metadata = provenance(prompts=2, outputs=[0, 2], scope="selected_output_approximation")
    for p in metadata:
        p["prompt_weights"] = [3., 1.]
        p["output_weights"] = [.5, 2.]
    a = torch.cat([math.sqrt(w) * torch.tensor([.5, 2.]).double().sqrt()[:, None] * sign * j
                   for w, sign in ((.75, 1.), (.25, -1.))])
    b = a.clone()
    b[:, 2] = b[:, 0] * .1
    report = compare(a, b, metadata=metadata, ranks=[1, 2, 3], relative_cutoffs=[1e-8])
    layer = report["layers"][0]
    np.testing.assert_allclose(layer["base_eigenvalues"], [8., 4.5, 0., 0.], atol=1e-14)
    expected = dense_oracle(a, b, 2)
    assert layer["relative_operator_frobenius_change"] == pytest.approx(expected["relative"])
    assert report["base_provenance"]["prompt_weights"] == [.75, .25]
    assert report["base_provenance"]["output_scope"] == "selected_output_approximation"
    # Equal opposite prompts have a zero mean J, while G remains active.
    for p in metadata:
        p["prompt_weights"] = [1., 1.]
    equal = torch.cat([j, -j]) / math.sqrt(2.)
    layer = compare(equal, equal, metadata=metadata, ranks=[1], relative_cutoffs=[1e-8])["layers"][0]
    assert layer["curves"][0]["base_supported_rank"] == 2


def test_rectangular_factors_implicit_null_space_and_multiple_layers():
    a = torch.tensor([[3., 0., 0., 0.], [0., 2., 0., 0.]], dtype=torch.float64)
    pa, pb = provenance(outputs=[0, 1], scope="selected_output_approximation")
    report = rotation.compare_readout_sensitivity({2: a, 0: a}, {2: a, 0: a * 2.},
                base_provenance=pa, adapted_provenance=pb, ranks=[1, 2, 3], relative_cutoffs=[1e-8])
    assert [row["layer"] for row in report["layers"]] == [0, 2]
    assert [row["implicit_zero_eigenvalues"] for row in report["layers"]] == [2, 2]
    assert report["layers"][0]["relative_operator_frobenius_change"] == pytest.approx(3.)
    assert report["layers"][1]["relative_operator_frobenius_change"] == 0.


def test_inputs_grad_buffers_and_metadata_preserved_on_success_and_failure():
    a = torch.diag(torch.tensor([4., 3., 2., 1.], dtype=torch.float64)).requires_grad_()
    a.grad = torch.ones_like(a)
    grad = a.grad
    before, metadata = a.detach().clone(), provenance()
    snapshot = copy.deepcopy(metadata)
    compare(a, a * 2., metadata=metadata)
    assert a.grad is grad and bool((a.grad == 1.).all()) and a.requires_grad
    torch.testing.assert_close(a.detach(), before, rtol=0, atol=0)
    assert metadata == snapshot
    with pytest.raises(ValueError):
        compare(a, a, metadata=metadata, relative_cutoffs=[float("nan")])
    assert a.grad is grad and metadata == snapshot


def test_random_rectangular_weighted_factors_match_dense_operator():
    rng = np.random.default_rng(38)
    a, b = (torch.from_numpy(rng.normal(size=(9, 6))) for _ in range(2))
    metadata = provenance(width=6, prompts=3, outputs=[0, 2, 5], scope="selected_output_approximation")
    for p in metadata:
        p["prompt_weights"] = [2., 3., 5.]
        p["output_weights"] = [.1, 1., 4.]
    metric = torch.tensor([w * q for w in [.2, .3, .5] for q in [.1, 1., 4.]]).double().sqrt()
    a, b = a * metric[:, None], b * metric[:, None]
    layer = compare(a, b, metadata=metadata, ranks=[1, 2, 4, 6], relative_cutoffs=[1e-10])["layers"][0]
    for point in layer["curves"]:
        expected = dense_oracle(a, b, point["requested_rank"])
        assert layer["relative_operator_frobenius_change"] == pytest.approx(expected["relative"], rel=1e-12)
        assert layer["relative_sorted_spectrum_change"] == pytest.approx(expected["spectrum"], rel=1e-12)
        assert point["grassmann_overlap"] == pytest.approx(expected["overlap"], abs=1e-14)


def test_wide_selected_factors_do_not_materialize_ambient_operator():
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten

    class NoAmbientSquare(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            leaves, _ = tree_flatten(result)
            assert all(not torch.is_tensor(t) or tuple(t.shape) != (1024, 1024) for t in leaves)
            return result

    a = torch.zeros(4, 1024, dtype=torch.float64)
    a[:, :4] = torch.diag(torch.tensor([4., 3., 2., 1.]))
    b = a.clone()
    b[0, 10] = .5
    with NoAmbientSquare():
        layer = compare(a, b, metadata=provenance(width=1024, outputs=[0, 1, 2, 3],
                        scope="selected_output_approximation"), ranks=[1, 4],
                        relative_cutoffs=[1e-8])["layers"][0]
    assert layer["implicit_zero_eigenvalues"] == 1020
    assert layer["curves"][0]["grassmann_overlap"] == pytest.approx(16. / 16.25)


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_out_of_range_operator_scale_fails_explicitly(scale):
    a = torch.eye(4, dtype=torch.float64) * scale
    with pytest.raises(ValueError, match="float64 range"):
        compare(a, a)


def test_small_base_operator_norm_is_not_mistaken_for_zero():
    a, b = torch.eye(4, dtype=torch.float64) * 1e-100, torch.eye(4, dtype=torch.float64)
    layer = compare(a, b, ranks=[4], relative_cutoffs=[1e-8])["layers"][0]
    assert layer["base_operator_frobenius"] == pytest.approx(2e-200, rel=1e-12, abs=0.)
    assert layer["relative_operator_frobenius_change"] == pytest.approx(1e200)
    assert layer["trace_ratio"] == pytest.approx(1e200)


@pytest.mark.parametrize("equivalent", [[2., 6.], [.1, .3]])
def test_prompt_weight_mismatch_rejected_and_equivalent_normalization_accepted(equivalent):
    a = torch.eye(4)
    metadata = provenance(prompts=2, outputs=[0, 1], scope="selected_output_approximation")
    metadata[0]["prompt_weights"], metadata[1]["prompt_weights"] = [1., 3.], equivalent
    compare(a, a, metadata=metadata)
    metadata[1]["prompt_weights"] = [1., 1.]
    with pytest.raises(ValueError, match="provenance mismatch"):
        compare(a, a, metadata=metadata)


@pytest.mark.parametrize("field,value", [
    ("model_fingerprint", "different"), ("prompt_set_hash", "different"),
    ("prompt_ids", ["other"]), ("output_basis", "logits"),
    ("output_indices", [3, 2, 1, 0]), ("output_weights", [1., 2., 1., 1.]),
    ("output_weights", [1. + 1e-13, 1., 1., 1.]),
    ("output_scope", "selected_output_approximation"), ("position_reduction", "last position"),
])
def test_rejects_mismatched_measurements_before_decomposition(monkeypatch, field, value):
    pa, pb = provenance()
    pb[field] = value
    monkeypatch.setattr(torch.linalg, "svd", lambda *a, **k: pytest.fail("must preflight first"))
    with pytest.raises(ValueError, match="provenance mismatch"):
        compare(torch.eye(4), torch.eye(4), metadata=(pa, pb))


@pytest.mark.parametrize("case", ["missing_metadata", "wrong_estimator", "adapter_identity", "scale",
                                  "weights", "rank_slice", "zero_weight_rows", "rows", "width", "layers",
                                  "nan", "complex", "boolean", "rank", "cutoff", "element_budget", "full_scope"])
def test_invalid_inputs_fail_before_svd(monkeypatch, case):
    pa, pb = provenance()
    a, b = torch.eye(4), torch.eye(4)
    options = dict(ranks=[1], relative_cutoffs=[1e-8])
    if case == "missing_metadata":
        del pa["prompt_set_hash"]
    elif case == "wrong_estimator":
        pa["estimator"] = pb["estimator"] = "mean_jacobian"
    elif case == "adapter_identity":
        pb["condition"]["adapter_fingerprint"] = ""
    elif case == "scale":
        pb["condition"]["scale"] = float("nan")
    elif case == "weights":
        pa["output_weights"] = pb["output_weights"] = [-1.] * 4
    elif case == "rank_slice":
        pb["condition"]["rank_slice"] = [1, 1]
    elif case == "zero_weight_rows":
        pa["output_weights"] = pb["output_weights"] = [0., 1., 1., 1.]
    elif case == "rows":
        b = b[:2]
    elif case == "width":
        b = b[:, :3]
    elif case == "layers":
        monkeypatch.setattr(rotation, "MAX_LAYERS", 0)
    elif case == "nan":
        b[0, 0] = float("nan")
    elif case == "complex":
        b = b.to(torch.complex128)
    elif case == "boolean":
        b = b.bool()
    elif case == "rank":
        options["ranks"] = [0]
    elif case == "cutoff":
        options["relative_cutoffs"] = [1.]
    elif case == "element_budget":
        monkeypatch.setattr(rotation, "MAX_ELEMENTS", 1)
    elif case == "full_scope":
        pa["output_indices"] = pb["output_indices"] = [0, 1]
        pa["output_weights"] = pb["output_weights"] = [1., 1.]
        a, b = a[:2], b[:2]
    monkeypatch.setattr(torch.linalg, "svd", lambda *a, **k: pytest.fail("must preflight first"))
    with pytest.raises(ValueError):
        compare(a, b, metadata=(pa, pb), **options)
