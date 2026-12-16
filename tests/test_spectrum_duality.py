"""Independent NumPy and analytic CPU oracles for Task #39."""
import copy
import json
import math

import numpy as np
import pytest
import torch

from looking_glass.spectrum_duality import compare_dual_spectra, outlier_ablation_curve


def provenance():
    return dict(data_kind="synthetic", source_model_fingerprint="source-weights",
                target_model_fingerprint="target-weights", source_coordinates="post-block-0",
                target_coordinates="post-block-1", fit_group_ids=["fit"],
                measurement="column maps; uncentered paired activations and one declared cotangent per row")


def compare(h, j, q=None, **kwargs):
    if q is None:
        q = torch.eye(h.shape[1], dtype=h.dtype)
    return compare_dual_spectra(h, j, q, provenance=provenance(), **kwargs)


def orthogonal(rng, rows, cols):
    return np.linalg.qr(rng.normal(size=(rows, cols)))[0]


@pytest.mark.parametrize("target,source,rank", [(5, 5, 5), (7, 5, 3), (3, 6, 3)])
def test_known_inverse_spectra_match_directions_not_sorted_rank(target, source, rank):
    rng = np.random.default_rng(42)
    u, v = orthogonal(rng, target, rank), orthogonal(rng, source, rank)
    s = np.geomspace(9., .3, rank)
    h, j = (u * s) @ v.T, (u / s) @ v.T
    result = compare(torch.tensor(h), torch.tensor(j), torch.tensor(v))
    assert result["declared_support_rank"] == rank
    assert np.allclose(result["activation_singular_values"], s)
    assert np.allclose(result["covector_sorted_singular_values"], np.sort(1 / s)[::-1])
    for curve in result["curves"]:
        assert curve["supported_duality_frobenius"] < 1e-13
        assert curve["matched_count"] == rank
        assert curve["relative_product_dispersion"] < 1e-13
        assert curve["signed_product_error_from_one"] < 1e-13
        assert np.allclose([p["covector_singular_value"] for p in curve["pairs"]], 1 / s)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("condition", [200., 1e3, 1e5])
def test_ill_conditioned_exact_dual_retains_all_supported_matches(condition):
    rng = np.random.default_rng(147)
    u, v = orthogonal(rng, 8, 8), orthogonal(rng, 8, 8)
    s = np.geomspace(1., 1. / condition, 8)
    h, j = (u * s) @ v.T, (u / s) @ v.T
    report = compare(torch.tensor(h), torch.tensor(j))
    assert condition > 1 / report["curves"][-1]["relative_singular_cutoff"]
    for curve in report["curves"]:
        cutoff = curve["relative_singular_cutoff"]
        assert curve["activation_supported_rank"] == int((s > cutoff * s[0]).sum())
        assert curve["matched_count"] == curve["activation_supported_rank"]
        # The descriptive J rank still covers the entire declared Q support.
        assert curve["covector_supported_rank"] == int(((1 / s) > cutoff * max(1 / s)).sum())
        assert curve["supported_duality_frobenius"] < 1e-10
        assert curve["signed_product_error_from_one"] < 1e-10


def test_rectangular_rank_deficient_uses_retained_projector_not_full_identity():
    h = torch.tensor([[3., 0., 0., 0.], [0., 2., 0., 0.], [0., 0., 0., 0.]], dtype=torch.float64)
    j = torch.tensor([[1 / 3, 0., 0., 0.], [0., .5, 0., 0.], [0., 0., 0., 0.]], dtype=torch.float64)
    report = compare(h, j)
    assert report["implicit_activation_zero_modes"] == 1
    for c in report["curves"]:
        assert c["activation_supported_rank"] == 2
        assert c["supported_duality_frobenius"] == 0.
        assert c["pairs"][2]["singular_product"] is None
        assert c["pairs"][2]["undefined_reason"] == "activation_below_cutoff"


@pytest.mark.parametrize("seed", range(8))
def test_arbitrary_maps_duality_against_dense_numpy(seed):
    rng = np.random.default_rng(seed)
    h, j = rng.normal(size=(7, 5)), rng.normal(size=(7, 5))
    q = orthogonal(rng, 5, 4)
    _, s, vt = np.linalg.svd(h @ q, full_matrices=False)
    report = compare(torch.tensor(h), torch.tensor(j), torch.tensor(q), relative_cutoffs=(.01, .5, .9))
    for cutoff, c in zip((.01, .5, .9), report["curves"]):
        v = vt[s > cutoff * s[0]].T
        expected = np.linalg.norm((j @ q @ v).T @ (h @ q @ v) - np.eye(v.shape[1]))
        assert c["supported_duality_frobenius"] == pytest.approx(expected, abs=1e-12)
        assert c["matched_count"] == 0
        assert c["mean_singular_product"] is None
        assert all(p["singular_product"] is None for p in c["pairs"])


def test_equal_sorted_spectra_cannot_fake_direction_matching():
    h = torch.diag(torch.tensor([4., 2., 1.], dtype=torch.float64))
    # A cyclic left permutation preserves spectrum while breaking paired directions.
    j = torch.roll(torch.diag(1 / h.diag()), 1, dims=0)
    c = compare(h, j)["curves"][0]
    assert c["matched_count"] == 0
    assert c["supported_duality_frobenius"] > 1.
    assert {p["undefined_reason"] for p in c["pairs"]} == {"unmatched_singular_directions"}


def test_signed_products_detect_wrong_inverse_sign():
    h = torch.diag(torch.tensor([4., 2., 1.], dtype=torch.float64))
    c = compare(h, -torch.diag(1 / h.diag()))["curves"][0]
    assert c["mean_singular_product"] == 1.
    assert c["relative_product_dispersion"] == 0.
    assert c["signed_product_error_from_one"] == 2.
    assert c["supported_duality_frobenius"] == pytest.approx(2 * math.sqrt(3))


@pytest.mark.parametrize("noise,tolerance", [(0., 1e-5), (1e-7, 1e-5), (.002, .01)])
def test_tied_modes_are_null_even_when_duality_is_exact(noise, tolerance):
    h = torch.diag(torch.tensor([3., 1. + noise, 1.], dtype=torch.float64))
    c = compare(h, torch.diag(1 / h.diag()), degeneracy_rtol=tolerance)["curves"][0]
    assert c["matched_count"] == 1
    assert c["pairs"][0]["singular_product"] == 1.
    assert c["pairs"][1]["undefined_reason"] == "ambiguous_activation_singular_cluster"
    assert c["pairs"][2]["undefined_reason"] == "ambiguous_activation_singular_cluster"
    assert c["supported_duality_frobenius"] < 1e-14


def test_cutoffs_and_null_zero_maps():
    h = torch.diag(torch.tensor([10., .01, 0.], dtype=torch.float64))
    j = torch.diag(torch.tensor([.1, 100., 0.], dtype=torch.float64))
    report = compare(h, j, relative_cutoffs=(0., 1e-3, .1))
    assert [p["activation_supported_rank"] for p in report["curves"]] == [2, 1, 1]
    assert report["curves"][0]["activation_condition_number"] == 1000.
    c = compare(torch.zeros_like(h), j)["curves"][0]
    assert c["supported_duality_frobenius"] is None
    assert c["activation_condition_number"] is None
    assert c["matched_count"] == 0
    c = compare(h, torch.zeros_like(j))["curves"][0]
    assert c["mean_singular_product"] is None
    assert c["covector_supported_rank"] == 0
    assert c["supported_duality_relative_to_projector"] == 1.


@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-12), (torch.float32, 1e-6), (torch.bfloat16, .02)])
def test_precision_and_tiny_well_scaled_maps(dtype, tol):
    h = torch.diag(torch.tensor([4., 2., .5], dtype=dtype))
    j = torch.diag(torch.tensor([.25, .5, 2.], dtype=dtype))
    c = compare(h * 1e-5, j * 1e5, direction_rtol=max(tol, 1e-5))["curves"][0]
    assert c["matched_count"] == 3
    assert c["mean_singular_product"] == pytest.approx(1., rel=tol)


def metadata(prefix, n, positions=None):
    return dict(row_ids=[f"{prefix}-{i}" for i in range(n)], group_ids=[prefix] * n,
                position_ids=positions or [f"p{i}" for i in range(n)], weights=[1.] * n)


def data(a, b, ja=None, jb=None):
    return dict(activation_source=a, activation_target=b,
                covector_source=ja if ja is not None else a.clone(),
                covector_target=jb if jb is not None else b.clone())


def ablate(fit, heldout=None, **kwargs):
    heldout = heldout or {k: v.clone() for k, v in fit.items()}
    return outlier_ablation_curve(fit, heldout, fit_metadata=metadata("fit", len(fit["activation_source"])),
                                  heldout_metadata=metadata("test", len(heldout["activation_source"])),
                                  provenance=provenance(), **kwargs)


def test_high_norm_nuisance_dimension_and_position_control():
    eye = torch.eye(2, dtype=torch.float64)
    a = torch.diag(torch.tensor([100., 1.], dtype=torch.float64))
    b = torch.diag(torch.tensor([-100., 1.], dtype=torch.float64))
    report = ablate(data(a, b, eye, eye), data(eye, eye))
    assert report["source_dimension_order"] == [0, 1]
    assert report["target_dimension_order"] == [0, 1]
    assert report["position_order"][0] == "p0"
    baseline, dims, position = report["points"]
    assert baseline["polar_angle_radians"] == pytest.approx(math.pi / 2)
    assert baseline["heldout_activation_original"]["relative_squared_error"] == pytest.approx(2.)
    for p in (dims, position):
        assert p["activation_polar_rank"] == 1
        assert p["polar_angle_radians"] == pytest.approx(math.pi / 4)
        assert p["heldout_activation_original"]["relative_squared_error"] == pytest.approx(.5)
        assert p["heldout_covector_reference"]["relative_squared_error"] == 0.
    assert dims["heldout_activation_masked"]["relative_squared_error"] == 0.
    assert "not verified attention sinks" in report["scope"]


@pytest.mark.parametrize("seed", range(6))
def test_ablation_refits_and_heldout_errors_against_numpy(seed):
    rng = np.random.default_rng(seed)
    a, b, ja, jb = [rng.normal(size=(10, 4)) for _ in range(4)]
    ha, hb, hja, hjb = [rng.normal(size=(7, 4)) for _ in range(4)]
    fit, test = data(*map(torch.tensor, (a, b, ja, jb))), data(*map(torch.tensor, (ha, hb, hja, hjb)))
    plans = [(0, 0, 1.), (1, 0, .2), (2, 2, 0.), (0, 3, .5)]
    report = ablate(fit, test, ablations=plans)
    ua, _, va = np.linalg.svd(jb.T @ ja, full_matrices=False)
    rj = ua @ va
    order_a, order_b = np.argsort(-np.sum(a*a, axis=0)), np.argsort(-np.sum(b*b, axis=0))
    scores = (a*a).sum(axis=1) / (a*a).sum() + (b*b).sum(axis=1) / (b*b).sum()
    positions = np.argsort(-scores)
    for plan, p in zip(plans, report["points"]):
        dims, count, weight = plan
        ma, mb, weights = np.ones(4), np.ones(4), np.ones(10) / 10
        ma[order_a[:dims]], mb[order_b[:dims]] = weight, weight
        weights[positions[:count]] *= weight**2
        u, s, vt = np.linalg.svd(((b * mb) * weights[:, None]).T @ (a * ma), full_matrices=False)
        keep = s > s[0] * 1e-8
        rh = u[:, keep] @ vt[keep]
        cosine = np.sum(rh * rj) / (np.linalg.norm(rh) * np.linalg.norm(rj))
        error = np.sum((ha @ rh.T - hb)**2) / np.sum(hb*hb)
        assert p["polar_frobenius_cosine"] == pytest.approx(cosine, abs=1e-13)
        assert p["heldout_activation_original"]["relative_squared_error"] == pytest.approx(error, abs=1e-13)


def test_rank_deficient_procrustes_has_no_arbitrary_null_completion():
    a = torch.tensor([[1., 0., 0.], [2., 0., 0.]], dtype=torch.float64)
    report = ablate(data(a, a), ablations=[(3, 0, 0.), (0, 2, 0.)])
    assert report["points"][0]["activation_polar_rank"] == 1
    for p in report["points"][1:]:
        assert p["activation_polar_rank"] == 0
        assert p["polar_frobenius_cosine"] is None
        assert p["undefined_reason"] == "zero_polar_rank"
    zero = ablate(data(torch.zeros_like(a), torch.zeros_like(a)))
    assert zero["points"][0]["heldout_activation_original"]["relative_squared_error"] is None


def test_no_heldout_leakage_and_stable_tie_breaks():
    eye = torch.eye(3, dtype=torch.float64)
    fit = data(eye, eye)
    p = ablate(fit)
    shifted = data(eye * torch.tensor([1., 1e8, 1.]), -eye)
    q = ablate(fit, shifted)
    for key in ("source_dimension_order", "target_dimension_order", "position_order", "position_scores"):
        assert p[key] == q[key]
    assert p["source_dimension_order"] == [0, 1, 2]
    assert p["position_order"] == ["p0", "p1", "p2"]


def test_position_labels_aggregate_and_zero_weight_rows_do_not_rank():
    a = torch.diag(torch.tensor([1000., 5., 5.], dtype=torch.float64))
    fm = metadata("fit", 3, ["zero-weight", "repeated", "repeated"])
    fm["weights"] = [0., 2., 1.]
    r = outlier_ablation_curve(data(a, a), data(a, a), fit_metadata=fm,
                               heldout_metadata=metadata("test", 3), provenance=provenance())
    assert r["position_order"] == ["repeated", "zero-weight"]
    assert r["source_dimension_order"] == [1, 2, 0]


def test_map_and_observation_inputs_metadata_grads_preserved():
    a = torch.diag(torch.tensor([3., 2., 1.], dtype=torch.float64)).requires_grad_()
    a.grad = torch.full_like(a, 9.)
    before, grad = a.clone(), a.grad.clone()
    p = provenance()
    original = copy.deepcopy(p)
    report = compare_dual_spectra(a, a, torch.eye(3), provenance=p)
    report["provenance"]["fit_group_ids"].append("mutated")
    ablate(data(a, a))
    with pytest.raises(ValueError):
        compare_dual_spectra(a, a, torch.ones(3, 3), provenance=p)
    assert torch.equal(a, before) and torch.equal(a.grad, grad)
    assert p == original


@pytest.mark.parametrize("mutation", ["transpose", "nan", "int", "complex", "support", "width", "cutoff", "tolerance"])
def test_map_validation(mutation):
    h, j, q = torch.eye(3), torch.eye(3), torch.eye(3)
    opts = {}
    if mutation == "transpose":
        j = j[:2]
    elif mutation == "nan":
        h[0, 0] = float("nan")
    elif mutation == "int":
        h = h.long()
    elif mutation == "complex":
        h = h.cfloat()
    elif mutation == "support":
        q[0, 0] = 2.
    elif mutation == "width":
        h = j = torch.zeros(2, 513)
        q = torch.zeros(513, 1)
    elif mutation == "cutoff":
        opts["relative_cutoffs"] = [1.]
    else:
        opts["direction_rtol"] = 0.
    with pytest.raises(ValueError):
        compare(h, j, q, **opts)


@pytest.mark.parametrize("mutation", ["groups", "rows", "weights", "positions", "shape", "plan", "empty"])
def test_ablation_validation(mutation):
    a = torch.eye(3, dtype=torch.float64)
    fit, test = data(a, a), data(a, a)
    fm, hm = metadata("fit", 3), metadata("test", 3)
    plans = [(0, 0, 1.)]
    if mutation == "groups":
        hm["group_ids"][0] = "fit"
    elif mutation == "rows":
        hm["row_ids"][0] = fm["row_ids"][0]
    elif mutation == "weights":
        fm["weights"] = [0., 0., 0.]
    elif mutation == "positions":
        fm["position_ids"] = [""] * 3
    elif mutation == "shape":
        test["activation_target"] = a[:2]
    elif mutation == "plan":
        plans = [(4, 0, 1.)]
    else:
        plans = []
    with pytest.raises(ValueError):
        outlier_ablation_curve(fit, test, fit_metadata=fm, heldout_metadata=hm,
                               provenance=provenance(), ablations=plans)


def test_real_captures_require_disjoint_caller_behavior_report():
    p = provenance()
    p["data_kind"] = "captured"
    eye = torch.eye(3)
    with pytest.raises(ValueError, match="transfer/damage"):
        compare_dual_spectra(eye, eye, eye, provenance=p)
    behavior = dict(protocol="held-out causal protocol; paired controls", heldout_group_ids=["test"],
                    transfer={"gain": .2}, damage={"off_target_delta": -.1})
    report = compare_dual_spectra(eye, eye, eye, provenance=p, behavioral_report=behavior)
    assert report["behavioral_verification"] == "caller_supplied_unverified"
    assert report["behavioral_report"] == behavior
    behavior["heldout_group_ids"] = ["fit"]
    with pytest.raises(ValueError, match="overlap"):
        compare_dual_spectra(eye, eye, eye, provenance=p, behavioral_report=behavior)


def test_budget_rejected_before_decomposition(monkeypatch):
    import looking_glass.spectrum_duality as module
    monkeypatch.setattr(module, "MAX_ELEMENTS", 20)
    def forbidden(*args, **kwargs):
        raise AssertionError("decomposition must follow preflight")
    monkeypatch.setattr(torch.linalg, "svd", forbidden)
    with pytest.raises(ValueError, match="budget"):
        compare(torch.eye(3), torch.eye(3))


def test_unrepresentable_results_fail_cleanly():
    h = torch.diag(torch.tensor([1e200, 1e199], dtype=torch.float64))
    with pytest.raises(ValueError):
        compare(h, h)
    with pytest.raises(ValueError):
        ablate(data(h, h))


def test_large_unrelated_covector_mode_cannot_hide_weak_mismatch():
    h = torch.diag(torch.tensor([4., 2., 1.], dtype=torch.float64))
    j = torch.diag(torch.tensor([.25, .5, 1e10], dtype=torch.float64))
    j[1, 0] = .01
    c = compare(h, j, relative_cutoffs=(0.,))["curves"][0]
    assert c["pairs"][0]["undefined_reason"] == "unmatched_singular_directions"
    assert c["pairs"][0]["direction_relative_residual"] == pytest.approx(.04)
    assert c["pairs"][1]["undefined_reason"] == "unmatched_singular_directions"
    assert c["pairs"][2]["singular_product"] == pytest.approx(1e10)


def test_source_support_basis_gauge_invariance():
    rng = np.random.default_rng(123)
    u, v = orthogonal(rng, 7, 3), orthogonal(rng, 5, 3)
    h, j = (u * [5., 2., 1.]) @ v.T, (u / [5., 2., 1.]) @ v.T
    rotation = orthogonal(rng, 3, 3)
    a = compare(torch.tensor(h), torch.tensor(j), torch.tensor(v))
    b = compare(torch.tensor(h), torch.tensor(j), torch.tensor(v @ rotation))
    for x, y in zip(a["curves"], b["curves"]):
        assert x["mean_singular_product"] == pytest.approx(y["mean_singular_product"], abs=1e-14)
        assert x["matched_count"] == y["matched_count"] == 3
        assert y["supported_duality_frobenius"] < 1e-13


@pytest.mark.parametrize("scale", [1e-150, 1e150])
def test_ablation_polar_is_scale_invariant_with_representable_energy(scale):
    a = torch.diag(torch.tensor([3., 2., 1.], dtype=torch.float64))
    unscaled = ablate(data(a, a), ablations=[(1, 0, .25)])
    scaled = ablate(data(a * scale, a * scale), ablations=[(1, 0, .25)])
    assert unscaled["source_dimension_order"] == scaled["source_dimension_order"]
    for x, y in zip(unscaled["points"], scaled["points"]):
        assert x["activation_polar_rank"] == y["activation_polar_rank"]
        assert x["polar_angle_radians"] == pytest.approx(y["polar_angle_radians"], abs=1e-7)
        assert x["heldout_activation_original"]["relative_squared_error"] == pytest.approx(
            y["heldout_activation_original"]["relative_squared_error"], abs=1e-25)


def test_geometry_underflow_rejected_instead_of_false_zero():
    a = torch.eye(3, dtype=torch.float64) * 1e-200
    with pytest.raises(ValueError, match="energy exceeds"):
        ablate(data(a, a))


def test_curve_control_cap_precedes_decomposition(monkeypatch):
    import looking_glass.spectrum_duality as module
    monkeypatch.setattr(module, "MAX_POINTS", 2)
    def forbidden(*args, **kwargs):
        raise AssertionError("decomposition must follow curve preflight")
    monkeypatch.setattr(torch.linalg, "svd", forbidden)
    a = torch.eye(3)
    with pytest.raises(ValueError, match="control exceeds"):
        ablate(data(a, a), ablations=[(1, 0, .25), (2, 0, .25)])


def test_ablation_preserves_observations_metadata_grads_on_success_and_failure():
    a = torch.eye(3, dtype=torch.float64).requires_grad_()
    a.grad = torch.full_like(a, 17.)
    fm, hm, p = metadata("fit", 3), metadata("test", 3), provenance()
    saved = copy.deepcopy((fm, hm, p))
    before = a.detach().clone()
    r = outlier_ablation_curve(data(a, a), data(a, a), fit_metadata=fm, heldout_metadata=hm, provenance=p)
    r["fit_metadata"]["row_ids"].append("mutation")
    with pytest.raises(ValueError):
        outlier_ablation_curve(data(a, a), data(a, a), fit_metadata=fm, heldout_metadata=hm,
                               provenance=p, ablations=[(4, 0, 1.)])
    assert torch.equal(a, before) and torch.equal(a.grad, torch.full_like(a, 17.))
    assert (fm, hm, p) == saved


def test_compare_never_constructs_ambient_source_projector():
    from torch.utils._python_dispatch import TorchDispatchMode
    class NoProjector(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            values = result if isinstance(result, (tuple, list)) else [result]
            for v in values:
                if torch.is_tensor(v):
                    assert tuple(v.shape) != (257, 257), "ambient source projector allocated"
            return result
    gen = torch.Generator().manual_seed(77)
    q = torch.linalg.qr(torch.randn(257, 8, generator=gen, dtype=torch.float64), mode="reduced")[0]
    h = torch.randn(20, 257, generator=gen, dtype=torch.float64)
    with NoProjector():
        compare(h, h, q)
