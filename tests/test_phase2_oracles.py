"""Calibrate independent Phase 2 references and existing lens/edit boundaries.

These checks are groundwork, not acceptance tests for the pending Phase 2 HTTP
endpoints. Endpoint tests must bind these oracles when Tasks #6/#7 land.
"""
import numpy as np
import pytest
import torch

from conftest import FAMILIES, assert_no_hooks
from phase2_oracles import (dense_update, dense_spectrum, dense_overlap, dense_rank_slice,
                            drift_geometry, distribution_pair, raw_dla, restoration_pct)


def planted_update():
    generator = np.random.default_rng(102)
    left, _ = np.linalg.qr(generator.normal(size=(9, 3)))
    right, _ = np.linalg.qr(generator.normal(size=(7, 3)))
    # Distinct singular values make individual spectral slices identifiable.
    a, b = right.T, left @ np.diag([4., 2., 1.])
    return a, b, left, right


def test_dense_spectrum_has_analytic_energy_entropy_and_slices():
    a, b, left, right = planted_update()
    matrix = dense_update(a, b, -2)
    answer = dense_spectrum(matrix)
    np.testing.assert_allclose(answer["top_singular_values"][:3], [8, 4, 2], atol=1e-13)
    assert answer["numerical_rank"] == 3
    assert answer["frobenius_norm"] == pytest.approx(np.sqrt(84))
    assert answer["energy_top1"] == pytest.approx(16 / 21)
    assert answer["energy_top4"] == pytest.approx(1)
    p = np.array([4, 2, 1]) / 7
    assert answer["effective_rank"] == pytest.approx(np.exp(-sum(p * np.log(p))))
    np.testing.assert_allclose(dense_rank_slice(matrix, 0, 1), -8 * np.outer(left[:, 0], right[:, 0]), atol=1e-13)
    np.testing.assert_allclose(sum(dense_rank_slice(matrix, i, i + 1) for i in range(3)), matrix, atol=1e-13)


@pytest.mark.parametrize("slice_", [(-1, 1), (1, 1), (2, 1), (0, 8), (False, 1), (0, 1.5)])
def test_dense_rank_slice_rejects_invalid_indices(slice_):
    a, b, _, _ = planted_update()
    with pytest.raises(ValueError, match="slice"):
        dense_rank_slice(dense_update(a, b), *slice_)


def test_overlap_is_basis_invariant_and_does_not_count_null_completions():
    a, b, _, _ = planted_update()
    matrix = dense_update(a, b)
    # Nonorthogonal LoRA gauge changes A/B substantially but not B @ A.
    gauge = np.array([[2., 1., 0.], [0., .5, 1.], [0., 0., 3.]])
    gauged = dense_update(gauge @ a, b @ np.linalg.inv(gauge))
    for key, value in dense_overlap(matrix, gauged).items():
        assert value == pytest.approx(1, abs=1e-13), key
    antipodal = dense_overlap(matrix, -3 * matrix)
    assert antipodal["frobenius_cosine"] == pytest.approx(-1)
    assert antipodal["norm_ratio"] == pytest.approx(3)
    assert antipodal["subspace_overlap_u"] == pytest.approx(1)
    assert antipodal["subspace_overlap_v"] == pytest.approx(1)
    first, second = np.diag([1., 0., 0.]), np.diag([0., 1., 0.])
    assert dense_overlap(first, second) == {"frobenius_cosine": 0., "norm_ratio": 1.,
                                          "subspace_overlap_u": 0., "subspace_overlap_v": 0.}
    zero = dense_spectrum(np.zeros((5, 3)))
    assert zero["numerical_rank"] == 0
    assert zero["effective_rank"] is zero["energy_top1"] is zero["energy_top4"] is None
    near_null = dense_spectrum(first * 1e-13)
    assert near_null["effective_rank"] is near_null["energy_top1"] is near_null["energy_top4"] is None
    null = dense_overlap(first, np.zeros_like(first))
    assert null["frobenius_cosine"] is null["subspace_overlap_u"] is null["subspace_overlap_v"] is None


@pytest.mark.parametrize("student,cosine,ratio,orthogonal", [
    ([1., 0., 0.], 1., 1., 0.), ([-2., 0., 0.], -1., -2., 0.),
    ([0., 3., 0.], 0., 0., 1.), ([2., 3., 0.], 2 / np.sqrt(13), 2., 3 / np.sqrt(13)),
])
def test_triad_analytic_cases_and_pythagorean_identity(student, cosine, ratio, orthogonal):
    anchor = np.array([11., -7., 5.])
    answer = drift_geometry(anchor, anchor + [1, 0, 0], anchor + student)
    assert answer["alignment_cosine"] == pytest.approx(cosine)
    assert answer["transfer_ratio"] == pytest.approx(ratio)
    assert answer["orthogonal_drift_frac"] == pytest.approx(orthogonal)
    assert answer["projected_norm"]**2 + answer["orthogonal_norm"]**2 == pytest.approx(answer["student_norm"]**2)


def test_triad_random_cases_bounds_and_zero_denominators():
    generator = np.random.default_rng(77)
    for _ in range(32):
        anchor, teacher, student = generator.normal(size=(3, 17))
        answer = drift_geometry(anchor, teacher, student)
        assert -1 - 1e-14 <= answer["alignment_cosine"] <= 1 + 1e-14
        assert 0 <= answer["orthogonal_drift_frac"] <= 1 + 1e-14
        assert answer["projected_norm"]**2 + answer["orthogonal_norm"]**2 == pytest.approx(answer["student_norm"]**2)
    null_teacher = drift_geometry([0, 0], [0, 0], [1, 2])
    assert null_teacher["transfer_ratio"] is null_teacher["alignment_cosine"] is null_teacher["orthogonal_drift_frac"] is None
    null_student = drift_geometry([0, 0], [1, 0], [0, 0])
    assert null_student["transfer_ratio"] is null_student["alignment_cosine"] is null_student["orthogonal_drift_frac"] is None
    near_null = drift_geometry([0, 0], [1e-13, 0], [1, 2])
    assert near_null["transfer_ratio"] is near_null["alignment_cosine"] is near_null["orthogonal_drift_frac"] is None
    assert restoration_pct(0, 0) is None
    assert restoration_pct(1e-13, 0) is None
    assert restoration_pct(.25, .5) == -100  # Worsening must remain visible.


def norm_numpy(hidden, module, family):
    value = hidden.astype(np.float64)
    weight = module.weight.detach().double().numpy()
    if family == "gpt2":
        value = value - value.mean(axis=-1, keepdims=True)
        value /= np.sqrt((value**2).mean(axis=-1, keepdims=True) + module.eps)
        return value * weight + module.bias.detach().double().numpy()
    return value / np.sqrt((value**2).mean(axis=-1, keepdims=True) + module.variance_epsilon) * weight


@pytest.mark.parametrize("family", FAMILIES)
def test_existing_lens_matches_independent_dense_readout_all_layers_and_pins(model_factory, tokenizer, input_ids, family):
    from looking_glass.app_lens import project

    model = model_factory(family)
    if family == "gpt2":
        blocks, norm, prefix = model.transformer.h, model.transformer.ln_f, "transformer.h"
    else:
        core = model.model.language_model if family in ("qwen2_5_vl", "qwen3_vl") else model.model
        blocks, norm, prefix = core.layers, core.norm, "model.layers"
    saved, handles = {}, []
    def capture(layer):
        def hook(_module, _args, output):
            value = output[0] if isinstance(output, tuple) else output
            saved[layer] = value[0].detach().clone()
        return hook
    try:
        for layer, block in enumerate(blocks):
            handles.append(block.register_forward_hook(capture(layer)))
        with torch.inference_mode():
            output = model(input_ids=input_ids, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    sources = [{"layer_index": layer, "event_index": layer, "module_path": f"{prefix}.{layer}", "value": value}
               for layer, value in saved.items()]
    # Full vocabulary pins are exercised in batches satisfying the public limit.
    weight = model.lm_head.weight.detach().double().numpy()
    for start in range(0, 64, 8):
        pins = list(range(start, start + 8))
        result = project(model, tokenizer, family, sources, top_k=10, pinned_ids=pins,
                         input_token_ids=input_ids[0].tolist())
        for source, layer in zip(sources, result["layers"]):
            logits = norm_numpy(source["value"].numpy(), norm, family) @ weight.T
            for position, cell in enumerate(layer["cells"]):
                expected = distribution_pair(logits[position], logits[position])
                assert cell["entropy"] == pytest.approx(expected["a_entropy"], abs=2e-6)
                for pinned in cell["pinned"]:
                    token = pinned["token_id"]
                    assert pinned["rank"] == expected["a_rank"][token]
                    assert pinned["probability"] == pytest.approx(expected["a_prob"][token], abs=2e-8)
                assert [row["token_id"] for row in cell["top"]] == np.argsort(-logits[position])[:10].tolist()
    final = norm_numpy(saved[len(blocks) - 1].numpy(), norm, family) @ weight.T
    np.testing.assert_allclose(final, output.logits[0].detach().numpy(), atol=2e-7, rtol=2e-6)
    assert_no_hooks(model)


def test_raw_dla_is_linear_and_differs_from_normalizing_a_delta():
    a = np.array([2., -1., .5, 3.])
    b = np.array([1., 2., -2., 4.])
    weight = np.arange(28, dtype=float).reshape(7, 4) / 13
    delta = b - a
    np.testing.assert_allclose(raw_dla(delta, weight), b @ weight.T - a @ weight.T, atol=1e-14)
    normalize = lambda x: x / np.sqrt(np.mean(x**2) + 1e-6)
    true_lens_delta = normalize(b) @ weight.T - normalize(a) @ weight.T
    assert not np.allclose(true_lens_delta, raw_dla(normalize(delta), weight))
    assert not np.allclose(true_lens_delta, raw_dla(delta, weight))


def test_distribution_reference_ties_extreme_logits_and_additive_gauge():
    a, b = np.array([1000., 1000., -1000.]), np.array([999., 1000., -1000.])
    answer = distribution_pair(a, b)
    np.testing.assert_array_equal(answer["a_rank"], [1, 1, 3])
    np.testing.assert_array_equal(answer["b_rank"], [2, 1, 3])
    assert 0 <= answer["js_divergence"] <= np.log(2)
    assert 0 <= answer["total_variation"] <= 1
    shifted = distribution_pair(a + 1e4, b - 1e4)
    for key in ("kl_a_to_b", "kl_b_to_a", "js_divergence", "total_variation", "a_entropy", "b_entropy"):
        assert answer[key] == pytest.approx(shifted[key], abs=1e-14)


def manual_patch_forward(model, ids, modules, *, replacements=None, position=-1):
    """Independent sweep reference; no application tracing/patching functions.

    Replacements are concrete donor vectors keyed by (layer, site). Passing
    several keys patches a cumulative window in a single model forward.
    """
    replacements = replacements or {}
    saved, handles = {}, []
    def hook(point):
        def record_or_patch(_module, _args, output):
            value = output[0] if isinstance(output, tuple) else output
            if point in replacements:
                value = value.clone()
                value[0, position] = replacements[point].to(value)
            saved[point] = value[0, position].detach().clone()
            if point in replacements:
                return (value,) + output[1:] if isinstance(output, tuple) else value
        return record_or_patch
    try:
        for point, module in modules.items():
            handles.append(module.register_forward_hook(hook(point)))
        with torch.inference_mode():
            logits = model(input_ids=ids, use_cache=False).logits[0, -1].detach().double().numpy()
    finally:
        for handle in handles:
            handle.remove()
    assert_no_hooks(model)
    return logits, saved


@pytest.mark.parametrize("site", ["attention", "mlp", "block"])
def test_manual_patch_reference_matches_existing_single_layer_interventions(
        http_app, model_factory, tokenizer, lora_factory, tmp_path, site):
    from looking_glass.app_compare import run_compare

    state, _ = http_app
    model = model_factory("qwen3")
    root = tmp_path / "patch-base"
    model.save_pretrained(root)
    tokenizer.save_pretrained(root)
    state.runtime.load(str(root), device="cpu", mode="capture")
    runtime = state.runtime
    model = runtime.model
    adapter, a, b = lora_factory(module="model.layers.0.mlp.down_proj", in_features=64, out_features=32)
    runtime.load_adapter(str(adapter), adapter_id="qa-patch")
    weights_before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    pairs = runtime.adapters._get("qa-patch").pairs
    adapter_before = {name: (aa.clone(), bb.clone()) for name, (aa, bb, _) in pairs.items()}
    ids = tokenizer("hello world test", return_tensors="pt")["input_ids"]
    # A dense reference clone applies the same LoRA delta directly to a separate
    # model, rather than invoking production AdapterManager.applied.
    import copy
    donor = copy.deepcopy(model)
    with torch.no_grad():
        donor.model.layers[0].mlp.down_proj.weight.add_(torch.tensor(dense_update(a.numpy(), b.numpy(), 2), dtype=torch.float32))
    def modules_for(owner):
        return {(layer, site): (block.self_attn if site == "attention" else block.mlp if site == "mlp" else block)
                for layer, block in enumerate(owner.model.layers)}
    donor_logits, donor_vectors = manual_patch_forward(donor, ids, modules_for(donor))
    base_logits, own_vectors = manual_patch_forward(model, ids, modules_for(model))
    null_logits, _ = manual_patch_forward(model, ids, modules_for(model), replacements=own_vectors)
    np.testing.assert_array_equal(null_logits, base_logits)
    for layer in range(2):
        manual_logits, _ = manual_patch_forward(model, ids, modules_for(model),
                                               replacements={(layer, site): donor_vectors[(layer, site)]})
        expected = distribution_pair(manual_logits, donor_logits)
        result = run_compare(state, {"prompt": "hello world test", "condition_a": {"kind": "base"},
            "condition_b": {"kind": "adapter", "adapter_id": "qa-patch"},
            "intervention": {"target_condition": "a", "layer": layer, "site": site,
                             "token_position": 2, "operation": "patch_from_other"}})
        # The dense merged reference and factored runtime evaluate float32
        # matrix products in different orders; compare captures as well as
        # distributions, with tolerances below float32 logit roundoff.
        for point, vector in donor_vectors.items():
            torch.testing.assert_close(state.comparison["b"][point][-1], vector, rtol=2e-6, atol=2e-7)
        for key in ("kl_a_to_b", "kl_b_to_a", "js_divergence", "total_variation"):
            assert result["intervention_result"]["shift_to_other_condition"][key] == pytest.approx(expected[key], abs=2e-8)
        assert result["controls"]["base_weights_unchanged"]
        assert_no_hooks(model)
    # A cumulative reference is available even before the new sweep endpoint.
    cumulative_logits, _ = manual_patch_forward(model, ids, modules_for(model), replacements=donor_vectors)
    assert np.isfinite(cumulative_logits).all()
    if site == "block":
        np.testing.assert_allclose(cumulative_logits, donor_logits, atol=2e-7, rtol=2e-6)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, weights_before[name], rtol=0, atol=0)
    for name, (aa, bb, _) in pairs.items():
        torch.testing.assert_close(aa, adapter_before[name][0], rtol=0, atol=0)
        torch.testing.assert_close(bb, adapter_before[name][1], rtol=0, atol=0)
