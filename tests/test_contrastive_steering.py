"""Synthetic offline oracles for contrastive directions and explicit injections."""
import copy
import hashlib
import json

import numpy as np
import pytest
import torch

from conftest import FAMILIES, assert_no_hooks
from looking_glass.contrastive_steering import (
    deserialize_artifact, direction_alignment, evaluate_injection, fit_directions,
    fit_labeled_directions, serialize_artifact, steering_model_fingerprint, _paired_summary,
)
from looking_glass.model_ownership import ModelLease
from looking_glass.qwen_trace import decoder_layout, replace_tensor, capture_tensor


def manifest(family="llama", fingerprint="a" * 64, site="block"):
    return dict(family=family, model_fingerprint=fingerprint, dataset_fingerprint="b" * 64,
                layer=0, site=site, grouping="concept stem and prompt family jointly held out",
                splits=dict(fit=["fit-a", "fit-b", "fit-c", "fit-d"], calibration=["cal"], test=["test-a", "test-b"]))


def fit(positive=None, negative=None, **kwargs):
    if positive is None:
        positive = torch.tensor([[2., 1., 0.], [2., -1., 0.], [2., 0., .5], [2., 0., -.5]], dtype=torch.float64)
    negative = torch.zeros_like(positive) if negative is None else negative
    return fit_directions(positive, negative, group_ids=kwargs.pop("group_ids", manifest()["splits"]["fit"]),
                          row_ids=kwargs.pop("row_ids", ["a", "b", "c", "d"]), manifest=kwargs.pop("manifest", manifest()), **kwargs)


def protocol(**kwargs):
    return dict(strength=.4, max_offtarget_kl=.5, max_offtarget_accuracy_drop=1.,
                bootstrap_samples=100, seed=11, selection="predeclared", **kwargs)


def cases():
    return [dict(row_id=f"{kind}-{group}", group_id=group, kind=kind, input_ids=[4, 5, 6], position=1, answer_token=7)
            for group in ("test-a", "test-b") for kind in ("target", "off_target")]


def model_artifact(model, family="llama", site="block"):
    layout = decoder_layout(model, family)
    # Nonidentical concept contrasts ensure the paired-label null has a direction.
    positive = torch.randn(4, layout.hidden_size, generator=torch.Generator().manual_seed(44), dtype=torch.float64)
    return fit(positive, manifest=manifest(family, steering_model_fingerprint(model, family), site))


@pytest.mark.parametrize("method", ["mean", "top_pc"])
def test_planted_direction_with_pair_common_distractor(method):
    generator = torch.Generator().manual_seed(55)
    nuisance = torch.randn(4, 3, generator=generator, dtype=torch.float64) * 1e5
    contrast = torch.tensor([[2., 1., 0.], [2., -.7, 0.], [2., -.3, .5], [2., 0., -.5]], dtype=torch.float64)
    artifact = fit(nuisance + contrast, nuisance, method=method)
    assert np.allclose(artifact["direction"], [1., 0., 0.], atol=1e-10)
    _, _, vt = np.linalg.svd(contrast.numpy(), full_matrices=False)
    if method == "top_pc":
        assert abs(np.dot(artifact["direction"], vt[0])) == pytest.approx(1.)
    assert np.linalg.norm(artifact["random_direction"]) == pytest.approx(1.)
    assert np.linalg.norm(artifact["shuffled_direction"]) == pytest.approx(1.)


@pytest.mark.parametrize("method", ["mean", "top_pc"])
def test_balanced_shuffle_cancels_planted_signal(method):
    m = manifest()
    m["splits"]["fit"] = [f"fit-{i}" for i in range(17)]
    gen = torch.Generator().manual_seed(781)
    contrasts = .01 * torch.randn(17, 64, generator=gen, dtype=torch.float64)
    contrasts[:, 0] += 1.
    a = fit(contrasts, method=method, manifest=m, group_ids=m["splits"]["fit"],
            row_ids=m["splits"]["fit"])
    assert a == fit(contrasts, method=method, manifest=m, group_ids=m["splits"]["fit"],
                    row_ids=m["splits"]["fit"])
    cosine = float(np.dot(a["direction"], a["shuffled_direction"]))
    assert abs(cosine) < .4
    assert a["steering_shuffled_cosine"] == pytest.approx(cosine)
    # Independent NumPy oracle: one concept is unused, every other concept is
    # assigned once, and shared signal cancels before the estimator is fitted.
    torch.randn(64, generator=gen.manual_seed(0), dtype=torch.float64)
    order = torch.randperm(17, generator=gen).numpy()
    null_rows = contrasts.numpy()[order[:8]] - contrasts.numpy()[order[8:16]]
    expected = null_rows.mean(0)
    if method == "top_pc":
        _, _, vh = np.linalg.svd(null_rows, full_matrices=False)
        expected = vh[0] * np.sign(vh[0] @ expected)
    expected /= np.linalg.norm(expected)
    assert np.allclose(a["shuffled_direction"], expected, atol=1e-12)
    assert deserialize_artifact(serialize_artifact(a)) == a


@pytest.mark.parametrize("method", ["mean", "top_pc"])
def test_one_fit_concept_has_no_balanced_shuffle(method, model_factory, monkeypatch):
    model = model_factory("llama")
    m = manifest(fingerprint=steering_model_fingerprint(model, "llama"))
    m["splits"]["fit"] = ["fit-a"]
    a = fit(torch.ones(1, 32), method=method, manifest=m, group_ids=["fit-a"], row_ids=["a"])
    assert a["direction"] is not None
    assert a["shuffled_direction"] is None
    assert a["shuffled_undefined_reason"] == "insufficient_fit_concepts"
    assert a["steering_shuffled_cosine"] is None
    assert deserialize_artifact(serialize_artifact(a)) == a
    monkeypatch.setattr(model, "forward", lambda **kwargs: pytest.fail("undefined null forwarded"))
    report = evaluate_injection(model, a, cases(), protocol=protocol())
    assert report["status"] == "inconclusive" and report["model_forwards"] == 0


@pytest.mark.parametrize("method", ["mean", "top_pc"])
def test_identical_contrasts_leave_an_undefined_shuffle(method):
    a = fit(torch.ones(4, 3), method=method)
    assert a["direction"] is not None
    assert a["shuffled_direction"] is None and a["shuffled_undefined_reason"] == "zero_mean_contrast"
    assert a["steering_shuffled_cosine"] is None
    assert deserialize_artifact(serialize_artifact(a)) == a


def test_v1_artifacts_and_inconsistent_shuffle_cosine_are_rejected():
    a = fit(torch.randn(4, 8, generator=torch.Generator().manual_seed(45), dtype=torch.float64))
    legacy = copy.deepcopy(a)
    legacy["format"] = "model-looking-glass-steering-v1"
    legacy.pop("steering_shuffled_cosine")
    with pytest.raises(ValueError, match="schema"):
        deserialize_artifact(json.dumps(legacy))
    a["steering_shuffled_cosine"] = .99
    a["fingerprint"] = hashlib.sha256(json.dumps({k: v for k, v in a.items() if k != "fingerprint"},
                                                sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    with pytest.raises(ValueError, match="cosine"):
        serialize_artifact(a)


@pytest.mark.parametrize("method", ["mean", "top_pc"])
@pytest.mark.parametrize("scale", [1e-200, 1., 1e200])
def test_rounding_level_mean_is_null_at_any_input_scale(method, scale):
    m = manifest()
    m["splits"]["fit"] = ["fit-a", "fit-b", "fit-c"]
    x = torch.tensor([[.1, .2], [.2, .4], [-.3, -.6]], dtype=torch.float64) * scale
    a = fit(x, method=method, manifest=m, group_ids=m["splits"]["fit"], row_ids=["a", "b", "c"])
    assert a["direction"] is None and a["undefined_reason"] == "zero_mean_contrast"
    assert deserialize_artifact(serialize_artifact(a)) == a
    # A small but resolved contrast must remain defined under the same scaling.
    x[0, 0] += 1e-10 * scale
    assert fit(x, method="mean", manifest=m, group_ids=m["splits"]["fit"],
               row_ids=["a", "b", "c"])["direction"] is not None


@pytest.mark.parametrize("method", ["mean", "top_pc"])
@pytest.mark.parametrize("scale", [1e-200, 1., 1e200])
def test_labeled_cancellation_uses_raw_row_scale(method, scale):
    m = manifest()
    m["splits"]["fit"] = ["fit-a", "fit-b"]
    rows = torch.tensor([[.1, .2], [.2, .4], [-.3, -.6]], dtype=torch.float64) * scale
    # Both classes contain exactly the same rows, in a different summation order.
    x = torch.cat([rows, rows[[2, 0, 1]]]).repeat(2, 1)
    a = fit_labeled_directions(x, [1, 1, 1, 0, 0, 0] * 2,
                               group_ids=["fit-a"] * 6 + ["fit-b"] * 6,
                               row_ids=[str(i) for i in range(12)], manifest=m, method=method)
    assert a["direction"] is None and a["undefined_reason"] == "zero_mean_contrast"
    assert deserialize_artifact(serialize_artifact(a)) == a


@pytest.mark.parametrize("family", FAMILIES[1:])
def test_fingerprint_includes_nonpersistent_buffer_bytes_and_dtype(model_factory, family, monkeypatch):
    model = model_factory(family).to(dtype=torch.bfloat16)
    decoder = decoder_layout(model, family).decoder
    name, buffer = next((n, b) for n, b in decoder.named_buffers()
                        if n.endswith("inv_freq") and n not in decoder.state_dict())
    before = steering_model_fingerprint(model, family)
    parent_path, attr = name.rsplit(".", 1)
    parent = decoder.get_submodule(parent_path)
    setattr(parent, attr, buffer.float())
    assert steering_model_fingerprint(model, family) != before
    a = model_artifact(model, family)
    with torch.no_grad(): getattr(parent, attr)[0] += .25
    assert steering_model_fingerprint(model, family) != a["manifest"]["model_fingerprint"]
    monkeypatch.setattr(model, "forward", lambda **kwargs: pytest.fail("stale buffer forwarded"))
    with pytest.raises(ValueError, match="stale model fingerprint"):
        evaluate_injection(model, a, cases(), protocol=protocol())


def test_fingerprint_includes_attention_implementation(model_factory):
    model = model_factory("llama")
    before = steering_model_fingerprint(model, "llama")
    model.model.config._attn_implementation = "sdpa"
    assert steering_model_fingerprint(model, "llama") != before


def test_evaluation_requires_target_and_offtarget_within_each_concept(model_factory, monkeypatch):
    model = model_factory("llama")
    a = model_artifact(model)
    inputs = [cases()[0], cases()[3]]
    monkeypatch.setattr(model, "forward", lambda **kwargs: pytest.fail("unpaired concept forwarded"))
    with pytest.raises(ValueError, match="each evaluation concept"):
        evaluate_injection(model, a, inputs, protocol=protocol())


def test_concepts_have_equal_weight_and_labeled_rows_reduce_to_class_means():
    m = manifest()
    m["splits"]["fit"] = ["fit-a", "fit-b"]
    positive = torch.tensor([[2., 0.], [2., 0.], [0., 4.]], dtype=torch.float64)
    artifact = fit(positive, group_ids=["fit-a", "fit-a", "fit-b"], row_ids=["a", "b", "c"], manifest=m)
    assert np.allclose(artifact["direction"], np.array([1., 2.]) / np.sqrt(5))
    x = torch.cat([positive, torch.zeros(2, 2)], dim=0)
    labels = [1, 1, 1, 0, 0]
    labeled = fit_labeled_directions(x, labels, group_ids=["fit-a", "fit-a", "fit-b", "fit-a", "fit-b"],
                                     row_ids=["a", "b", "c", "d", "e"], manifest=m)
    assert np.allclose(labeled["direction"], artifact["direction"])
    assert labeled["fit_fingerprint"] != artifact["fit_fingerprint"]


@pytest.mark.parametrize("method", ["mean", "top_pc"])
def test_zero_contrast_is_null_and_roundtrips(method):
    artifact = fit(torch.zeros(4, 3), method=method)
    assert artifact["direction"] is None and artifact["undefined_reason"] == "zero_mean_contrast"
    assert deserialize_artifact(serialize_artifact(artifact)) == artifact
    assert direction_alignment(artifact, delta=torch.zeros(1, 3))["cosine_to_delta"] is None


def test_top_pc_tie_and_sign_ambiguity_are_null():
    tied = fit(torch.tensor([[1., 0.], [0., 1.], [0., 0.], [0., 0.]]), method="top_pc")
    assert tied["undefined_reason"] == "tied_top_contrastive_mode"
    orthogonal = fit(torch.tensor([[4., 0.], [-4., 0.], [0., 1.], [0., 1.]]), method="top_pc")
    assert orthogonal["undefined_reason"] == "unoriented_top_contrastive_mode"


def test_artifact_binding_reproducibility_preservation_and_tamper_rejection():
    x = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
    x.grad = torch.ones_like(x)
    saved, grad, rng = x.clone(), x.grad.clone(), torch.random.get_rng_state().clone()
    a = fit(x)
    assert a == fit(x)
    assert torch.equal(x, saved) and torch.equal(x.grad, grad) and torch.equal(torch.random.get_rng_state(), rng)
    assert deserialize_artifact(serialize_artifact(a)) == a
    for key, replacement in [("direction", [1., 0., 0.]), ("seed", 5), ("fit_fingerprint", "c" * 64)]:
        bad = copy.deepcopy(a)
        bad[key] = replacement
        with pytest.raises(ValueError):
            serialize_artifact(bad)
    with pytest.raises(ValueError, match="duplicate"):
        deserialize_artifact('{"format":"a","format":"b"}')
    changed = manifest()
    changed["splits"]["test"] = ["other"]
    assert fit(x, manifest=changed)["fingerprint"] != a["fingerprint"]
    assert fit(x * 2)["fit_fingerprint"] != a["fit_fingerprint"]


def test_alignment_matches_analytic_signed_cosine_and_projection():
    artifact = fit()
    r = direction_alignment(artifact, delta=torch.tensor([[-1., 1., 0.]]),
                            sensitivity_basis=torch.tensor([[1.], [0.], [0.]]))
    assert r["cosine_to_delta"] == pytest.approx(-1 / np.sqrt(2))
    assert r["sensitivity_subspace_fraction"] == pytest.approx(1.)
    assert direction_alignment(artifact, delta=torch.zeros(1, 3))["cosine_to_delta"] is None
    with pytest.raises(ValueError):
        direction_alignment(artifact, sensitivity_basis=torch.ones(3, 2))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
def test_input_precision_and_noncontiguous_byte_hashing(dtype):
    x = torch.tensor([[2., 2., 2., 2.], [1., -1., 0., 0.], [0., 0., .5, -.5]], dtype=dtype).T
    a = fit(x)
    assert np.allclose(a["direction"], [1., 0., 0.], atol=1e-6)
    assert a == fit(x.contiguous())


def test_fit_hash_scales_without_serializing_all_observations_and_supports_wide_basis():
    x = torch.zeros(128, 1024, dtype=torch.float64)
    x[:, 0] = 1.
    groups = [manifest()["splits"]["fit"][i % 4] for i in range(128)]
    a = fit(x, group_ids=groups, row_ids=[str(i) for i in range(128)])
    q = torch.zeros(1024, 1)
    q[0] = 1.
    assert direction_alignment(a, sensitivity_basis=q)["sensitivity_subspace_fraction"] == 1.
    assert len(serialize_artifact(a)) < 100_000


def test_group_bootstrap_gives_equal_weight_to_unequal_prompt_counts():
    rows = [dict(group_id=g, conditions={"steering": {"value": value}, "baseline": {"value": 0.}})
            for g, value in [("a", 1.), ("b", 3.), ("b", 3.), ("b", 3.)]]
    r = _paired_summary(rows, "value", "steering", "baseline", protocol())
    assert r["mean"] == 2.
    assert r["paired_group_bootstrap_95"] == [1., 3.]
    assert _paired_summary(rows[:1], "value", "steering", "baseline", protocol())["paired_group_bootstrap_95"] is None


def test_finite_extreme_scale_avoids_overflow_in_labeled_means():
    m = manifest()
    m["splits"]["fit"] = ["fit-a"]
    a = fit_labeled_directions(torch.tensor([[1e308, 0.], [1e308, 0.], [0., 0.]], dtype=torch.float64),
                               [1, 1, 0], group_ids=["fit-a"] * 3, row_ids=["a", "b", "c"], manifest=m)
    assert a["direction"] == [1., 0.]


@pytest.mark.parametrize("mutation", ["leak", "missing", "rows", "nan", "int", "shape", "budget", "seed", "method"])
def test_fit_preflight(mutation):
    x, n, m = torch.ones(4, 3), torch.zeros(4, 3), manifest()
    opts = {}
    if mutation == "leak": m["splits"]["test"] = ["fit-a"]
    elif mutation == "missing": m["splits"].pop("calibration")
    elif mutation == "rows": opts["row_ids"] = ["same"] * 4
    elif mutation == "nan": x[0, 0] = float("nan")
    elif mutation == "int": x = x.long()
    elif mutation == "shape": n = n[:, :2]
    elif mutation == "budget": x = n = torch.ones(4, 4097)
    elif mutation == "seed": opts["seed"] = True
    else: opts["method"] = "centered_pca"
    with pytest.raises(ValueError): fit(x, n, manifest=m, **opts)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("site", ["block", "attention", "mlp"])
def test_injection_all_text_families_sites_exact_controls_and_preservation(model_factory, family, site):
    model = model_factory(family)
    artifact = model_artifact(model, family, site)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    parameter = next(model.parameters())
    parameter.grad = torch.ones_like(parameter)
    rng = torch.random.get_rng_state().clone()
    report = evaluate_injection(model, artifact, cases(), protocol=protocol())
    assert report["status"] == "complete"
    assert report["model_forwards"] == report["model_forwards_upper_bound"] == 28
    assert all(r["controls_bitwise_equal"] for r in report["rows"])
    assert report["target_paired_deltas"]["steering"]["group_count"] == 2
    assert all(v == pytest.approx(.4, abs=1e-7) for v in report["realized_injection_norms"].values())
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert torch.equal(parameter.grad, torch.ones_like(parameter))
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert_no_hooks(model)
    json.dumps(report, allow_nan=False)


def test_injection_matches_independent_manual_hook_and_metric_oracle(model_factory):
    model = model_factory("llama")
    artifact = model_artifact(model)
    p = protocol()
    report = evaluate_injection(model, artifact, cases(), protocol=p)
    ids = torch.tensor([[4, 5, 6]])
    with torch.inference_mode():
        baseline = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0, -1].double()
        def edit(module, inputs, output):
            h, _ = capture_tensor(output)
            changed = h.clone()
            changed[0, 1] += torch.tensor(artifact["direction"], dtype=h.dtype) * p["strength"]
            return replace_tensor(output, changed)
        handle = model.model.layers[0].register_forward_hook(edit)
        try:
            changed = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0, -1].double()
        finally:
            handle.remove()
    lp, cp = baseline.log_softmax(0).numpy(), changed.log_softmax(0).numpy()
    row = report["rows"][0]["conditions"]["steering"]
    assert row["answer_log_probability"] == pytest.approx(cp[7], abs=1e-12)
    assert row["baseline_kl"] == pytest.approx(np.sum(np.exp(lp) * (lp - cp)), abs=1e-12)
    assert report["target_paired_deltas"]["steering"]["mean"] == pytest.approx(cp[7] - lp[7], abs=1e-12)
    assert report["target_paired_deltas"]["steering"]["paired_group_bootstrap_95"] == pytest.approx([cp[7] - lp[7]] * 2)
    p["max_offtarget_kl"] = 0.
    assert not evaluate_injection(model, artifact, cases(), protocol=p)["offtarget_budgets"]["steering"]["passed"]


def test_failure_after_target_cleans_hooks_and_releases_parent_lease(model_factory, monkeypatch):
    model = model_factory("llama")
    artifact = model_artifact(model)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    original, calls = model.lm_head.forward, [0]
    def fail(hidden):
        calls[0] += 1
        if calls[0] == 4: raise RuntimeError("injected downstream failure")
        return original(hidden)
    monkeypatch.setattr(model.lm_head, "forward", fail)
    with pytest.raises(RuntimeError, match="downstream"):
        evaluate_injection(model, artifact, cases(), protocol=protocol())
    assert_no_hooks(model)
    with ModelLease(model): pass
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


@pytest.mark.parametrize("mutation", ["fingerprint", "split", "ids", "position", "kinds", "groups", "strength", "search", "training", "hook"])
def test_evaluation_guards_before_any_forward(model_factory, monkeypatch, mutation):
    model = model_factory("llama")
    artifact, inputs, p = model_artifact(model), cases(), protocol()
    handle = None
    if mutation == "fingerprint":
        with torch.no_grad(): model.model.layers[0].mlp.gate_proj.weight[0, 0] += .1
    elif mutation == "split": inputs[0]["group_id"] = "fit-a"
    elif mutation == "ids": inputs[0]["input_ids"] = [100]
    elif mutation == "position": inputs[0]["position"] = 3
    elif mutation == "kinds": inputs = [r for r in inputs if r["kind"] == "target"]
    elif mutation == "groups": inputs = inputs[:2]
    elif mutation == "strength": p["strength"] = float("nan")
    elif mutation == "search": p["selection"] = "best_test_strength"
    elif mutation == "training": model.train()
    else: handle = model.model.layers[0].register_forward_hook(lambda *args: None)
    def fail(*args, **kwargs): raise AssertionError("preflight forwarded")
    monkeypatch.setattr(model, "forward", fail)
    try:
        with pytest.raises(ValueError): evaluate_injection(model, artifact, inputs, protocol=p)
    finally:
        if handle is not None: handle.remove()


@pytest.mark.parametrize("token", [60, 61, 62, 63])
def test_visual_placeholders_rejected_before_forward(model_factory, monkeypatch, token):
    model = model_factory("qwen2_5_vl")
    artifact, inputs = model_artifact(model, "qwen2_5_vl"), cases()
    inputs[0]["input_ids"][0] = token
    monkeypatch.setattr(model, "forward", lambda **kwargs: pytest.fail("visual input forwarded"))
    with pytest.raises(ValueError, match="text-only"):
        evaluate_injection(model, artifact, inputs, protocol=protocol())


def test_null_artifact_is_inconclusive_without_forward(model_factory, monkeypatch):
    model = model_factory("llama")
    a = fit(torch.zeros(4, 32), manifest=manifest(fingerprint=steering_model_fingerprint(model, "llama")))
    monkeypatch.setattr(model, "forward", lambda **kwargs: pytest.fail("null direction forwarded"))
    report = evaluate_injection(model, a, cases(), protocol=protocol())
    assert report["status"] == "inconclusive" and report["model_forwards"] == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_zero_and_negative_strength_and_reduced_precision(model_factory, dtype):
    model = model_factory("llama").to(dtype=dtype)
    artifact = model_artifact(model)
    p = protocol()
    p["strength"] = 0.
    r = evaluate_injection(model, artifact, cases(), protocol=p)
    assert r["target_paired_deltas"]["steering"]["mean"] == 0.
    assert all(v["passed"] for v in r["offtarget_budgets"].values())
    p["strength"] = -.4
    r = evaluate_injection(model, artifact, cases(), protocol=p)
    assert r["status"] == "complete"
    assert r["realized_injection_norms"]["steering"] == pytest.approx(.4, rel=.01)


@pytest.mark.cuda
def test_optional_cuda_repeated_injection_has_bounded_live_memory(model_factory, request):
    if not request.config.getoption("--run-cuda") or not torch.cuda.is_available():
        pytest.skip("optional CUDA check requires --run-cuda")
    model = model_factory("llama", device="cuda")
    artifact = model_artifact(model)
    live = []
    for _ in range(3):
        assert evaluate_injection(model, artifact, cases(), protocol=protocol())["status"] == "complete"
        assert_no_hooks(model)
        torch.cuda.synchronize()
        live.append(torch.cuda.memory_allocated())
    assert live[-1] <= live[0] + 1024**2
