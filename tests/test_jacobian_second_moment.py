"""Independent dense/analytic CPU checks for the streamed Task #11 estimator."""
import json

import numpy as np
import pytest
import torch

from conftest import assert_no_hooks
from jacobian_sensitivity_oracles import directional_sensitivity
from looking_glass import jacobian_sensitivity as sensitivity
from looking_glass.jacobian_lens import decoder_stack, prompt_jacobians
from looking_glass.model_ownership import ModelLease


def prompts():
    return ({"a": torch.tensor([[4, 5, 6]]), "b": torch.tensor([[5, 6, 4, 5]])},
            {"c": torch.tensor([[6, 4, 5]]), "d": torch.tensor([[7, 6, 5, 4, 3]])})


def directions():
    # Include tiny nonzero and exactly zero perturbations, without normalizing.
    return torch.stack([torch.eye(32)[0], torch.eye(32)[1] * 1e-9, torch.zeros(32)]).double()


def dense_prompt_jacobian(model, family, ids, shift=None):
    """Different construction: differentiate a uniform source injection.

    Sum target positions; inject dh / valid_count into every source position.
    This yields the current lens's source mean / target sum convention.
    """
    decoder, blocks = decoder_stack(model, family)
    valid = list(range(ids.shape[1] - 1))

    def run(displacement):
        captured = []

        def inject(_module, _inputs, output):
            tensor = output if torch.is_tensor(output) else output[0]
            changed = tensor.clone()
            changed[:, valid] = changed[:, valid] + displacement / len(valid)
            return changed if torch.is_tensor(output) else (changed, *output[1:])

        def record(_module, _inputs, output):
            captured.append(output if torch.is_tensor(output) else output[0])

        handles = [blocks[0].register_forward_hook(inject), blocks[-1].register_forward_hook(record)]
        try:
            decoder(input_ids=ids, use_cache=False)
            return captured[0][0, valid].sum(0)
        finally:
            for handle in handles:
                handle.remove()

    if shift is not None:
        return run(shift).detach()
    return torch.autograd.functional.jacobian(run, torch.zeros(32)).double()


@pytest.mark.parametrize("family", ["gpt2", "llama"])
@pytest.mark.parametrize("selected", [False, True])
def test_streamed_estimator_matches_independent_dense_tiny_model(model_factory, family, selected):
    model = model_factory(family)
    calibration, heldout = prompts()
    vectors = directions()
    indices = [0, 3, 7] if selected else list(range(32))
    metric = [1., .5, 2.] if selected else [1.] * 32
    prompt_weights = {"a": 3., "b": 1., "c": 1., "d": 2.}
    report = sensitivity.evaluate_sensitivity(model, family, calibration, heldout, vectors,
                                              output_indices=indices if selected else None,
                                              output_weights=metric, prompt_weights=prompt_weights,
                                              dim_batch=3, skip_first=0)
    assert report["output_scope"] == ("selected_output_approximation" if selected else "full_output")
    for split_name, split in [("calibration", calibration), ("heldout", heldout)]:
        dense = torch.stack([dense_prompt_jacobian(model, family, ids) for ids in split.values()])
        dense = dense[:, indices] * torch.tensor(metric).sqrt()[None, :, None]
        weights = [prompt_weights[key] for key in split]
        actual = report[split_name]
        for i, vector in enumerate(vectors):
            expected = directional_sensitivity(dense.numpy(), vector.numpy(), output_basis="weighted final residual",
                                               prompt_weights=weights, rtol=report["rtol"])
            for name in ("mean_lens_energy", "mean_squared_response", "response_variance",
                         "inactivity_energy_scale"):
                expected_name = "inactivity_energy_scale" if name == "inactivity_energy_scale" else name
                assert actual[name][i] == pytest.approx(expected[expected_name], rel=2e-5, abs=1e-30)
            assert actual["classification"][i] == expected["classification"]
            assert actual["cancellation_fraction"][i] == pytest.approx(expected["cancellation_fraction"], abs=1e-7)
        assert actual["sample_count"] == 2
        assert actual["prompt_weights"] == pytest.approx(np.array(weights) / sum(weights))
    existing, _ = prompt_jacobians(model, family, calibration["a"], dim_batch=5, skip_first=0)
    torch.testing.assert_close(existing[0].double(), dense_prompt_jacobian(model, family, calibration["a"]),
                               rtol=2e-5, atol=1e-7)
    json.dumps(report, allow_nan=False)
    assert_no_hooks(model)


def test_analytic_cancellation_weighting_uncertainty_and_scale(model_factory, monkeypatch):
    model = model_factory("llama")

    def analytic(_model, _family, ids, vectors, _layer, indices, metric, _batch, _skip):
        sign = 1. if int(ids[0, 0]) % 2 == 0 else -1.
        matrix = torch.zeros(32, 32, dtype=torch.float64)
        matrix[0, 0], matrix[1, 1] = 1., sign
        rows = matrix[indices] * metric.sqrt()[:, None]
        return vectors @ rows.T, float(rows.square().sum())

    monkeypatch.setattr(sensitivity, "_prompt_responses", analytic)
    calibration, heldout = prompts()
    vectors = torch.stack([torch.eye(32)[1], torch.eye(32)[1] * 1e-9,
                           torch.eye(32)[0] * 1e-7, torch.eye(32)[2]])
    report = sensitivity.evaluate_sensitivity(model, "llama", calibration, heldout, vectors,
                                              prompt_weights={"a": 3., "b": 1., "c": 1., "d": 1.}, skip_first=0)
    assert report["calibration"]["classification"] == ["partial_averaging_cancellation"] * 2 + [
        "local_response", "locally_inactive_for_declared_sample"]
    assert report["heldout"]["classification"][:2] == ["averaging_cancellation"] * 2
    assert report["calibration"]["cancellation_fraction"][:2] == pytest.approx([.5, .5])
    assert report["calibration"]["mean_lens_energy"][0] == .25
    assert report["heldout"]["mean_squared_response"][0] == 1.
    assert report["calibration"]["second_moment_standard_error"] == [0.] * 4
    assert report["calibration"]["effective_sample_count"] == 1.6


@pytest.mark.parametrize("noise", [6e-8, 4e-3])
@pytest.mark.parametrize("opposite", [False, True])
def test_default_reporting_threshold_for_noisy_responses(model_factory, monkeypatch, noise, opposite):
    model = model_factory("llama")

    def noisy(_model, _family, ids, vectors, _layer, indices, metric, _batch, _skip):
        first = int(ids[0, 0]) % 2 == 0
        row = torch.tensor([1., 0.] if first else [-1. if opposite else 1., noise],
                           dtype=torch.float32).double()
        return vectors[:, :1] * row[None, :], float(row.square().sum())

    monkeypatch.setattr(sensitivity, "_prompt_responses", noisy)
    calibration, heldout = prompts()
    report = sensitivity.evaluate_sensitivity(model, "llama", calibration, heldout, directions()[:1],
                                              output_indices=[0, 1], skip_first=0)
    assert report["rtol"] == 1e-2
    for split in ("calibration", "heldout"):
        summary = report[split]
        assert summary["classification"] == ["averaging_cancellation" if opposite else "local_response"]
        assert summary["cancellation_detected"] == [opposite]
        fraction = summary["cancellation_fraction"][0]
        assert (fraction >= .99) if opposite else (fraction <= .01)


def test_same_sign_response_variance_and_prompt_standard_error(model_factory, monkeypatch):
    model = model_factory("llama")

    def analytic(_model, _family, ids, vectors, _layer, indices, metric, _batch, _skip):
        magnitude = 1. if int(ids[0, 0]) % 2 == 0 else 3.
        return torch.ones(len(vectors), len(indices)).double() * magnitude, 32. * magnitude ** 2

    monkeypatch.setattr(sensitivity, "_prompt_responses", analytic)
    calibration, heldout = prompts()
    report = sensitivity.evaluate_sensitivity(model, "llama", calibration, heldout, directions()[:1],
                                              output_indices=[0], skip_first=0)
    for split in ("calibration", "heldout"):
        assert report[split]["mean_lens_energy"] == [4.]
        assert report[split]["mean_squared_response"] == [5.]
        assert report[split]["response_variance"] == [1.]
        assert report[split]["cancellation_fraction"] == [0.]
        # Energies 1 and 9: sample variance 32, variance of mean 16.
        assert report[split]["second_moment_standard_error"] == [4.]
        assert report[split]["classification"] == ["local_response"]
    weighted = sensitivity.evaluate_sensitivity(model, "llama", calibration, heldout, directions()[:1],
                                                output_indices=[0], skip_first=0,
                                                prompt_weights={"a": 3., "b": 1., "c": 0., "d": 1.})
    # Weighted sample variance stays 32, SE=sqrt(32*(.75^2+.25^2)).
    assert weighted["calibration"]["second_moment_standard_error"] == pytest.approx([np.sqrt(20.)])
    assert weighted["heldout"]["positive_weight_sample_count"] == 1
    assert weighted["heldout"]["second_moment_standard_error"] == [None]


@pytest.mark.parametrize("failure", [None, "forward", "backward"])
def test_base_adapter_gradients_and_hooks_preserved(model_factory, lora_factory, monkeypatch, failure):
    from looking_glass.app_adapters import AdapterManager

    model = model_factory("llama")
    root, _, _ = lora_factory(module="model.layers.1.self_attn.q_proj")
    manager = AdapterManager()
    manager.load(model, "llama", root, device="cpu", adapter_id="qa")
    parameter = next(model.parameters())
    parameter.grad = torch.full_like(parameter, .125)
    grad = parameter.grad
    before = {name: value.clone() for name, value in model.state_dict().items()}
    pairs = {name: (a.clone(), b.clone()) for name, (a, b, _) in manager._get("qa").pairs.items()}
    calibration, heldout = prompts()

    def fail(*args, **kwargs):
        raise RuntimeError("injected sensitivity failure")

    try:
        with monkeypatch.context() as patch:
            if failure == "forward":
                patch.setattr(model.model.layers[-1], "forward", fail)
            if failure == "backward":
                patch.setattr(torch.autograd, "grad", fail)
            with manager.applied(model, "qa", .7):
                if failure:
                    with pytest.raises(RuntimeError, match="injected sensitivity failure"):
                        sensitivity.evaluate_sensitivity(model, "llama", calibration, heldout, directions(),
                                                         output_indices=[0, 1], skip_first=0)
                else:
                    sensitivity.evaluate_sensitivity(model, "llama", calibration, heldout, directions(),
                                                     output_indices=[0, 1], skip_first=0)
        assert_no_hooks(model)
        lease = ModelLease(model)
        lease.acquire()
        lease.release()
        assert parameter.grad is grad
        torch.testing.assert_close(grad, torch.full_like(grad, .125), rtol=0, atol=0)
        assert all(p.grad is None for p in list(model.parameters())[1:])
        assert all(not p.requires_grad for p in model.parameters())
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        for name, (a, b, _) in manager._get("qa").pairs.items():
            torch.testing.assert_close(a, pairs[name][0], rtol=0, atol=0)
            torch.testing.assert_close(b, pairs[name][1], rtol=0, atol=0)
    finally:
        manager.clear()


@pytest.mark.parametrize("family", ["gpt2", "llama"])
def test_heldout_finite_residual_edit_matches_local_response(model_factory, family):
    model = model_factory(family)
    _, heldout = prompts()
    for ids in heldout.values():
        jacobian = dense_prompt_jacobian(model, family, ids)
        delta = torch.linspace(-1., 1., 32) * 1e-3
        difference = dense_prompt_jacobian(model, family, ids, delta) - dense_prompt_jacobian(model, family, ids, torch.zeros(32))
        torch.testing.assert_close(difference.double(), jacobian @ delta.double(), rtol=5e-3, atol=5e-6)
    assert_no_hooks(model)


@pytest.mark.parametrize("family", ["gpt2", "llama"])
def test_finite_edit_next_token_endpoint_is_checked_separately(model_factory, family):
    model = model_factory(family)
    _, blocks = decoder_stack(model, family)
    _, heldout = prompts()
    for ids in heldout.values():
        with torch.inference_mode():
            baseline = model(input_ids=ids, use_cache=False).logits[0, -1].clone()

        def edited_logits(delta):
            def inject(_module, _inputs, output):
                tensor = output if torch.is_tensor(output) else output[0]
                changed = tensor.clone()
                changed[:, :-1] += delta / (ids.shape[1] - 1)
                return changed if torch.is_tensor(output) else (changed, *output[1:])

            handle = blocks[0].register_forward_hook(inject)
            try:
                with torch.inference_mode():
                    return model(input_ids=ids, use_cache=False).logits[0, -1].clone()
            finally:
                handle.remove()

        # A finite edit gets an actual model-output endpoint, independent of G.
        # This synthetic distribution shift makes no semantic-transfer claim.
        noop = edited_logits(torch.zeros(32))
        shifted = edited_logits(torch.linspace(-1., 1., 32) * .01)
        torch.testing.assert_close(noop, baseline, rtol=0., atol=0.)
        tv = float((shifted.softmax(-1) - baseline.softmax(-1)).abs().sum() / 2.)
        assert np.isfinite(tv) and tv > 0.
    assert_no_hooks(model)


@pytest.mark.parametrize("case", ["overlap_id", "overlap_tokens", "bad_weights", "bad_metric", "bad_indices",
                                  "too_many_directions", "too_many_tokens", "work_cap", "training", "grad"])
def test_preflight_rejects_invalid_or_unbounded_requests_before_hooks(model_factory, monkeypatch, case):
    model = model_factory("llama")
    calibration, heldout = prompts()
    options = dict(output_indices=[0, 1], skip_first=0)
    vectors = directions()
    if case == "overlap_id":
        heldout["a"] = heldout.pop("c")
    elif case == "overlap_tokens":
        heldout["c"] = calibration["a"].clone()
    elif case == "bad_weights":
        options["prompt_weights"] = {"a": 1.}
    elif case == "bad_metric":
        options["output_weights"] = [1., -1.]
    elif case == "bad_indices":
        options["output_indices"] = [0, 0]
    elif case == "too_many_directions":
        vectors = torch.ones(33, 32)
    elif case == "too_many_tokens":
        heldout["c"] = torch.ones(1, 129, dtype=torch.long)
    elif case == "work_cap":
        monkeypatch.setattr(sensitivity, "MAX_BACKWARD_PASSES", 1)
    elif case == "training":
        model.train()
    elif case == "grad":
        next(model.parameters()).requires_grad_(True)

    def fail(*args, **kwargs):
        raise AssertionError("preflight must precede any prompt evaluation")

    monkeypatch.setattr(sensitivity, "_prompt_responses", fail)
    with pytest.raises(ValueError):
        sensitivity.evaluate_sensitivity(model, "llama", calibration, heldout, vectors, **options)
    assert_no_hooks(model)


def test_streaming_path_never_allocates_width_squared(model_factory, monkeypatch):
    model = model_factory("llama")
    calibration, heldout = prompts()
    # Dense J-lens is forbidden; guard common factory calls against [width,width].
    monkeypatch.setattr("looking_glass.jacobian_lens.prompt_jacobians",
                        lambda *a, **k: pytest.fail("production estimator called dense J-lens"))
    original = torch.zeros

    def zeros(*shape, **kwargs):
        assert shape not in ((32, 32), ([32, 32],), ((32, 32),))
        return original(*shape, **kwargs)

    monkeypatch.setattr(torch, "zeros", zeros)
    with torch.inference_mode():
        report = sensitivity.evaluate_sensitivity(model, "llama", calibration, heldout, directions(),
                                                  output_indices=[0, 1], dim_batch=1, skip_first=0)
    assert report["backward_passes"] == 8
    assert_no_hooks(model)
