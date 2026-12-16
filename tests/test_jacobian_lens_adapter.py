"""Offline tiny-model tests for adapter-scoped Jacobian lens fitting & fingerprinting (Task #36)."""
import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from conftest import FAMILIES, assert_no_hooks
from looking_glass import app_jlens, app_lens, jacobian_lens, jacobian_sensitivity, jlens_cli
from looking_glass.app import AppState
from looking_glass.app_adapters import AdapterManager
from looking_glass.app_runtime import LocalModelRuntime
from looking_glass.model_ownership import ModelLease
from test_jacobian_lens_qwen import build_tiny_model


def layer_targets(model, family):
    """Return (layer_0_target, layer_1_target, out_features) on a >=2-layer tiny model."""
    if family == "gpt2":
        return "transformer.h.0.attn.c_attn", "transformer.h.1.attn.c_attn", 96
    if family in ("qwen2_5_vl", "qwen3_vl"):
        proj = model.model.language_model.layers[0].self_attn.q_proj
        return (
            "model.language_model.layers.0.self_attn.q_proj",
            "model.language_model.layers.1.self_attn.q_proj",
            proj.out_features,
        )
    proj = model.model.layers[0].self_attn.q_proj
    return "model.layers.0.self_attn.q_proj", "model.layers.1.self_attn.q_proj", proj.out_features


def make_multilayer_lora(tmp_path, family, model, *, name="lora", rank=2, seed=11):
    """Create a synthetic PEFT LoRA targeting layers 0 and 1 (so derivatives through layer 1 change)."""
    t0, t1, out_width = layer_targets(model, family)
    gen = torch.Generator().manual_seed(seed)
    tensors = {}
    for target in (t0, t1):
        a = torch.randn(rank, 32, generator=gen, dtype=torch.float32) * 0.35
        b = torch.randn(out_width, rank, generator=gen, dtype=torch.float32) * 0.35
        tensors[f"base_model.model.{target}.lora_A.weight"] = a
        tensors[f"base_model.model.{target}.lora_B.weight"] = b
    root = tmp_path / name
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": rank * 2,
        "target_modules": sorted({t0.rsplit(".", 1)[-1], t1.rsplit(".", 1)[-1]}),
        "bias": "none",
        "fan_in_fan_out": family == "gpt2",
    }
    (root / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    save_file(tensors, str(root / "adapter_model.safetensors"))
    return root


def uniform_adapted_injection(model, family, ids, source_layer, displacement, *,
                              manager, adapter_id, scale, rank_slice=None, skip_first=0):
    """Evaluate sum_{p' in valid} h_last(p') under AdapterManager.applied after uniform source injection."""
    decoder, blocks = jacobian_lens.decoder_stack(model, family)
    valid = jacobian_lens.valid_positions(ids.shape[1], skip_first)
    captured = []

    def inject(_module, _inputs, output):
        tensor = output if torch.is_tensor(output) else output[0]
        changed = tensor.clone()
        changed[:, valid] = changed[:, valid] + displacement / len(valid)
        return changed if torch.is_tensor(output) else (changed, *output[1:])

    def record(_module, _inputs, output):
        captured.append(output if torch.is_tensor(output) else output[0])

    with manager.applied(model, adapter_id, scale, rank_slice=rank_slice):
        handles = [
            blocks[source_layer].register_forward_hook(inject),
            blocks[-1].register_forward_hook(record),
        ]
        try:
            decoder(input_ids=ids, use_cache=False)
            return captured[0][0, valid].sum(0)
        finally:
            for handle in reversed(handles):
                handle.remove()


@pytest.mark.parametrize("family", FAMILIES)
def test_adapter_scoped_finite_difference_and_rank_slice_parity(tmp_path, family):
    model = build_tiny_model(family, num_layers=3, seed=505)
    root = make_multilayer_lora(tmp_path, family, model, name=f"lora-{family}", rank=2, seed=19)
    manager = AdapterManager()
    ids = torch.tensor([[4, 5, 6, 7, 8]], dtype=torch.int64)
    try:
        manager.load(model, family, str(root), device="cpu", adapter_id="qa")
        base_j, base_valid = jacobian_lens.prompt_jacobians(model, family, ids, dim_batch=5, skip_first=1)
        assert base_valid == 3

        # scale=0.0 must match base exactly.
        zero_j, _ = jacobian_lens.prompt_jacobians(
            model, family, ids, dim_batch=5, skip_first=1,
            adapter_manager=manager, adapter_id="qa", adapter_scale=0.0,
        )
        for layer in (0, 1):
            torch.testing.assert_close(zero_j[layer], base_j[layer], rtol=0.0, atol=0.0)

        gen = torch.Generator().manual_seed(91)
        dh = torch.randn(32, generator=gen)
        u = torch.randn(32, generator=gen)
        eps = 1e-4

        for scale, rslice in ((0.85, None), (-0.6, [0, 1]), (1.1, [1, 2])):
            adapted_j, valid = jacobian_lens.prompt_jacobians(
                model, family, ids, dim_batch=5, skip_first=1,
                adapter_manager=manager, adapter_id="qa", adapter_scale=scale,
                adapter_rank_slice=rslice,
            )
            assert valid == 3
            # Adapted layer-0 Jacobian must differ from base when LoRA targets layer 1.
            assert float((adapted_j[0] - base_j[0]).abs().max()) > 1e-4

            # Matches externally wrapped AdapterManager.applied (including from inside inference_mode!).
            with torch.inference_mode(), manager.applied(model, "qa", scale, rank_slice=rslice):
                wrapped_j, _ = jacobian_lens.prompt_jacobians(model, family, ids, dim_batch=5, skip_first=1)
            for layer in (0, 1):
                torch.testing.assert_close(adapted_j[layer], wrapped_j[layer], rtol=1e-5, atol=1e-6)

            for layer in (0, 1):
                dense = torch.autograd.functional.jacobian(
                    lambda disp: uniform_adapted_injection(
                        model, family, ids, layer, disp,
                        manager=manager, adapter_id="qa", scale=scale, rank_slice=rslice, skip_first=1,
                    ),
                    torch.zeros(32),
                )
                torch.testing.assert_close(adapted_j[layer], dense, rtol=2e-5, atol=1e-6)

                with torch.inference_mode():
                    f_plus = uniform_adapted_injection(
                        model, family, ids, layer, eps * dh,
                        manager=manager, adapter_id="qa", scale=scale, rank_slice=rslice, skip_first=1,
                    )
                    f_minus = uniform_adapted_injection(
                        model, family, ids, layer, -eps * dh,
                        manager=manager, adapter_id="qa", scale=scale, rank_slice=rslice, skip_first=1,
                    )
                fd_vec = (f_plus - f_minus) / (2.0 * eps)
                pred_vec = adapted_j[layer] @ dh
                torch.testing.assert_close(pred_vec, fd_vec, rtol=2e-2, atol=2e-3)
                assert float((u * pred_vec).sum()) == pytest.approx(float((u * fd_vec).sum()), rel=2e-2, abs=2e-3)

        assert_no_hooks(model)
    finally:
        manager.clear()


@pytest.mark.parametrize("family", FAMILIES)
def test_adapter_scoped_selected_cotangent_and_second_moment_parity(tmp_path, family):
    model = build_tiny_model(family, num_layers=3, seed=606)
    root = make_multilayer_lora(tmp_path, family, model, name=f"lora-cs-{family}", rank=2, seed=23)
    manager = AdapterManager()
    ids = torch.tensor([[4, 5, 6, 7, 8]], dtype=torch.int64)
    gen = torch.Generator().manual_seed(101)
    cotangents = torch.randn(5, 32, generator=gen, dtype=torch.float32)
    cotangents_before = cotangents.clone()
    try:
        manager.load(model, family, str(root), device="cpu", adapter_id="qa")
        full_j, valid_full = jacobian_lens.prompt_jacobians(
            model, family, ids, dim_batch=4, skip_first=1,
            adapter_manager=manager, adapter_id="qa", adapter_scale=0.75, adapter_rank_slice=[0, 1],
        )
        cot_j, valid_cot = jacobian_lens.prompt_cotangent_jacobians(
            model, family, ids, cotangents, dim_batch=2, skip_first=1,
            adapter_manager=manager, adapter_id="qa", adapter_scale=0.75, adapter_rank_slice=[0, 1],
        )
        assert valid_cot == valid_full == 3
        torch.testing.assert_close(cotangents, cotangents_before, rtol=0.0, atol=0.0)
        for layer in (0, 1):
            assert cot_j[layer].shape == (5, 32)
            torch.testing.assert_close(cot_j[layer], cotangents @ full_j[layer], rtol=2e-5, atol=1e-6)

        # Save/load selected_cotangent adapted lens and verify projection + transport guard.
        cot_hash = jacobian_lens.cotangent_basis_digest(cotangents)
        identity = jacobian_lens.model_state_identity(
            model, family, adapter_manager=manager, adapter_id="qa", adapter_scale=0.75,
            adapter_rank_slice=[0, 1], estimator_mode=jacobian_lens.ESTIMATOR_SELECTED_COTANGENT,
            cotangent_basis_hash=cot_hash,
        )
        fit = jacobian_lens.LensFit(
            identity["fingerprint"], family, layer_count=3, width=32, skip_first=1, max_tokens=64,
            base_fingerprint=identity["base_fingerprint"], adapter_id="qa",
            adapter_weights_hash=identity["adapter_weights_hash"], adapter_scale=0.75,
            adapter_rank_slice=[0, 1], estimator_mode=jacobian_lens.ESTIMATOR_SELECTED_COTANGENT,
            cotangents=cotangents,
        )
        fit.add(cot_j, valid_cot, token_ids=ids)
        lens = fit.lens()
        saved = tmp_path / f"cot-{family}.safetensors"
        lens.save(saved)
        reloaded = jacobian_lens.JacobianLens.load(saved)
        assert reloaded.estimator_mode == jacobian_lens.ESTIMATOR_SELECTED_COTANGENT
        assert reloaded.cotangent_basis_hash == cot_hash
        assert reloaded.prompt_set_hash is not None
        assert jacobian_lens.verify_lens_binding(reloaded, identity)["basis_match"] == "exact"

        h = torch.randn(2, 32)
        torch.testing.assert_close(reloaded.project_cotangents(h, 0), (h @ full_j[0].T) @ cotangents.T, rtol=2e-5, atol=1e-5)
        with pytest.raises(ValueError, match="full-width"):
            reloaded.transport(h, 0)

        # Adapter-scoped second-moment evaluate_sensitivity parity + composite provenance.
        calibration = {"p1": torch.tensor([[4, 5, 6, 7]]), "p2": torch.tensor([[5, 6, 7, 8]])}
        heldout = {"p3": torch.tensor([[6, 7, 8, 9]]), "p4": torch.tensor([[7, 8, 9, 4]])}
        directions = torch.stack([torch.eye(32)[0], torch.eye(32)[2]]).double()
        report = jacobian_sensitivity.evaluate_sensitivity(
            model, family, calibration, heldout, directions,
            layer=0, output_indices=[0, 4, 9], output_weights=[1.0, 0.5, 2.0],
            dim_batch=2, skip_first=0,
            adapter_manager=manager, adapter_id="qa", adapter_scale=0.75, adapter_rank_slice=[0, 1],
        )
        assert report["lens_basis"] == "adapted"
        assert report["external_hooks_present"] is False
        assert report["adapter_id"] == "qa"
        assert report["adapter_scale"] == 0.75
        assert report["adapter_rank_slice"] == [0, 1]
        assert report["estimator_mode"] == jacobian_lens.ESTIMATOR_SECOND_MOMENT
        assert len(report["prompt_set_hash"]) == 64
        assert len(report["artifact_fingerprint"]) == 64
        json.dumps(report, allow_nan=False)

        sm_identity = jacobian_lens.model_state_identity(
            model, family, adapter_manager=manager, adapter_id="qa", adapter_scale=0.75,
            adapter_rank_slice=[0, 1], source_layers=[0],
            estimator_mode=jacobian_lens.ESTIMATOR_SECOND_MOMENT,
        )
        assert jacobian_lens.verify_lens_binding(report, sm_identity)["basis_match"] == "exact"

        wrong_scale_id = jacobian_lens.model_state_identity(
            model, family, adapter_manager=manager, adapter_id="qa", adapter_scale=0.25,
            adapter_rank_slice=[0, 1], source_layers=[0],
            estimator_mode=jacobian_lens.ESTIMATOR_SECOND_MOMENT,
        )
        with pytest.raises(ValueError, match="mismatch"):
            jacobian_lens.verify_lens_binding(report, wrong_scale_id)

        for split_name, split in (("calibration", calibration), ("heldout", heldout)):
            expected = torch.zeros(2, dtype=torch.float64)
            for p_ids in split.values():
                j_map, _ = jacobian_lens.prompt_jacobians(
                    model, family, p_ids, dim_batch=4, skip_first=0,
                    adapter_manager=manager, adapter_id="qa", adapter_scale=0.75, adapter_rank_slice=[0, 1],
                )
                sel = j_map[0].double()[[0, 4, 9]] * torch.tensor([1.0, 0.5, 2.0]).sqrt()[:, None]
                expected += (directions @ sel.T).square().sum(1) / len(split)
            for idx in range(2):
                assert report[split_name]["mean_squared_response"][idx] == pytest.approx(
                    float(expected[idx]), rel=2e-5, abs=1e-12
                )

        # Externally installed hooks without adapter_manager must not claim base_fixed
        # and must carry null state/artifact fingerprints (keeping base_fingerprint).
        with manager.applied(model, "qa", 0.75):
            ext_report = jacobian_sensitivity.evaluate_sensitivity(
                model, family, calibration, heldout, directions[:1],
                layer=0, output_indices=[0, 1], dim_batch=2, skip_first=0,
            )
        assert ext_report["external_hooks_present"] is True
        assert ext_report["lens_basis"] == "external_hooks_unverified"
        assert ext_report["base_fingerprint"] == sm_identity["base_fingerprint"]
        assert ext_report["fingerprint"] is None
        assert ext_report["artifact_fingerprint"] is None
        json.dumps(ext_report, allow_nan=False)
        base_sm_id = jacobian_lens.model_state_identity(
            model, family, source_layers=[0], estimator_mode=jacobian_lens.ESTIMATOR_SECOND_MOMENT,
        )
        for allow_cross in (False, True):
            with pytest.raises(ValueError, match="unverified"):
                jacobian_lens.verify_lens_binding(ext_report, base_sm_id, allow_cross_basis=allow_cross)
            with pytest.raises(ValueError, match="unverified"):
                jacobian_lens.verify_lens_binding(ext_report, sm_identity, allow_cross_basis=allow_cross)
        assert_no_hooks(model)
    finally:
        manager.clear()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("mode", ["full_exact", "selected_cotangent", "second_moment"])
@pytest.mark.parametrize("failure", [None, "forward", "mid_backward"])
def test_zero_grads_zero_hooks_and_unchanged_tensors_on_normal_and_error_paths(
    tmp_path, monkeypatch, family, mode, failure
):
    model = build_tiny_model(family, num_layers=3, seed=707)
    _, blocks = jacobian_lens.decoder_stack(model, family)
    root = make_multilayer_lora(tmp_path, family, model, name=f"lora-err-{family}-{mode}-{failure}", rank=2, seed=31)
    manager = AdapterManager()
    manager.load(model, family, str(root), device="cpu", adapter_id="qa")

    first_param = next(model.parameters())
    first_param.grad = torch.full_like(first_param, 0.375)
    sentinel_grad = first_param.grad
    before_state = {k: v.clone() for k, v in model.state_dict().items()}
    before_pairs = {k: (a.clone(), b.clone()) for k, (a, b, _) in manager._get("qa").pairs.items()}
    ids = torch.tensor([[4, 5, 6, 7]], dtype=torch.int64)
    cotangents = torch.eye(32)[:4]

    real_grad = torch.autograd.grad
    call_count = {"n": 0}

    def fail_forward(*args, **kwargs):
        raise RuntimeError("injected forward failure")

    def fail_mid_backward(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] >= 2:
            raise RuntimeError("injected mid-backward failure")
        return real_grad(*args, **kwargs)

    try:
        with monkeypatch.context() as patch:
            if failure == "forward":
                patch.setattr(blocks[-1], "forward", fail_forward)
            elif failure == "mid_backward":
                patch.setattr(torch.autograd, "grad", fail_mid_backward)

            def invoke():
                if mode == "full_exact":
                    return jacobian_lens.prompt_jacobians(
                        model, family, ids, dim_batch=8, skip_first=0,
                        adapter_manager=manager, adapter_id="qa", adapter_scale=0.7,
                    )
                if mode == "selected_cotangent":
                    return jacobian_lens.prompt_cotangent_jacobians(
                        model, family, ids, cotangents, dim_batch=2, skip_first=0,
                        adapter_manager=manager, adapter_id="qa", adapter_scale=0.7,
                    )
                return jacobian_sensitivity.evaluate_sensitivity(
                    model, family, {"a": ids}, {"b": torch.tensor([[7, 6, 5, 4]], dtype=torch.int64)},
                    torch.eye(32)[:1].double(), layer=0, output_indices=[0, 1, 2, 3],
                    dim_batch=2, skip_first=0,
                    adapter_manager=manager, adapter_id="qa", adapter_scale=0.7,
                )

            if failure:
                expected_msg = "injected forward failure" if failure == "forward" else "injected mid-backward failure"
                with pytest.raises(RuntimeError, match=expected_msg):
                    invoke()
            else:
                invoke()

        assert_no_hooks(model)
        lease = ModelLease(model)
        lease.acquire()
        lease.release()
        assert first_param.grad is sentinel_grad
        torch.testing.assert_close(sentinel_grad, torch.full_like(sentinel_grad, 0.375), rtol=0.0, atol=0.0)
        assert all(p.grad is None for p in list(model.parameters())[1:])
        assert all(not p.requires_grad for p in model.parameters())
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, before_state[name], rtol=0.0, atol=0.0)
        for name, (a, b, _) in manager._get("qa").pairs.items():
            assert not a.requires_grad and not b.requires_grad
            assert a.grad is None and b.grad is None
            torch.testing.assert_close(a, before_pairs[name][0], rtol=0.0, atol=0.0)
            torch.testing.assert_close(b, before_pairs[name][1], rtol=0.0, atol=0.0)
    finally:
        manager.clear()


def test_preflight_rejects_trainable_adapter_tensors_before_hooks(tmp_path):
    model = build_tiny_model("qwen2", num_layers=2, seed=808)
    root = make_multilayer_lora(tmp_path, "qwen2", model, name="lora-grad")
    manager = AdapterManager()
    ids = torch.tensor([[4, 5, 6, 7]], dtype=torch.int64)
    try:
        manager.load(model, "qwen2", str(root), device="cpu", adapter_id="qa")
        first_a = next(iter(manager._get("qa").pairs.values()))[0]
        first_a.requires_grad_(True)
        with pytest.raises(ValueError, match="must not require gradients"):
            jacobian_lens.prompt_jacobians(
                model, "qwen2", ids, dim_batch=4, skip_first=0,
                adapter_manager=manager, adapter_id="qa", adapter_scale=1.0,
            )
        assert_no_hooks(model)
    finally:
        manager.clear()


def test_composite_fingerprint_uniqueness_tamper_rejection_and_cross_basis_policy(tmp_path):
    model = build_tiny_model("qwen3", num_layers=2, seed=909)
    other_model = build_tiny_model("qwen3", num_layers=2, seed=910)
    root_a1 = make_multilayer_lora(tmp_path, "qwen3", model, name="lora-a1", rank=2, seed=1)
    root_a2 = make_multilayer_lora(tmp_path, "qwen3", model, name="lora-a2", rank=2, seed=2)
    ids = torch.tensor([[4, 5, 6, 7]], dtype=torch.int64)
    ids_other = torch.tensor([[7, 6, 5, 4]], dtype=torch.int64)

    manager = AdapterManager()
    try:
        manager.load(model, "qwen3", str(root_a1), device="cpu", adapter_id="qa")
        manager.load(model, "qwen3", str(root_a2), device="cpu", adapter_id="qb")

        base_id = jacobian_lens.model_state_identity(model, "qwen3")
        assert base_id["fingerprint"] == jacobian_lens.model_fingerprint(model, "qwen3")
        assert base_id["lens_basis"] == "base_fixed"

        qa_10 = jacobian_lens.model_state_identity(model, "qwen3", adapter_manager=manager, adapter_id="qa", adapter_scale=1.0)
        qa_05 = jacobian_lens.model_state_identity(model, "qwen3", adapter_manager=manager, adapter_id="qa", adapter_scale=0.5)
        qa_neg = jacobian_lens.model_state_identity(model, "qwen3", adapter_manager=manager, adapter_id="qa", adapter_scale=-1.0)
        qa_zero = jacobian_lens.model_state_identity(model, "qwen3", adapter_manager=manager, adapter_id="qa", adapter_scale=0.0)
        qa_s01 = jacobian_lens.model_state_identity(
            model, "qwen3", adapter_manager=manager, adapter_id="qa", adapter_scale=1.0, adapter_rank_slice=[0, 1]
        )
        qa_s12 = jacobian_lens.model_state_identity(
            model, "qwen3", adapter_manager=manager, adapter_id="qa", adapter_scale=1.0, adapter_rank_slice=[1, 2]
        )
        qb_10 = jacobian_lens.model_state_identity(model, "qwen3", adapter_manager=manager, adapter_id="qb", adapter_scale=1.0)
        other_base = jacobian_lens.model_state_identity(other_model, "qwen3")

        fps = [x["fingerprint"] for x in (base_id, qa_10, qa_05, qa_neg, qa_zero, qa_s01, qa_s12, qb_10, other_base)]
        assert len(set(fps)) == len(fps)

        # Reloading different weights under the SAME adapter_id must produce a different weights_hash & fingerprint.
        manager.unload("qa")
        manager.load(model, "qwen3", str(root_a2), device="cpu", adapter_id="qa")
        qa_reloaded_diff_weights = jacobian_lens.model_state_identity(
            model, "qwen3", adapter_manager=manager, adapter_id="qa", adapter_scale=1.0
        )
        assert qa_reloaded_diff_weights["adapter_weights_hash"] != qa_10["adapter_weights_hash"]
        assert qa_reloaded_diff_weights["fingerprint"] != qa_10["fingerprint"]

        # Restore original qa weights and fit an adapted lens + a base lens.
        manager.unload("qa")
        manager.load(model, "qwen3", str(root_a1), device="cpu", adapter_id="qa")

        j_adapt, v = jacobian_lens.prompt_jacobians(
            model, "qwen3", ids, dim_batch=8, skip_first=0,
            adapter_manager=manager, adapter_id="qa", adapter_scale=1.0, adapter_rank_slice=[0, 1],
        )
        fit1 = jacobian_lens.LensFit(
            qa_s01["fingerprint"], "qwen3", 2, 32, skip_first=0, max_tokens=64,
            base_fingerprint=qa_s01["base_fingerprint"], adapter_id="qa",
            adapter_weights_hash=qa_s01["adapter_weights_hash"], adapter_scale=1.0,
            adapter_rank_slice=[0, 1],
        )
        fit1.add(j_adapt, v, token_ids=ids)
        lens1 = fit1.lens()

        # Different prompt set changes prompt_set_hash and artifact_fingerprint while keeping state fingerprint.
        j_adapt2, v2 = jacobian_lens.prompt_jacobians(
            model, "qwen3", ids_other, dim_batch=8, skip_first=0,
            adapter_manager=manager, adapter_id="qa", adapter_scale=1.0, adapter_rank_slice=[0, 1],
        )
        fit2 = jacobian_lens.LensFit(
            qa_s01["fingerprint"], "qwen3", 2, 32, skip_first=0, max_tokens=64,
            base_fingerprint=qa_s01["base_fingerprint"], adapter_id="qa",
            adapter_weights_hash=qa_s01["adapter_weights_hash"], adapter_scale=1.0,
            adapter_rank_slice=[0, 1],
        )
        fit2.add(j_adapt2, v2, token_ids=ids_other)
        lens2 = fit2.lens()
        assert lens1.fingerprint == lens2.fingerprint
        assert lens1.prompt_set_hash != lens2.prompt_set_hash
        assert lens1.artifact_fingerprint != lens2.artifact_fingerprint

        # Save, reload, and verify every tampered header field is rejected.
        saved = tmp_path / "adapted.safetensors"
        lens1.save(saved)
        reloaded = jacobian_lens.JacobianLens.load(saved)
        assert reloaded.artifact_fingerprint == lens1.artifact_fingerprint
        assert reloaded.adapter_rank_slice == [0, 1]
        assert jacobian_lens.verify_lens_binding(reloaded, qa_s01)["basis_match"] == "exact"

        with safe_open(str(saved), framework="pt", device="cpu") as f:
            header = f.metadata()
        for key, bad_val in (
            ("adapter_id", "qb"),
            ("adapter_weights_hash", "0" * 64),
            ("adapter_scale", "0.5"),
            ("adapter_scale_hex", "0" * 16),
            ("adapter_rank_slice", "[1, 2]"),
            ("lens_basis", "base_fixed"),
            ("base_fingerprint", other_base["base_fingerprint"]),
            ("fingerprint", base_id["fingerprint"]),
            ("artifact_fingerprint", "f" * 64),
            ("prompt_set_hash", "a" * 64),
            ("estimator_mode", "selected_cotangent"),
            ("site", "mlp_out"),
        ):
            tampered = tmp_path / f"tampered-{key}.safetensors"
            save_file({"layer.0": lens1.matrices[0].contiguous()}, str(tampered), metadata={**header, key: bad_val})
            with pytest.raises(ValueError):
                jacobian_lens.JacobianLens.load(tampered)

        # Stripping artifact_fingerprint on an adapted lens must also fail.
        stripped_meta = {k: v for k, v in header.items() if k != "artifact_fingerprint"}
        stripped = tmp_path / "stripped.safetensors"
        save_file({"layer.0": lens1.matrices[0].contiguous()}, str(stripped), metadata=stripped_meta)
        with pytest.raises(ValueError):
            jacobian_lens.JacobianLens.load(stripped)

        # Binding checks: silent reuse refused; explicit cross-basis labeled on same base only.
        for mismatched in (base_id, qa_10, qa_05, qa_s12, qb_10, qa_reloaded_diff_weights):
            with pytest.raises(ValueError, match="mismatch"):
                jacobian_lens.verify_lens_binding(reloaded, mismatched, allow_cross_basis=False)
            cb = jacobian_lens.verify_lens_binding(reloaded, mismatched, allow_cross_basis=True)
            assert cb["basis_match"] == "cross_basis"
            assert cb["cross_basis"] is True
            assert "Cross-basis projection" in cb["warning"]

        # Different base model must ALWAYS be rejected, even with allow_cross_basis=True.
        with pytest.raises(ValueError, match="base_fingerprint"):
            jacobian_lens.verify_lens_binding(reloaded, other_base, allow_cross_basis=True)
    finally:
        manager.clear()


@pytest.mark.parametrize("family", ["gpt2", "qwen2_5_vl"])
def test_runtime_app_jlens_app_lens_and_cli_adapter_roundtrip(tmp_path, model_factory, tokenizer, family):
    source = model_factory(family)
    checkpoint = tmp_path / f"ckpt-{family}"
    source.save_pretrained(checkpoint, safe_serialization=True)
    tokenizer.save_pretrained(checkpoint)
    adapter_root = make_multilayer_lora(tmp_path, family, source, name=f"lora-app-{family}", rank=2, seed=42)

    lens_dir = tmp_path / f"lenses-{family}"
    runtime = LocalModelRuntime(max_model_bytes=16 * 1024**2)
    state = AppState(
        runtime=runtime,
        export_root=tmp_path / f"exports-{family}",
        download_root=tmp_path / f"downloads-{family}",
        lens_root=lens_dir,
        max_model_bytes=16 * 1024**2,
    )
    fitting_text = " ".join(f"token_{7 + (i % 40)}" for i in range(20))
    try:
        state.post("load", {"path": str(checkpoint), "device": "cpu", "mode": "capture"})

        # 1. Fit and save base-fixed lens.
        started_base = app_jlens.start(state, {"source": "text", "text": fitting_text, "max_prompts": 1, "dim_batch": 8})
        done_base = app_jlens.step(state, {"fit_id": started_base["fit"]["fit_id"]})
        assert done_base["lens"]["lens_basis"] == "base_fixed"
        assert done_base["lens"]["prompt_set_hash"] is not None
        base_fp = done_base["fingerprint"]

        # 2. Load and activate adapter at scale=0.7.
        runtime.load_adapter(str(adapter_root), adapter_id="qa")
        runtime.activate_adapter("qa", scale=0.7)
        st_adapted = app_jlens.status(state)
        assert st_adapted["lens_basis"] == "adapted"
        assert st_adapted["adapter_id"] == "qa"
        assert st_adapted["adapter_scale"] == 0.7
        assert st_adapted["fingerprint"] != base_fp
        assert st_adapted["base_fingerprint"] == base_fp
        assert st_adapted["lens"] is None
        assert st_adapted["base_lens_available"] is True

        # 3. Importing external reference lens while adapter is active must be rejected.
        with pytest.raises(ValueError, match="deactivate the LoRA adapter"):
            app_jlens.import_file(state, {"path": str(tmp_path / "nonexistent.pt")})

        # 4. Run adapted capture: default Jacobian readout refuses base-fixed lens; explicit cross-basis succeeds & labels.
        run_adapt = state.post("run", {"prompt": "hello world test", "settings": {"max_new_tokens": 1}})
        with pytest.raises(ValueError, match="base weights"):
            app_lens.lens_readout(state, {"capture_id": run_adapt["capture_id"], "method": "jacobian"})
        cross = app_lens.lens_readout(state, {
            "capture_id": run_adapt["capture_id"], "method": "jacobian", "top_k": 3, "allow_cross_basis": True,
        })
        assert cross["cross_basis"] is True
        assert cross["basis_binding"]["basis_match"] == "cross_basis"
        assert cross["fit"]["lens_basis"] == "base_fixed"
        assert "CROSS-BASIS PROJECTION" in cross["scope"]
        assert cross["consistency"]["matches"] is True

        # 5. Mid-fit adapter scale switch invalidates the in-progress fit.
        mid = app_jlens.start(state, {"source": "text", "text": fitting_text, "max_prompts": 1, "dim_batch": 8})
        runtime.activate_adapter("qa", scale=0.3)
        with pytest.raises(ValueError, match="no longer active"):
            app_jlens.step(state, {"fit_id": mid["fit"]["fit_id"]})
        runtime.activate_adapter("qa", scale=0.7)

        # 6. Fit adapter-scoped lens for ("qa", scale=0.7) and verify exact readout on a fresh capture.
        started_ad = app_jlens.start(state, {"source": "text", "text": fitting_text, "max_prompts": 1, "dim_batch": 8})
        done_ad = app_jlens.step(state, {"fit_id": started_ad["fit"]["fit_id"]})
        assert done_ad["lens"] is not None
        assert done_ad["lens"]["lens_basis"] == "adapted"
        assert done_ad["lens"]["adapter_id"] == "qa"
        assert done_ad["lens"]["adapter_scale"] == 0.7
        assert done_ad["lens"]["prompt_set_hash"] is not None
        adapted_fp = done_ad["fingerprint"]

        run_adapt_exact = state.post("run", {"prompt": "hello world test", "settings": {"max_new_tokens": 1}})
        exact = app_lens.lens_readout(state, {
            "capture_id": run_adapt_exact["capture_id"], "method": "jacobian", "top_k": 3,
        })
        assert exact["cross_basis"] is False
        assert exact["basis_binding"]["basis_match"] == "exact"
        assert exact["fit"]["fingerprint"] == adapted_fp
        assert exact["fit"]["lens_basis"] == "adapted"
        assert "Adapter-scoped Jacobian lens" in exact["scope"]
        assert exact["consistency"]["matches"] is True

        # 7. Scale change refuses silent reuse of the 0.7 lens.
        runtime.activate_adapter("qa", scale=0.3)
        run_03 = state.post("run", {"prompt": "hello world test", "settings": {"max_new_tokens": 1}})
        with pytest.raises(ValueError, match="No adapter-scoped Jacobian lens"):
            app_lens.lens_readout(state, {"capture_id": run_03["capture_id"], "method": "jacobian"})

        # 8. Fresh JacobianSession reloads both base and adapted lenses cleanly without collision.
        fresh = app_jlens.JacobianSession(lens_dir)
        runtime.activate_adapter(None)
        fresh.sync(runtime.jacobian_identity())
        assert fresh.lens is not None and fresh.lens.lens_basis == "base_fixed"
        runtime.activate_adapter("qa", scale=0.7)
        fresh.sync(runtime.jacobian_identity())
        assert fresh.lens is not None and fresh.lens.lens_basis == "adapted" and fresh.lens.fingerprint == adapted_fp
        assert_no_hooks(runtime.model)
    finally:
        runtime.unload()

    # 9. CLI adapter-scoped fit with --adapter, --adapter-scale, --adapter-rank-slice.
    corpus_file = tmp_path / f"corpus-{family}.txt"
    corpus_file.write_text(fitting_text, encoding="utf-8")
    report_file = tmp_path / f"cli-report-{family}.json"
    code = jlens_cli.main([
        "--checkpoint", str(checkpoint),
        "--device", "cpu",
        "--prompts", "1",
        "--text-file", str(corpus_file),
        "--dim-batch", "8",
        "--lens-dir", str(lens_dir),
        "--adapter", str(adapter_root),
        "--adapter-id", "cli-qa",
        "--adapter-scale", "0.6",
        "--adapter-rank-slice", "0:1",
        "--skip-compare",
        "--report", str(report_file),
    ])
    assert code == 0
    cli_report = json.loads(report_file.read_text(encoding="utf-8"))
    assert cli_report["lens_basis"] == "adapted"
    assert cli_report["adapter_id"] == "cli-qa"
    assert cli_report["adapter_scale"] == 0.6
    assert cli_report["adapter_rank_slice"] == [0, 1]
    assert cli_report["fit"]["lens_basis"] == "adapted"
    assert cli_report["fit"]["prompt_set_hash"] is not None
    loaded_cli = jacobian_lens.JacobianLens.load(cli_report["fit"]["saved_to"])
    assert loaded_cli.adapter_id == "cli-qa"
    assert loaded_cli.adapter_scale == 0.6
    assert loaded_cli.adapter_rank_slice == [0, 1]


def test_adapter_id_rejects_preinstalled_hooks_preventing_double_apply(tmp_path):
    """Fix 1 regression: passing adapter_id while hooks are already installed must fail before applying."""
    model = build_tiny_model("qwen2", num_layers=3, seed=1101)
    root = make_multilayer_lora(tmp_path, "qwen2", model, name="lora-double", rank=2, seed=55)
    manager = AdapterManager()
    ids = torch.tensor([[4, 5, 6, 7, 8]], dtype=torch.int64)
    cotangents = torch.eye(32)[:3]
    calibration = {"c1": torch.tensor([[4, 5, 6, 7]]), "c2": torch.tensor([[5, 6, 7, 8]])}
    heldout = {"h1": torch.tensor([[6, 7, 8, 9]]), "h2": torch.tensor([[7, 8, 9, 4]])}
    directions = torch.eye(32)[:2].double()
    try:
        manager.load(model, "qwen2", str(root), device="cpu", adapter_id="qa")
        # 1. Nested inside AdapterManager.applied(...) — must refuse even at scale=0.0.
        with manager.applied(model, "qa", 1.0):
            for scale in (1.0, 0.0):
                with pytest.raises(ValueError, match="forward hooks are already installed"):
                    jacobian_lens.prompt_jacobians(
                        model, "qwen2", ids, dim_batch=4, skip_first=1,
                        adapter_manager=manager, adapter_id="qa", adapter_scale=scale,
                    )
                with pytest.raises(ValueError, match="forward hooks are already installed"):
                    jacobian_lens.prompt_cotangent_jacobians(
                        model, "qwen2", ids, cotangents, dim_batch=2, skip_first=1,
                        adapter_manager=manager, adapter_id="qa", adapter_scale=scale,
                    )
                with pytest.raises(ValueError, match="forward hooks are already installed"):
                    jacobian_sensitivity.evaluate_sensitivity(
                        model, "qwen2", calibration, heldout, directions,
                        layer=0, output_indices=[0, 1], dim_batch=2, skip_first=0,
                        adapter_manager=manager, adapter_id="qa", adapter_scale=scale,
                    )
        assert_no_hooks(model)

        # 2. Arbitrary foreign forward hook on a decoder block must also be rejected.
        _, blocks = jacobian_lens.decoder_stack(model, "qwen2")
        handle = blocks[0].register_forward_hook(lambda _m, _i, o: o)
        try:
            with pytest.raises(ValueError, match="forward hooks are already installed"):
                jacobian_lens.prompt_jacobians(
                    model, "qwen2", ids, dim_batch=4, skip_first=1,
                    adapter_manager=manager, adapter_id="qa", adapter_scale=1.0,
                )
            with pytest.raises(ValueError, match="forward hooks are already installed"):
                jacobian_lens.prompt_cotangent_jacobians(
                    model, "qwen2", ids, cotangents, dim_batch=2, skip_first=1,
                    adapter_manager=manager, adapter_id="qa", adapter_scale=1.0,
                )
            with pytest.raises(ValueError, match="forward hooks are already installed"):
                jacobian_sensitivity.evaluate_sensitivity(
                    model, "qwen2", calibration, heldout, directions,
                    layer=0, output_indices=[0, 1], dim_batch=2, skip_first=0,
                    adapter_manager=manager, adapter_id="qa", adapter_scale=1.0,
                )
        finally:
            handle.remove()
        assert_no_hooks(model)
    finally:
        manager.clear()


def test_external_hooks_unverified_has_null_fingerprints_and_always_fails_binding(tmp_path):
    """Fix 2 regression: external_hooks_unverified reports carry null state/artifact fingerprints and never bind."""
    model = build_tiny_model("llama", num_layers=3, seed=1102)
    root = make_multilayer_lora(tmp_path, "llama", model, name="lora-ext", rank=2, seed=66)
    manager = AdapterManager()
    calibration = {"c1": torch.tensor([[4, 5, 6, 7]]), "c2": torch.tensor([[5, 6, 7, 8]])}
    heldout = {"h1": torch.tensor([[6, 7, 8, 9]]), "h2": torch.tensor([[7, 8, 9, 4]])}
    directions = torch.eye(32)[:1].double()
    try:
        manager.load(model, "llama", str(root), device="cpu", adapter_id="qa")
        clean_base = jacobian_sensitivity.evaluate_sensitivity(
            model, "llama", calibration, heldout, directions,
            layer=0, output_indices=[0, 1], dim_batch=2, skip_first=0,
        )
        with manager.applied(model, "qa", 1.0):
            ext = jacobian_sensitivity.evaluate_sensitivity(
                model, "llama", calibration, heldout, directions,
                layer=0, output_indices=[0, 1], dim_batch=2, skip_first=0,
            )
        assert clean_base["lens_basis"] == "base_fixed"
        assert clean_base["fingerprint"] is not None
        assert clean_base["artifact_fingerprint"] is not None

        assert ext["lens_basis"] == "external_hooks_unverified"
        assert ext["external_hooks_present"] is True
        assert ext["base_fingerprint"] == clean_base["base_fingerprint"]
        assert ext["fingerprint"] is None
        assert ext["artifact_fingerprint"] is None
        assert json.loads(json.dumps(ext, allow_nan=False))["fingerprint"] is None
        assert json.loads(json.dumps(ext, allow_nan=False))["artifact_fingerprint"] is None

        base_id = jacobian_lens.model_state_identity(
            model, "llama", source_layers=[0], estimator_mode=jacobian_lens.ESTIMATOR_SECOND_MOMENT,
        )
        adapted_id = jacobian_lens.model_state_identity(
            model, "llama", adapter_manager=manager, adapter_id="qa", adapter_scale=1.0,
            source_layers=[0], estimator_mode=jacobian_lens.ESTIMATOR_SECOND_MOMENT,
        )
        for target_id in (base_id, adapted_id):
            for allow_cross in (False, True):
                with pytest.raises(ValueError, match="unverified"):
                    jacobian_lens.verify_lens_binding(ext, target_id, allow_cross_basis=allow_cross)

        # Even a tampered report that injects a non-null fingerprint alongside external_hooks_unverified must fail.
        forged = {**ext, "fingerprint": clean_base["fingerprint"], "artifact_fingerprint": clean_base["artifact_fingerprint"]}
        with pytest.raises(ValueError, match="unverified"):
            jacobian_lens.verify_lens_binding(forged, base_id, allow_cross_basis=True)
        assert_no_hooks(model)
    finally:
        manager.clear()


def test_second_moment_artifact_fingerprint_covers_splits_directions_outputs_and_weights(tmp_path):
    """Fix 3 regression: second_moment artifact_fingerprint reflects split membership, directions, outputs and weights."""
    model = build_tiny_model("gpt2", num_layers=3, seed=1103)
    root = make_multilayer_lora(tmp_path, "gpt2", model, name="lora-sm", rank=2, seed=77)
    manager = AdapterManager()
    cal = {"c1": torch.tensor([[4, 5, 6, 7]]), "c2": torch.tensor([[5, 6, 7, 8]])}
    held = {"h1": torch.tensor([[6, 7, 8, 9]]), "h2": torch.tensor([[7, 8, 9, 4]])}
    dirs = torch.stack([torch.eye(32)[0], torch.eye(32)[1]]).double()
    try:
        manager.load(model, "gpt2", str(root), device="cpu", adapter_id="qa")
        common = dict(
            layer=0, output_indices=[0, 4, 9], output_weights=[1.0, 0.5, 2.0],
            dim_batch=2, skip_first=0, adapter_manager=manager, adapter_id="qa", adapter_scale=0.8,
        )
        base_rep = jacobian_sensitivity.evaluate_sensitivity(model, "gpt2", cal, held, dirs, **common)
        repeat_rep = jacobian_sensitivity.evaluate_sensitivity(model, "gpt2", cal, held, dirs, **common)
        assert repeat_rep["artifact_fingerprint"] == base_rep["artifact_fingerprint"]
        assert repeat_rep["second_moment_spec_hash"] == base_rep["second_moment_spec_hash"]

        # 1. Swapping calibration and heldout splits changes prompt_set_hash and artifact_fingerprint.
        swapped_rep = jacobian_sensitivity.evaluate_sensitivity(model, "gpt2", held, cal, dirs, **common)
        assert swapped_rep["fingerprint"] == base_rep["fingerprint"]
        assert swapped_rep["prompt_set_hash"] != base_rep["prompt_set_hash"]
        assert swapped_rep["second_moment_spec_hash"] != base_rep["second_moment_spec_hash"]
        assert swapped_rep["artifact_fingerprint"] != base_rep["artifact_fingerprint"]

        # 2. Moving one prompt across splits changes artifact_fingerprint.
        rebalanced_rep = jacobian_sensitivity.evaluate_sensitivity(
            model, "gpt2", {"c1": cal["c1"]}, {"c2": cal["c2"], **held}, dirs, **common,
        )
        assert rebalanced_rep["artifact_fingerprint"] != base_rep["artifact_fingerprint"]

        # 3. Changing output_indices changes artifact_fingerprint.
        diff_idx_rep = jacobian_sensitivity.evaluate_sensitivity(
            model, "gpt2", cal, held, dirs, **{**common, "output_indices": [0, 4, 10]},
        )
        assert diff_idx_rep["fingerprint"] == base_rep["fingerprint"]
        assert diff_idx_rep["artifact_fingerprint"] != base_rep["artifact_fingerprint"]

        # 4. Changing output_weights changes artifact_fingerprint.
        diff_ow_rep = jacobian_sensitivity.evaluate_sensitivity(
            model, "gpt2", cal, held, dirs, **{**common, "output_weights": [1.0, 0.5, 3.0]},
        )
        assert diff_ow_rep["fingerprint"] == base_rep["fingerprint"]
        assert diff_ow_rep["artifact_fingerprint"] != base_rep["artifact_fingerprint"]

        # 5. Changing directions changes artifact_fingerprint.
        diff_dir_rep = jacobian_sensitivity.evaluate_sensitivity(
            model, "gpt2", cal, held, torch.stack([torch.eye(32)[0], torch.eye(32)[2]]).double(), **common,
        )
        assert diff_dir_rep["fingerprint"] == base_rep["fingerprint"]
        assert diff_dir_rep["artifact_fingerprint"] != base_rep["artifact_fingerprint"]

        # 6. Changing prompt weights changes artifact_fingerprint.
        diff_pw_rep = jacobian_sensitivity.evaluate_sensitivity(
            model, "gpt2", cal, held, dirs,
            prompt_weights={"c1": 3.0, "c2": 1.0, "h1": 1.0, "h2": 1.0}, **common,
        )
        assert diff_pw_rep["artifact_fingerprint"] != base_rep["artifact_fingerprint"]

        # All 7 distinct specs must yield 7 distinct artifact_fingerprints.
        all_art_fps = [
            base_rep["artifact_fingerprint"], swapped_rep["artifact_fingerprint"],
            rebalanced_rep["artifact_fingerprint"], diff_idx_rep["artifact_fingerprint"],
            diff_ow_rep["artifact_fingerprint"], diff_dir_rep["artifact_fingerprint"],
            diff_pw_rep["artifact_fingerprint"],
        ]
        assert len(set(all_art_fps)) == len(all_art_fps)

        # 7. full_exact and selected_cotangent artifact_composite_fingerprint hashes remain unchanged and reject spec hash.
        base_fp = jacobian_lens.model_fingerprint(model, "gpt2")
        p_hash = jacobian_lens.prompt_set_digest([cal["c1"]], skip_first=0, max_tokens=64)
        expected_full_payload = {
            "version": jacobian_lens.COMPOSITE_VERSION,
            "kind": "artifact",
            "state_fingerprint": base_fp,
            "base_fingerprint": base_fp,
            "family": "gpt2",
            "layer_count": 3,
            "width": 32,
            "lens_basis": "base_fixed",
            "adapter_id": None,
            "adapter_weights_hash": None,
            "adapter_scale_hex": None,
            "adapter_rank_slice": None,
            "site": "block_output",
            "source_layers": [0, 1],
            "prompt_set_hash": p_hash,
            "estimator_mode": "full_exact",
            "cotangent_basis_hash": None,
        }
        import hashlib
        expected_full_art = hashlib.sha256(
            json.dumps(expected_full_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        actual_full_art = jacobian_lens.artifact_composite_fingerprint(
            state_fingerprint=base_fp, base_fingerprint=base_fp, family="gpt2",
            layer_count=3, width=32, prompt_set_hash=p_hash, estimator_mode="full_exact",
        )
        assert actual_full_art == expected_full_art
        with pytest.raises(ValueError, match="second_moment_spec_hash"):
            jacobian_lens.artifact_composite_fingerprint(
                state_fingerprint=base_fp, base_fingerprint=base_fp, family="gpt2",
                layer_count=3, width=32, prompt_set_hash=p_hash, estimator_mode="full_exact",
                second_moment_spec_hash=base_rep["second_moment_spec_hash"],
            )
        assert_no_hooks(model)
    finally:
        manager.clear()
