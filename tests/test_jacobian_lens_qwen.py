"""Offline tiny-model tests for Qwen2, Qwen3 and Qwen2.5-VL text-decoder Jacobian lenses (Task #15)."""
import hashlib
import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from conftest import FAMILIES, assert_no_hooks
from looking_glass import app_jlens, app_lens, jacobian_lens, jacobian_sensitivity
from looking_glass.app import AppState
from looking_glass.app_adapters import AdapterManager
from looking_glass.app_runtime import LocalModelRuntime
from looking_glass.model_ownership import ModelLease
from looking_glass.qwen_trace import QWEN_FAMILIES, decoder_layout
from test_adapter_lifecycle import target as adapter_target


def build_tiny_model(family, *, num_layers=3, seed=321):
    import transformers as hf

    common = dict(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=num_layers, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=64, attention_dropout=0.0,
        bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    if family == "gpt2":
        config = hf.GPT2Config(
            vocab_size=64, n_positions=64, n_ctx=64, n_embd=32,
            n_layer=num_layers, n_head=4, bos_token_id=1, eos_token_id=2,
            pad_token_id=0, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
        )
        cls = hf.GPT2LMHeadModel
    elif family == "qwen2_5_vl":
        config = hf.Qwen2_5_VLConfig(
            text_config={**common, "rope_parameters": {
                "rope_type": "default", "rope_theta": 10000.0, "mrope_section": [1, 1, 2],
            }},
            vision_config=dict(
                depth=1, hidden_size=32, intermediate_size=64, num_heads=4,
                out_hidden_size=32, patch_size=2, temporal_patch_size=1,
                spatial_merge_size=2, window_size=8, fullatt_block_indexes=[0],
            ),
            image_token_id=60, video_token_id=61, vision_start_token_id=62,
            vision_end_token_id=63,
        )
        config.text_config._attn_implementation = "eager"
        cls = hf.Qwen2_5_VLForConditionalGeneration
    elif family == "qwen3_vl":
        config = hf.Qwen3VLConfig(
            text_config={**common, "head_dim": 8, "rope_scaling": {
                "rope_type": "default", "mrope_section": [1, 1, 2],
            }},
            vision_config=dict(
                depth=1, hidden_size=16, intermediate_size=32, num_heads=2,
                out_hidden_size=32, patch_size=4, temporal_patch_size=2,
                spatial_merge_size=2, deepstack_visual_indexes=[0],
            ),
            image_token_id=60, video_token_id=61, vision_start_token_id=62,
            vision_end_token_id=63,
        )
        config.text_config._attn_implementation = "eager"
        cls = hf.Qwen3VLForConditionalGeneration
    else:
        prefix = {"llama": "Llama", "qwen2": "Qwen2", "qwen3": "Qwen3"}[family]
        config = getattr(hf, prefix + "Config")(**common)
        cls = getattr(hf, prefix + "ForCausalLM")
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = cls(config).eval().requires_grad_(False)
    assert_no_hooks(model)
    return model


def uniform_injection_output(model, family, ids, source_layer, displacement, *, skip_first=0):
    """Evaluate sum_{p' in valid} h_last(p') after adding displacement/|valid| at source_layer."""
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
def test_decoder_stack_and_modality_support_labels(model_factory, family):
    model = model_factory(family)
    layout = decoder_layout(model, family)
    decoder, blocks = jacobian_lens.decoder_stack(model, family)

    assert jacobian_lens.FAMILIES == FAMILIES
    assert jacobian_lens.TEXT_DECODER_FAMILIES == FAMILIES
    assert jacobian_lens.VISUAL_TOKEN_FAMILIES == ()
    assert decoder is layout.decoder
    assert blocks is layout.blocks
    if family in ("qwen2_5_vl", "qwen3_vl"):
        assert decoder is model.model.language_model
        assert blocks is model.model.language_model.layers
    elif family == "gpt2":
        assert decoder is model.transformer
        assert blocks is model.transformer.h
    else:
        assert decoder is model.model
        assert blocks is model.model.layers

    support = jacobian_lens.modality_support(family)
    assert support["family"] == family
    assert support["modality_scope"] == "text_decoder_only"
    assert support["text_decoder_supported"] is True
    assert support["visual_tokens_supported"] is False
    assert support["decoder_path"] == layout.decoder_path
    assert support["block_prefix"] == layout.prefix
    if family in ("qwen2_5_vl", "qwen3_vl"):
        assert "model.model.language_model" in support["visual_note"]
        assert "visual-token" in support["visual_note"]

    with pytest.raises(ValueError):
        jacobian_lens.decoder_stack(model, "vit")
    wrong_family = "llama" if family != "llama" else "qwen2"
    with pytest.raises(TypeError):
        jacobian_lens.decoder_stack(model, wrong_family)
    assert_no_hooks(model)


def test_qwen2_5_vl_never_invokes_vision_encoder_during_jacobian_or_fingerprint(monkeypatch):
    model = build_tiny_model("qwen2_5_vl", num_layers=3)
    ids = torch.tensor([[4, 5, 6, 7]], dtype=torch.int64)

    def forbid_vision(*args, **kwargs):
        raise AssertionError("Qwen2.5-VL vision encoder must not run during text-decoder J-lens")

    monkeypatch.setattr(model.model.visual, "forward", forbid_vision)
    fp_before = jacobian_lens.model_fingerprint(model, "qwen2_5_vl")
    jacobians, valid = jacobian_lens.prompt_jacobians(model, "qwen2_5_vl", ids, dim_batch=4, skip_first=0)
    assert sorted(jacobians) == [0, 1]
    assert valid == 3

    # Vision weights are outside the text-decoder fingerprint; text-decoder weights are inside it.
    vision_param = max((p for p in model.model.visual.parameters() if p.ndim == 2), key=lambda p: p.numel())
    with torch.no_grad():
        vision_param.add_(0.25)
    assert jacobian_lens.model_fingerprint(model, "qwen2_5_vl") == fp_before

    text_param = max(
        (p for p in model.model.language_model.layers[0].parameters() if p.ndim == 2),
        key=lambda p: p.numel(),
    )
    with torch.no_grad():
        text_param.add_(0.25)
    assert jacobian_lens.model_fingerprint(model, "qwen2_5_vl") != fp_before
    assert_no_hooks(model)


@pytest.mark.parametrize("family", ["gpt2", "llama"])
def test_legacy_gpt2_and_llama_fingerprints_unchanged(model_factory, family):
    model = model_factory(family)
    blocks = model.transformer.h if family == "gpt2" else model.model.layers
    digest = hashlib.sha256(jacobian_lens.FORMAT.encode())
    unembedding = model.lm_head.weight
    digest.update(json.dumps([family, len(blocks), list(unembedding.shape)]).encode())
    chosen = [unembedding]
    for block in (blocks[0], blocks[-1]):
        largest = None
        for parameter in block.parameters():
            if parameter.ndim == 2 and (largest is None or parameter.numel() > largest.numel()):
                largest = parameter
        chosen.append(largest)
    for tensor in chosen:
        digest.update(tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes())
    assert jacobian_lens.model_fingerprint(model, family) == digest.hexdigest()


@pytest.mark.parametrize("family", FAMILIES)
def test_multilayer_layer_indexing_shape_determinism_and_dim_batch(family):
    model = build_tiny_model(family, num_layers=3)
    ids = torch.tensor([[4, 5, 6, 7, 8]], dtype=torch.int64)

    first, valid_first = jacobian_lens.prompt_jacobians(model, family, ids, dim_batch=8, skip_first=1)
    second, valid_second = jacobian_lens.prompt_jacobians(model, family, ids, dim_batch=8, skip_first=1)
    assert valid_first == valid_second == 3
    assert sorted(first) == [0, 1]
    for layer in (0, 1):
        assert first[layer].shape == (32, 32)
        assert first[layer].dtype == torch.float32
        assert first[layer].device.type == "cpu"
        assert bool(torch.isfinite(first[layer]).all())
        torch.testing.assert_close(first[layer], second[layer], rtol=0.0, atol=0.0)

    for dim_batch in (1, 3, 5, 32):
        batched, valid = jacobian_lens.prompt_jacobians(model, family, ids, dim_batch=dim_batch, skip_first=1)
        assert valid == 3
        for layer in (0, 1):
            torch.testing.assert_close(batched[layer], first[layer], rtol=1e-5, atol=1e-6)

    with torch.inference_mode():
        inf_ids = torch.tensor([[4, 5, 6, 7, 8]], dtype=torch.int64)
        from_inf, valid_inf = jacobian_lens.prompt_jacobians(model, family, inf_ids, dim_batch=5, skip_first=1)
    assert valid_inf == 3
    for layer in (0, 1):
        torch.testing.assert_close(from_inf[layer], first[layer], rtol=1e-5, atol=1e-6)
    assert_no_hooks(model)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("skip_first", [0, 1])
def test_selected_directional_derivatives_and_finite_differences(family, skip_first):
    model = build_tiny_model(family, num_layers=3, seed=404)
    ids = torch.tensor([[4, 5, 6, 7, 8]], dtype=torch.int64)
    jacobians, valid_count = jacobian_lens.prompt_jacobians(
        model, family, ids, dim_batch=5, skip_first=skip_first
    )
    assert valid_count == ids.shape[1] - 1 - skip_first

    gen = torch.Generator().manual_seed(77)
    directions = [torch.randn(32, generator=gen) for _ in range(3)]
    cotangents = [torch.randn(32, generator=gen) for _ in range(3)]
    eps = 1e-4

    for layer in (0, 1):
        dense = torch.autograd.functional.jacobian(
            lambda disp: uniform_injection_output(model, family, ids, layer, disp, skip_first=skip_first),
            torch.zeros(32),
        )
        torch.testing.assert_close(jacobians[layer], dense, rtol=2e-5, atol=1e-6)

        for dh, u in zip(directions, cotangents):
            # 1. Exact scalar directional derivative via autograd at eps=0.
            scalar_eps = torch.tensor(0.0, requires_grad=True)
            out = uniform_injection_output(model, family, ids, layer, scalar_eps * dh, skip_first=skip_first)
            exact_dir, = torch.autograd.grad((u * out).sum(), scalar_eps)

            # 2. Central finite difference for both full vector and selected output cotangent u.
            with torch.inference_mode():
                f_plus = uniform_injection_output(model, family, ids, layer, eps * dh, skip_first=skip_first)
                f_minus = uniform_injection_output(model, family, ids, layer, -eps * dh, skip_first=skip_first)
            fd_vec = (f_plus - f_minus) / (2.0 * eps)
            fd_dir = float((u * fd_vec).sum())

            pred_vec = jacobians[layer] @ dh
            pred_dir = float((u * pred_vec).sum())

            torch.testing.assert_close(pred_vec, fd_vec, rtol=2e-2, atol=2e-3)
            assert pred_dir == pytest.approx(float(exact_dir), rel=2e-5, abs=1e-6)
            assert pred_dir == pytest.approx(fd_dir, rel=2e-2, abs=2e-3)
    assert_no_hooks(model)


@pytest.mark.parametrize("family", QWEN_FAMILIES)
def test_qwen_jacobian_sensitivity_streaming_agreement(model_factory, family):
    model = model_factory(family)
    calibration = {"a": torch.tensor([[4, 5, 6]]), "b": torch.tensor([[5, 6, 4, 5]])}
    heldout = {"c": torch.tensor([[6, 4, 5]]), "d": torch.tensor([[7, 6, 5, 4, 3]])}
    vectors = torch.stack([torch.eye(32)[0], torch.eye(32)[3]]).double()
    report = jacobian_sensitivity.evaluate_sensitivity(
        model, family, calibration, heldout, vectors,
        output_indices=[0, 5, 11], output_weights=[1.0, 0.5, 2.0],
        dim_batch=2, skip_first=0,
    )
    assert report["family"] == family
    for split_name, split in (("calibration", calibration), ("heldout", heldout)):
        expected_energies = torch.zeros(2, dtype=torch.float64)
        for ids in split.values():
            j, _ = jacobian_lens.prompt_jacobians(model, family, ids, dim_batch=4, skip_first=0)
            selected = j[0].double()[[0, 5, 11]] * torch.tensor([1.0, 0.5, 2.0]).sqrt()[:, None]
            expected_energies += (vectors @ selected.T).square().sum(1) / len(split)
        for i in range(2):
            assert report[split_name]["mean_squared_response"][i] == pytest.approx(
                float(expected_energies[i]), rel=2e-5, abs=1e-12
            )
    assert_no_hooks(model)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("failure", [None, "forward", "backward"])
def test_hooks_gradients_and_base_adapter_tensors_preserved(model_factory, lora_factory, monkeypatch, family, failure):
    model = model_factory(family)
    _, blocks = jacobian_lens.decoder_stack(model, family)
    module_name, _, out_width = adapter_target(model, family)
    root, _, _ = lora_factory(
        name=f"adapter-{family}-{failure}",
        module=module_name,
        out_features=out_width,
        config={"fan_in_fan_out": family == "gpt2"},
    )
    manager = AdapterManager()
    manager.load(model, family, root, device="cpu", adapter_id="qa")

    first_param = next(model.parameters())
    first_param.grad = torch.full_like(first_param, 0.125)
    sentinel_grad = first_param.grad
    before_state = {name: value.clone() for name, value in model.state_dict().items()}
    before_pairs = {name: (a.clone(), b.clone()) for name, (a, b, _) in manager._get("qa").pairs.items()}
    ids = torch.tensor([[4, 5, 6, 7]], dtype=torch.int64)

    def fail(*args, **kwargs):
        raise RuntimeError("injected jacobian failure")

    try:
        with monkeypatch.context() as patch:
            if failure == "forward":
                patch.setattr(blocks[-1], "forward", fail)
            if failure == "backward":
                patch.setattr(torch.autograd, "grad", fail)
            with manager.applied(model, "qa", 0.7):
                if failure:
                    with pytest.raises(RuntimeError, match="injected jacobian failure"):
                        jacobian_lens.prompt_jacobians(model, family, ids, dim_batch=4, skip_first=0)
                else:
                    jacobians, valid = jacobian_lens.prompt_jacobians(model, family, ids, dim_batch=4, skip_first=0)
                    assert valid == 3
                    assert sorted(jacobians) == [0]
                    assert jacobians[0].shape == (32, 32)

        assert_no_hooks(model)
        lease = ModelLease(model)
        lease.acquire()
        lease.release()
        assert first_param.grad is sentinel_grad
        torch.testing.assert_close(sentinel_grad, torch.full_like(sentinel_grad, 0.125), rtol=0.0, atol=0.0)
        assert all(p.grad is None for p in list(model.parameters())[1:])
        assert all(not p.requires_grad for p in model.parameters())
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, before_state[name], rtol=0.0, atol=0.0)
        for name, (a, b, _) in manager._get("qa").pairs.items():
            assert a.grad is None and b.grad is None
            torch.testing.assert_close(a, before_pairs[name][0], rtol=0.0, atol=0.0)
            torch.testing.assert_close(b, before_pairs[name][1], rtol=0.0, atol=0.0)
    finally:
        manager.clear()


@pytest.mark.parametrize("family", QWEN_FAMILIES)
@pytest.mark.parametrize("case", [
    "training", "requires_grad", "float_ids", "bad_batch", "vocab_oob", "too_long", "too_short", "bad_dim_batch",
])
def test_preflight_rejects_invalid_inputs_without_installing_hooks(model_factory, family, case):
    model = model_factory(family)
    ids = torch.tensor([[4, 5, 6, 7]], dtype=torch.int64)
    kwargs = dict(dim_batch=4, skip_first=0)

    if case == "training":
        model.train()
    elif case == "requires_grad":
        next(model.parameters()).requires_grad_(True)
    elif case == "float_ids":
        ids = torch.tensor([[4.0, 5.0, 6.0]], dtype=torch.float32)
    elif case == "bad_batch":
        ids = torch.tensor([[4, 5, 6], [4, 5, 6]], dtype=torch.int64)
    elif case == "vocab_oob":
        ids = torch.tensor([[4, 5, 999]], dtype=torch.int64)
    elif case == "too_long":
        ids = torch.full((1, 65), 4, dtype=torch.int64)
    elif case == "too_short":
        ids = torch.tensor([[4]], dtype=torch.int64)
    elif case == "bad_dim_batch":
        kwargs["dim_batch"] = 0

    with pytest.raises(ValueError):
        jacobian_lens.prompt_jacobians(model, family, ids, **kwargs)
    assert_no_hooks(model)


@pytest.mark.parametrize("visual_token_id", [60, 61, 62, 63])
def test_qwen2_5_vl_rejects_visual_placeholder_tokens_before_hooks(model_factory, monkeypatch, visual_token_id):
    model = model_factory("qwen2_5_vl")

    def forbid_decoder(*args, **kwargs):
        raise AssertionError("preflight must reject visual placeholder tokens before running decoder")

    monkeypatch.setattr(model.model.language_model, "forward", forbid_decoder)
    ids = torch.tensor([[4, visual_token_id, 5, 6]], dtype=torch.int64)
    with pytest.raises(ValueError, match="placeholder tokens"):
        jacobian_lens.prompt_jacobians(model, "qwen2_5_vl", ids, dim_batch=2, skip_first=0)
    assert_no_hooks(model)


@pytest.mark.parametrize("visual_token_id", [60, 61, 62, 63])
@pytest.mark.parametrize("split", ["calibration", "heldout"])
def test_qwen2_5_vl_sensitivity_rejects_visual_placeholder_tokens_before_forward(
    model_factory, monkeypatch, visual_token_id, split
):
    model = model_factory("qwen2_5_vl")

    def forbid_decoder(*args, **kwargs):
        raise AssertionError("evaluate_sensitivity must reject visual placeholder tokens before any forward pass")

    monkeypatch.setattr(model.model.language_model, "forward", forbid_decoder)
    bad = torch.tensor([[4, visual_token_id, 5, 6]], dtype=torch.int64)
    calibration = {"cal": bad if split == "calibration" else torch.tensor([[4, 5, 6, 7]], dtype=torch.int64)}
    heldout = {"hold": bad if split == "heldout" else torch.tensor([[7, 6, 5, 4]], dtype=torch.int64)}
    directions = torch.eye(32)[:1].double()
    with pytest.raises(ValueError, match="placeholder tokens"):
        jacobian_sensitivity.evaluate_sensitivity(
            model, "qwen2_5_vl", calibration, heldout, directions,
            output_indices=[0, 1], dim_batch=2, skip_first=0,
        )
    assert_no_hooks(model)


@pytest.mark.parametrize("family", FAMILIES)
def test_lens_save_load_legacy_compat_and_modality_guards(tmp_path, model_factory, family):
    model = model_factory(family)
    ids = torch.tensor([[4, 5, 6, 7]], dtype=torch.int64)
    fp = jacobian_lens.model_fingerprint(model, family)
    jacobians, valid = jacobian_lens.prompt_jacobians(model, family, ids, dim_batch=4, skip_first=0)

    fit = jacobian_lens.LensFit(fp, family, layer_count=2, width=32, skip_first=0, max_tokens=64)
    fit.add(jacobians, valid)
    lens = fit.lens()

    summary = lens.summary()
    assert summary["family"] == family
    assert summary["modality_scope"] == "text_decoder_only"
    assert summary["text_decoder_supported"] is True
    assert summary["visual_tokens_supported"] is False
    assert summary["decoder_path"] == decoder_layout(model, family).decoder_path

    saved_path = tmp_path / f"{family}.safetensors"
    lens.save(saved_path)
    with safe_open(str(saved_path), framework="pt", device="cpu") as f:
        header = f.metadata()
    assert header["format"] == jacobian_lens.FORMAT
    assert header["family"] == family
    assert header["fingerprint"] == fp
    assert header["modality_scope"] == "text_decoder_only"
    assert header["text_decoder_supported"] == "true"
    assert header["visual_tokens_supported"] == "false"
    assert header["decoder_path"] == decoder_layout(model, family).decoder_path

    reloaded = jacobian_lens.JacobianLens.load(saved_path)
    assert reloaded.fingerprint == fp
    assert reloaded.family == family
    assert reloaded.modality_scope == "text_decoder_only"
    assert reloaded.text_decoder_supported is True
    assert reloaded.visual_tokens_supported is False
    torch.testing.assert_close(reloaded.matrices[0], lens.matrices[0], rtol=0.0, atol=0.0)

    # Legacy v1 header without modality keys must still load cleanly.
    legacy_path = tmp_path / f"{family}-legacy.safetensors"
    legacy_meta = {
        "format": jacobian_lens.FORMAT, "fingerprint": fp, "family": family,
        "layer_count": "2", "prompts": "1", "positions": str(valid),
        "skip_first": "0", "max_tokens": "64", "origin": "legacy test",
    }
    save_file({"layer.0": lens.matrices[0].contiguous()}, str(legacy_path), metadata=legacy_meta)
    legacy = jacobian_lens.JacobianLens.load(legacy_path)
    assert legacy.modality_scope == "text_decoder_only"
    assert legacy.visual_tokens_supported is False

    # Tampered modality/path headers must be rejected.
    for key, bad_value in (
        ("modality_scope", "visual_tokens"),
        ("visual_tokens_supported", "true"),
        ("text_decoder_supported", "false"),
        ("decoder_path", "model.visual"),
        ("family", "vit"),
    ):
        bad_path = tmp_path / f"{family}-bad-{key}.safetensors"
        bad_meta = {**header, key: bad_value}
        save_file({"layer.0": lens.matrices[0].contiguous()}, str(bad_path), metadata=bad_meta)
        with pytest.raises(ValueError):
            jacobian_lens.JacobianLens.load(bad_path)
    assert_no_hooks(model)


@pytest.mark.parametrize("family", QWEN_FAMILIES)
def test_runtime_app_jlens_and_lens_project_roundtrip_for_qwen(tmp_path, model_factory, tokenizer, lora_factory, family):
    source = model_factory(family)
    checkpoint = tmp_path / f"ckpt-{family}"
    source.save_pretrained(checkpoint, safe_serialization=True)
    tokenizer.save_pretrained(checkpoint)
    module_name, _, out_width = adapter_target(source, family)
    adapter_root, _, _ = lora_factory(name=f"lora-{family}", module=module_name, out_features=out_width)

    runtime = LocalModelRuntime(max_model_bytes=16 * 1024**2)
    state = AppState(
        runtime=runtime,
        export_root=tmp_path / f"exports-{family}",
        download_root=tmp_path / f"downloads-{family}",
        lens_root=tmp_path / f"lenses-{family}",
        max_model_bytes=16 * 1024**2,
    )
    try:
        loaded = state.post("load", {"path": str(checkpoint), "device": "cpu", "mode": "capture"})
        assert loaded["family"] == family

        st = app_jlens.status(state)
        assert st["supported"] is True
        assert st["can_fit"] is True
        assert st["modality_scope"] == "text_decoder_only"
        assert st["text_decoder_supported"] is True
        assert st["visual_tokens_supported"] is False
        assert st["lens"] is None
        if family in ("qwen2_5_vl", "qwen3_vl"):
            assert st["decoder_path"] == "model.language_model"
            assert "visual-token" in st["scope"]

        # Fit 1 passage with > SKIP_FIRST+1 tokens (20 whitespace tokens).
        fitting_text = " ".join(f"token_{7 + (i % 40)}" for i in range(20))
        started = app_jlens.start(state, {"source": "text", "text": fitting_text, "max_prompts": 1, "dim_batch": 8})
        assert started["fit"] is not None
        # Confirm jacobian_prompts uses text_config.max_position_embeddings (64, not fallback 128).
        long_text = " ".join(f"token_{7 + (i % 40)}" for i in range(90))
        windows = runtime.jacobian_prompts(long_text, limit=10)
        assert len(windows) >= 2 and all(len(w) <= 64 for w in windows)

        finished = app_jlens.step(state, {"fit_id": started["fit"]["fit_id"]})
        assert finished["fit"] is None
        assert finished["lens"] is not None
        assert finished["lens"]["family"] == family
        assert finished["lens"]["modality_scope"] == "text_decoder_only"
        assert finished["lens"]["visual_tokens_supported"] is False

        # Reloading a fresh JacobianSession picks up the fingerprint-bound saved lens.
        fresh = app_jlens.JacobianSession(tmp_path / f"lenses-{family}")
        fresh.sync(state.runtime.jacobian_identity())
        assert fresh.lens is not None
        assert fresh.lens.fingerprint == state.runtime.jacobian_identity()["fingerprint"]

        # Apply the fitted Jacobian lens to a live capture through app_lens.
        run = state.post("run", {"prompt": "hello world test", "settings": {"max_new_tokens": 1}})
        readout = app_lens.lens_readout(state, {
            "capture_id": run["capture_id"], "method": "jacobian", "top_k": 3, "pinned_token_ids": [4],
        })
        assert readout["method"] == "jacobian"
        assert readout["reaches_model_output"] is True
        assert readout["consistency"]["matches"] is True
        assert readout["fit"]["modality_scope"] == "text_decoder_only"
        assert readout["fit"]["visual_tokens_supported"] is False

        # Base-fitted lens must still refuse active LoRA adapters (adapter-scoped fitting is Task #36).
        runtime.load_adapter(str(adapter_root), adapter_id="qa")
        runtime.activate_adapter("qa", scale=0.5)
        run_adapted = state.post("run", {"prompt": "hello world test", "settings": {"max_new_tokens": 1}})
        with pytest.raises(ValueError, match="base weights"):
            app_lens.lens_readout(state, {"capture_id": run_adapted["capture_id"], "method": "jacobian"})
        assert_no_hooks(runtime.model)
    finally:
        runtime.unload()


def test_app_jlens_float32_gate_message_for_bf16_qwen_capture(tmp_path, model_factory, tokenizer):
    source = model_factory("qwen2_5_vl")
    checkpoint = tmp_path / "ckpt-qwen-bf16"
    source.save_pretrained(checkpoint, safe_serialization=True)
    tokenizer.save_pretrained(checkpoint)
    runtime = LocalModelRuntime(max_model_bytes=16 * 1024**2)
    state = AppState(
        runtime=runtime,
        export_root=tmp_path / "exports-bf16",
        download_root=tmp_path / "downloads-bf16",
        lens_root=tmp_path / "lenses-bf16",
        max_model_bytes=16 * 1024**2,
    )
    try:
        loaded = state.post("load", {"path": str(checkpoint), "device": "cpu", "mode": "capture", "dtype": "bfloat16"})
        assert loaded["dtype"] == "bfloat16"
        st = app_jlens.status(state)
        assert st["supported"] is False
        assert "Capture mode" in st["reason"] and "float32" in st["reason"]
    finally:
        runtime.unload()
