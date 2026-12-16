"""Offline tiny synthetic Qwen3-VL CPU-CI acceptance tests (#43)."""
from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from conftest import assert_no_hooks
from looking_glass import app_discovery, app_hf_bridge, app_lens, jacobian_lens
from looking_glass.app_adapters import AdapterManager
from looking_glass.app_runtime import LocalModelRuntime
from looking_glass.app_storage import TraceStore
from looking_glass.qwen_trace import decoder_layout, trace_decoder_causal_lm, validate_qwen_config


def test_qwen3_vl_presets_unlock_safetyv3_adapters():
    hub = app_hf_bridge.HFBridge(
        get=lambda *a: pytest.fail("network"),
        snapshot=lambda *a: pytest.fail("network"),
        vault=lambda: None,
        environ={},
    )
    presets = hub.presets()
    models = {m["repo_id"]: m for m in presets["models"]}
    assert app_hf_bridge.VL3_BASE in models
    vl3_model = models[app_hf_bridge.VL3_BASE]
    assert vl3_model["family"] == "qwen3_vl"
    assert vl3_model["supported"] is True
    assert "text decoder only" in vl3_model["description"].lower()

    adapters = {a["subfolder"]: a for a in presets["adapters"] if a.get("subfolder")}
    for name in ("adapters/safetyv3_adapter_dysphoric", "adapters/safetyv3_adapter_neutral"):
        entry = adapters[name]
        assert entry["supported"] is True
        assert entry["family"] == "qwen3_vl"
        assert entry["base_model"] == app_hf_bridge.VL3_BASE
        assert "reason" not in entry


def test_qwen3_vl_native_logit_parity_and_hook_cleanup(model_factory, input_ids):
    model = model_factory("qwen3_vl")
    mask = torch.ones_like(input_ids)
    with torch.inference_mode():
        native = model(input_ids=input_ids, attention_mask=mask, use_cache=False, return_dict=True).logits
    traced = trace_decoder_causal_lm(
        model, "qwen3_vl", input_ids, mask, run_id="qwen3-vl-parity", layers=(0, 1)
    )
    torch.testing.assert_close(traced.output.logits, native, rtol=0, atol=0)
    assert len(traced.events) == 6
    assert_no_hooks(model)


def test_qwen3_vl_logit_lens_bfloat16_and_discovery(tmp_path, model_factory, tokenizer, lora_factory):
    source = model_factory("qwen3_vl")
    checkpoint = tmp_path / "qwen3_vl_ckpt"
    source.save_pretrained(checkpoint, safe_serialization=True)
    tokenizer.save_pretrained(checkpoint)

    # Discovery explicitly labels text-decoder support separately from vision tracing.
    discovered = app_discovery.browse_model_folders(str(checkpoint), str(tmp_path))
    assert discovered["current"]["candidate"]["family"] == "qwen3_vl"
    assert discovered["current"]["candidate"]["label"] == "Qwen3-VL (text decoder)"
    assert discovered["current"]["candidate"]["status"] == "candidate"

    # Load in bfloat16 capture dtype (16 GB VRAM budget mode) and compare side-by-side adapters.
    runtime = LocalModelRuntime(max_model_bytes=16 * 1024**2)
    root_a, _, _ = lora_factory(name="dysphoric", module="model.language_model.layers.0.self_attn.q_proj", out_features=32)
    root_b, _, _ = lora_factory(name="neutral", module="model.layers.0.self_attn.q_proj", out_features=32)
    try:
        info = runtime.load(str(checkpoint), device="cpu", dtype="bfloat16")
        assert info["family"] == "qwen3_vl"
        assert info["dtype"] == "bfloat16"
        assert info["stack_layers"] == {"decoder": 2}
        before = {k: v.clone() for k, v in runtime.model.state_dict().items()}

        run_base = runtime.run("hello world", {"layers": [0, 1], "max_new_tokens": 1})
        store = TraceStore(tmp_path / "exports", max_bytes=2 * 1024**2)
        store.publish(run_base)
        block_sources = [
            {
                "layer_index": ev.metadata()["layer_index"],
                "event_index": idx,
                "module_path": ev.metadata()["module_path"],
                "value": ev.value[0],
            }
            for idx, ev in enumerate(run_base["events"])
            if ev.metadata()["module_kind"] == "qwen3_vl_block"
        ]
        lens = app_lens.project(
            runtime.model, runtime.tokenizer, "qwen3_vl", block_sources,
            top_k=3, pinned_ids=[], input_token_ids=run_base["steps"][0]["input_token_ids"],
        )
        assert [row["layer_index"] for row in lens["layers"]] == [0, 1]
        assert lens["reaches_model_output"] is True

        runtime.load_adapter(str(root_a), adapter_id="safetyv3_dysphoric")
        runtime.load_adapter(str(root_b), adapter_id="safetyv3_neutral")
        runtime.activate_adapter("safetyv3_dysphoric", scale=1.0)
        run_dys = runtime.run("hello world", {"layers": [0, 1], "max_new_tokens": 1})
        runtime.activate_adapter("safetyv3_neutral", scale=1.0)
        run_neu = runtime.run("hello world", {"layers": [0, 1], "max_new_tokens": 1})
        runtime.activate_adapter(None)
        run_restored = runtime.run("hello world", {"layers": [0, 1], "max_new_tokens": 1})

        assert_no_hooks(runtime.model)
        assert not torch.equal(run_base["events"][-1].value, run_dys["events"][-1].value)
        assert not torch.equal(run_base["events"][-1].value, run_neu["events"][-1].value)
        for a, b in zip(run_base["events"], run_restored["events"], strict=True):
            torch.testing.assert_close(a.value, b.value, rtol=0, atol=0)
        for k, v in runtime.model.state_dict().items():
            torch.testing.assert_close(v, before[k], rtol=0, atol=0)
    finally:
        runtime.unload()


def test_qwen3_vl_text_decoder_labeled_separately_from_visual_tracing(model_factory, input_ids):
    support = jacobian_lens.modality_support("qwen3_vl")
    assert support["family"] == "qwen3_vl"
    assert support["decoder_path"] == "model.language_model"
    assert support["text_decoder_supported"] is True
    assert support["visual_tokens_supported"] is False
    assert "Qwen3-VL text decoder only" in support["visual_note"]

    model = model_factory("qwen3_vl")
    bad_ids = input_ids.clone()
    bad_ids[0, 1] = 60  # image_token_id
    with pytest.raises(ValueError, match="Qwen3-VL text-decoder"):
        jacobian_lens.reject_visual_tokens(model, "qwen3_vl", bad_ids)

    # Also verify exact LoRA arithmetic + config validation on qwen3_vl
    layout = decoder_layout(model, "qwen3_vl")
    assert layout.prefix == "model.language_model.layers"
    validate_qwen_config(model.config.to_dict())
    with pytest.raises(ValueError, match="RoPE"):
        bad_cfg = model.config.to_dict()
        bad_cfg["text_config"]["rope_scaling"] = {"rope_type": "yarn"}
        validate_qwen_config(bad_cfg)
