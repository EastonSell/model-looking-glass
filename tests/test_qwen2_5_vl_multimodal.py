"""Offline synthetic Qwen2.5-VL image-input and visual-token tracing tests (#42)."""
from __future__ import annotations

import io
import pytest
import torch
import transformers as hf
from PIL import Image

from conftest import assert_no_hooks
from looking_glass import app_hf_bridge
from looking_glass.app_adapters import AdapterManager
from looking_glass.app_runtime import LocalModelRuntime
from looking_glass.qwen_trace import (
    build_mm_token_type_ids,
    read_bounded_image_bytes,
    trace_decoder_causal_lm,
    visual_token_spans,
)


def _make_png_bytes(width=8, height=8, color=(80, 140, 220)):
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _save_qwen25_vl_checkpoint(tmp_path, model_factory, tokenizer):
    source = model_factory("qwen2_5_vl")
    ckpt = tmp_path / "qwen25_vl_ckpt"
    source.save_pretrained(ckpt, safe_serialization=True)
    tokenizer.save_pretrained(ckpt)
    ip = hf.Qwen2VLImageProcessor(
        patch_size=2,
        temporal_patch_size=1,
        merge_size=2,
        min_pixels=16,
        max_pixels=256,
    )
    ip.save_pretrained(ckpt)
    return source, ckpt, ip


def test_qwen2_5_vl_multimodal_native_logit_parity_vision_hooks_and_spans(model_factory):
    model = model_factory("qwen2_5_vl")
    pixel_values = torch.randn(16, 12)
    image_grid_thw = torch.tensor([[1, 4, 4]], dtype=torch.int64)
    # 1 text token + vision_start(62) + 4 visual tokens(60) + vision_end(63) + 2 text tokens
    input_ids = torch.tensor([[4, 62, 60, 60, 60, 60, 63, 5, 6]], dtype=torch.int64)
    mask = torch.ones_like(input_ids)

    before = {k: v.clone() for k, v in model.state_dict().items()}
    mm_types = build_mm_token_type_ids(input_ids, model.config)
    with torch.inference_mode():
        native = model(
            input_ids=input_ids,
            attention_mask=mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_types,
            use_cache=False,
            return_dict=True,
        ).logits
        native_without_mm = model(
            input_ids=input_ids,
            attention_mask=mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            use_cache=False,
            return_dict=True,
        ).logits
    # Confirm 3D M-RoPE actually changes logits when mm_token_type_ids is supplied.
    assert not torch.allclose(native, native_without_mm, rtol=0, atol=1e-6)

    result = trace_decoder_causal_lm(
        model,
        "qwen2_5_vl",
        input_ids,
        mask,
        run_id="qwen25-vl-mm-parity",
        layers=(0, 1),
        modules=("attention", "mlp", "block"),
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        vision_layers=(0,),
        capture_vision_merger=True,
    )
    torch.testing.assert_close(result.output.logits, native, rtol=0, atol=0)
    assert result.modality == "image_text"
    assert_no_hooks(model)
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, before[k], rtol=0, atol=0)

    # Check exact visual-vs-text token span indexing
    spans = result.token_spans
    assert spans["total_tokens"] == 9
    assert spans["visual_patch_count"] == 4
    assert spans["vision_special_count"] == 2
    assert spans["text_token_count"] == 3
    assert spans["visual_patch_indices"] == [2, 3, 4, 5]
    assert spans["vision_special_indices"] == [1, 6]
    assert spans["text_token_indices"] == [0, 7, 8]
    assert [(s["kind"], s["start"], s["end"]) for s in spans["spans"]] == [
        ("text", 0, 1),
        ("vision_special", 1, 2),
        ("visual_patch", 2, 6),
        ("vision_special", 6, 7),
        ("text", 7, 9),
    ]

    # Check vision block + projector (merger) + text decoder captures
    by_kind = {ev.event.module_kind: ev for ev in result.events}
    assert "qwen2_5_vl_vision_block" in by_kind
    assert "qwen2_5_vl_vision_merger" in by_kind
    assert tuple(by_kind["qwen2_5_vl_vision_block"].value.shape) == (16, 32)
    assert tuple(by_kind["qwen2_5_vl_vision_merger"].value.shape) == (4, 32)
    assert by_kind["qwen2_5_vl_vision_block"].event.module_path == "model.visual.blocks.0"
    assert by_kind["qwen2_5_vl_vision_merger"].event.module_path == "model.visual.merger"
    assert len(result.events) == 2 + 6  # 1 vision block + 1 merger + 2 layers * 3 decoder sites


def test_qwen2_5_vl_multimodal_zero_leaked_hooks_on_error_and_adapter_invariance(
    model_factory, lora_factory, monkeypatch
):
    model = model_factory("qwen2_5_vl")
    pixel_values = torch.randn(16, 12)
    image_grid_thw = torch.tensor([[1, 4, 4]], dtype=torch.int64)
    input_ids = torch.tensor([[62, 60, 60, 60, 60, 63, 4, 5]], dtype=torch.int64)
    mask = torch.ones_like(input_ids)

    root, _, _ = lora_factory(module="model.language_model.layers.0.self_attn.q_proj", out_features=32)
    manager = AdapterManager()
    manager.load(model, "qwen2_5_vl", str(root), device="cpu", adapter_id="mm_lora")
    base_before = {k: v.clone() for k, v in model.state_dict().items()}
    adapter_hash_before = manager.live_weights_hash("mm_lora")

    # Normal multimodal forward under active LoRA adapter
    with manager.applied(model, "mm_lora", 1.0):
        res_lora = trace_decoder_causal_lm(
            model, "qwen2_5_vl", input_ids, mask, run_id="mm-lora",
            layers=(0,), pixel_values=pixel_values, image_grid_thw=image_grid_thw,
            vision_layers=(0,), capture_vision_merger=True,
        )
    assert_no_hooks(model)
    assert res_lora.modality == "image_text"
    assert manager.live_weights_hash("mm_lora") == adapter_hash_before
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, base_before[k], rtol=0, atol=0)

    # Error inside vision merger must unwind all hooks cleanly
    def boom(*args, **kwargs):
        raise RuntimeError("injected vision merger failure")

    with monkeypatch.context() as patch:
        patch.setattr(model.model.visual.merger, "forward", boom)
        with pytest.raises(RuntimeError, match="injected vision merger failure"):
            with manager.applied(model, "mm_lora", 1.0):
                trace_decoder_causal_lm(
                    model, "qwen2_5_vl", input_ids, mask, run_id="mm-fail",
                    layers=(0,), pixel_values=pixel_values, image_grid_thw=image_grid_thw,
                    vision_layers=(0,), capture_vision_merger=True,
                )
    assert_no_hooks(model)
    manager.clear()


def test_qwen2_5_vl_runtime_provenance_distinguishes_text_only_and_image_text(
    tmp_path, model_factory, tokenizer
):
    _, ckpt, _ = _save_qwen25_vl_checkpoint(tmp_path, model_factory, tokenizer)
    stim_dir = tmp_path / "stimuli"
    stim_dir.mkdir()
    stim_png = stim_dir / "stim_01.png"
    stim_png.write_bytes(_make_png_bytes(8, 8))

    runtime = LocalModelRuntime(max_model_bytes=16 * 1024**2)
    try:
        info = runtime.load(str(ckpt), device="cpu")
        assert info["input_summary"]["image_input_supported"] is True

        # 1. Text-only capture keeps baseline provenance clean
        text_run = runtime.run("hello world", {"layers": [0], "max_new_tokens": 1})
        assert text_run["input_modality"] == "text_only"
        assert text_run["visual_tracing"] is False
        assert text_run["token_spans"] is None
        assert text_run["image_metadata"] is None
        assert_no_hooks(runtime.model)

        # 2. Image+text capture from local stimulus PNG with allowed_image_root containment
        mm_run = runtime.run(
            "hello world",
            {"layers": [0], "max_new_tokens": 1, "vision_layers": [0], "capture_vision_merger": True},
            image_path=stim_png,
            allowed_image_root=stim_dir,
        )
        assert mm_run["input_modality"] == "image_text"
        assert mm_run["visual_tracing"] is True
        assert mm_run["image_metadata"]["format"] == "PNG"
        assert mm_run["image_metadata"]["mime"] == "image/png"
        assert mm_run["image_metadata"]["visual_token_count"] == 4
        assert mm_run["image_metadata"]["vision_layers"] == [0]
        assert mm_run["image_metadata"]["capture_vision_merger"] is True
        assert mm_run["token_spans"]["visual_patch_count"] == 4
        assert mm_run["token_spans"]["text_token_count"] == 2
        kinds = {ev.metadata()["module_kind"] for ev in mm_run["events"]}
        assert "qwen2_5_vl_vision_block" in kinds
        assert "qwen2_5_vl_vision_merger" in kinds
        assert "qwen2_5_vl_block" in kinds
        assert_no_hooks(runtime.model)

        # 3. Path traversal outside allowed_image_root is rejected
        outside = tmp_path / "outside.png"
        outside.write_bytes(_make_png_bytes(8, 8))
        with pytest.raises(ValueError, match="escapes the allowed stimulus root"):
            runtime.run("hello world", {"layers": [0], "max_new_tokens": 1},
                        image_path=outside, allowed_image_root=stim_dir)
    finally:
        runtime.unload()


def test_image_read_limits_and_hf_stimulus_fetch(tmp_path, model_factory, input_ids):
    # Reject invalid MIME / non-image bytes
    with pytest.raises(ValueError, match="unreadable|unsupported"):
        read_bounded_image_bytes(b"<svg><script>alert(1)</script></svg>")

    # Reject oversized byte limit
    png = _make_png_bytes(8, 8)
    with pytest.raises(ValueError, match="bytes"):
        read_bounded_image_bytes(png, max_bytes=16)

    # Reject oversized pixel limit
    with pytest.raises(ValueError, match="pixel"):
        read_bounded_image_bytes(png, max_pixels=16)

    # Reject image tracing on Qwen3-VL (explicit separation from Qwen2.5-VL image tracing)
    qwen3_vl = model_factory("qwen3_vl")
    with pytest.raises(ValueError, match="qwen2_5_vl only"):
        trace_decoder_causal_lm(
            qwen3_vl, "qwen3_vl", input_ids, torch.ones_like(input_ids),
            run_id="reject-qwen3-vl-img", layers=(0,),
            pixel_values=torch.randn(16, 12), image_grid_thw=torch.tensor([[1, 4, 4]]),
        )

    # Curated HF stimulus PNG fetch validates path traversal, MIME, and bounds
    hub = app_hf_bridge.HFBridge(
        get=lambda url, token: png if url.endswith("stimuli/neutral_01.png") else pytest.fail(url),
        snapshot=lambda *a: pytest.fail("network"),
        vault=lambda: None,
        environ={},
    )
    fetched = hub.fetch_stimulus_image({"repo_id": app_hf_bridge.WELFARE, "filename": "stimuli/neutral_01.png"})
    assert fetched["bytes"] == png
    assert fetched["metadata"]["mime"] == "image/png"
    assert fetched["metadata"]["width"] == 8

    for bad_name in ("../secret.png", "stimuli/../../x.png", "stimuli/evil.svg", "/etc/passwd.png"):
        with pytest.raises(ValueError):
            hub.fetch_stimulus_image({"repo_id": app_hf_bridge.WELFARE, "filename": bad_name})


def test_qwen2_5_vl_multi_window_vision_order_and_multistep_mrope_parity(
    tmp_path, model_factory, tokenizer
):
    """Regression (#42): >1 window unshuffling for vision_block/merger and multi-step mm_token_type_ids."""
    model = model_factory("qwen2_5_vl")
    # patch_size=2, spatial_merge_size=2, window_size=8 => vit_merger_window_size=2.
    # A 12x12 patch grid yields 6x6 = 36 merged tokens across 3x3 = 9 windows (non-identity shuffle).
    pixel_values = torch.randn(144, 12)
    image_grid_thw = torch.tensor([[1, 12, 12]], dtype=torch.int64)
    input_ids = torch.tensor([[4, 62] + [60] * 36 + [63, 5, 6]], dtype=torch.int64)
    mask = torch.ones_like(input_ids)
    mm_types = build_mm_token_type_ids(input_ids, model.config)

    with torch.inference_mode():
        native = model(
            input_ids=input_ids,
            attention_mask=mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_types,
            use_cache=False,
            return_dict=True,
        ).logits
        expected_merger = torch.cat(
            model.model.get_image_features(pixel_values, image_grid_thw, return_dict=True).pooler_output,
            dim=0,
        )

    result = trace_decoder_causal_lm(
        model,
        "qwen2_5_vl",
        input_ids,
        mask,
        run_id="qwen25-vl-12x12-windows",
        layers=(0,),
        modules=("block",),
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        vision_layers=(0,),
        capture_vision_merger=True,
    )
    torch.testing.assert_close(result.output.logits, native, rtol=0, atol=0)
    by_kind = {ev.event.module_kind: ev.value for ev in result.events}
    captured_merger = by_kind["qwen2_5_vl_vision_merger"]
    captured_vblock = by_kind["qwen2_5_vl_vision_block"]
    assert tuple(captured_merger.shape) == (36, 32)
    assert tuple(captured_vblock.shape) == (144, 32)
    # Merger capture matches exact image-token order after reverse_indices.
    torch.testing.assert_close(captured_merger, expected_merger, rtol=0, atol=0)
    # Unshuffled vision_block passed directly into merger matches canonical merger output row-for-row.
    with torch.inference_mode():
        remerged = model.model.visual.merger(captured_vblock)
    torch.testing.assert_close(remerged, expected_merger, rtol=0, atol=0)

    # Multi-step generation passes mm_token_type_ids (appending 0 for generated tokens) on every step.
    _, ckpt, _ = _save_qwen25_vl_checkpoint(tmp_path, model_factory, tokenizer)
    stim_png = tmp_path / "stim_multi.png"
    stim_png.write_bytes(_make_png_bytes(8, 8))
    runtime = LocalModelRuntime(max_model_bytes=16 * 1024**2)
    try:
        runtime.load(str(ckpt), device="cpu")
        run = runtime.run(
            "hello world",
            {"layers": [0], "max_new_tokens": 2, "vision_layers": [0], "capture_vision_merger": True},
            image_path=stim_png,
            allowed_image_root=tmp_path,
        )
        assert len(run["steps"]) == 2
        assert run["steps"][0]["mm_token_type_ids"].count(1) == 4
        assert len(run["steps"][1]["mm_token_type_ids"]) == len(run["steps"][0]["mm_token_type_ids"]) + 1
        assert run["steps"][1]["mm_token_type_ids"][-1] == 0
        # Verify step 1 (with generated token appended) matches native forward with mm_token_type_ids.
        step1_ids = torch.tensor([run["steps"][1]["input_token_ids"]], dtype=torch.int64)
        step1_mask = torch.tensor([run["steps"][1]["input_attention_mask"]], dtype=torch.int64)
        step1_mm = torch.tensor([run["steps"][1]["mm_token_type_ids"]], dtype=torch.int64)
        with Image.open(stim_png) as img:
            processed = runtime.processor(images=img.convert("RGB"), return_tensors="pt")
        with torch.inference_mode():
            native_step1 = runtime.model(
                input_ids=step1_ids,
                attention_mask=step1_mask,
                pixel_values=processed["pixel_values"].to(dtype=next(runtime.model.model.visual.parameters()).dtype),
                image_grid_thw=processed["image_grid_thw"].to(dtype=torch.int64),
                mm_token_type_ids=step1_mm,
                use_cache=False,
                return_dict=True,
            ).logits[0, -1]
        assert run["steps"][1]["selected_token_id"] == int(native_step1.argmax())
        top0 = run["steps"][1]["top_next_tokens"][0]
        assert top0["token_id"] == int(native_step1.argmax())
        assert abs(top0["logit"] - float(native_step1.max())) < 1e-6
    finally:
        runtime.unload()


def test_qwen2_5_vl_decompression_bomb_value_error_and_vision_cuda_estimate(
    tmp_path, model_factory, tokenizer
):
    """Regression (#42): oversized PNG header raises ValueError and _estimate accounts for vision."""
    import struct
    import zlib

    # Minimal PNG whose IHDR claims 25000 x 25000 (625M pixels > PIL DecompressionBombError threshold).
    ihdr_data = struct.pack(">IIBBBBB", 25000, 25000, 8, 2, 0, 0, 0)
    ihdr = struct.pack(">I", len(ihdr_data)) + b"IHDR" + ihdr_data + struct.pack(">I", zlib.crc32(b"IHDR" + ihdr_data) & 0xFFFFFFFF)
    iend = struct.pack(">I", 0) + b"IEND" + struct.pack(">I", zlib.crc32(b"IEND") & 0xFFFFFFFF)
    bomb_png = b"\x89PNG\r\n\x1a\n" + ihdr + iend
    with pytest.raises(ValueError, match="pixel"):
        read_bounded_image_bytes(bomb_png)

    # Vision workspace & vision capture transients are accounted for in runtime._estimate (used by CUDA admission).
    _, ckpt, _ = _save_qwen25_vl_checkpoint(tmp_path, model_factory, tokenizer)
    runtime = LocalModelRuntime(max_model_bytes=16 * 1024**2)
    try:
        runtime.load(str(ckpt), device="cpu")
        text_opts = runtime._settings({"layers": [0], "max_new_tokens": 1})
        mm_opts = runtime._settings(
            {"layers": [0], "max_new_tokens": 1, "vision_layers": [0], "capture_vision_merger": True}
        )
        est_text = runtime._estimate(text_opts, length=16, steps=1)
        est_mm = runtime._estimate(mm_opts, length=16, steps=1, vision_patches=144, vision_merged_tokens=36)
        assert est_mm["estimated_vision_workspace_bytes"] > 0
        assert est_mm["estimated_vision_capture_transient_bytes"] > 0
        assert est_mm["estimated_visible_workspace_bytes"] > est_text["estimated_visible_workspace_bytes"]
        assert est_mm["estimated_gpu_capture_transient_bytes"] > est_text["estimated_gpu_capture_transient_bytes"]
        assert est_mm["capture_events_upper_bound"] == est_text["capture_events_upper_bound"] + 2
    finally:
        runtime.unload()
