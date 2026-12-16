"""Numerical and cleanup checks against real, random-weight decoder models."""
import pytest
import torch

from conftest import FAMILIES, assert_no_hooks


@pytest.mark.parametrize("family", FAMILIES)
def test_decoder_capture_matches_native_logits(model_factory, input_ids, family):
    from looking_glass.qwen_trace import trace_decoder_causal_lm

    model = model_factory(family)
    mask = torch.ones_like(input_ids)
    with torch.inference_mode():
        expected = model(input_ids=input_ids, attention_mask=mask, use_cache=False).logits.clone()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    result = trace_decoder_causal_lm(model, family, input_ids, mask,
                                    run_id="qa-native", layers=(0, 1))
    torch.testing.assert_close(result.output.logits, expected, rtol=0, atol=0)
    assert len(result.events) == 6
    assert result.tensor_bytes == 6 * 3 * 32 * 4
    assert all(event.value.shape == (1, 3, 32) for event in result.events)
    assert all(event.value.device.type == "cpu" and not event.value.requires_grad
               for event in result.events)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    assert_no_hooks(model)


@pytest.mark.parametrize("family", FAMILIES)
def test_decoder_mid_forward_failure_cleans_all_hooks(model_factory, input_ids, family, monkeypatch):
    from looking_glass.qwen_trace import trace_decoder_causal_lm

    model = model_factory(family)
    # Failing the output head guarantees capture hooks have already executed.
    def fail(*args, **kwargs):
        raise RuntimeError("qa failure after decoder capture")

    with monkeypatch.context() as patch:
        patch.setattr(model.lm_head, "forward", fail)
        with pytest.raises(RuntimeError, match="qa failure"):
            trace_decoder_causal_lm(model, family, input_ids, torch.ones_like(input_ids),
                                    run_id="qa-failed", layers=(0, 1))
    assert_no_hooks(model)
    # A successful second run also proves cleanup did not poison the model.
    result = trace_decoder_causal_lm(model, family, input_ids, torch.ones_like(input_ids),
                                    run_id="qa-recovered", layers=(0,))
    assert len(result.events) == 3
    assert_no_hooks(model)


@pytest.mark.parametrize("family", FAMILIES)
def test_decoder_rejects_capture_over_budget_without_hooks(model_factory, input_ids, family):
    from looking_glass.qwen_trace import trace_decoder_causal_lm

    model = model_factory(family)
    with pytest.raises((ValueError, RuntimeError)):
        trace_decoder_causal_lm(model, family, input_ids, torch.ones_like(input_ids),
                                run_id="qa-budget", layers=(0, 1), max_trace_bytes=1)
    assert_no_hooks(model)


@pytest.mark.parametrize("family", ["qwen2", "qwen3", "qwen2_5_vl", "qwen3_vl"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_reduced_precision_capture_widens_exactly_to_float32(model_factory, input_ids, family, dtype):
    from looking_glass.qwen_trace import trace_decoder_causal_lm

    model = model_factory(family).to(dtype=dtype)
    mask = torch.ones_like(input_ids)
    with torch.inference_mode():
        native = model(input_ids=input_ids, attention_mask=mask, use_cache=False).logits.clone()
    result = trace_decoder_causal_lm(model, family, input_ids, mask, run_id="qa-half", layers=(0, 1))
    torch.testing.assert_close(result.output.logits, native, rtol=0, atol=0)
    assert all(event.value.dtype == torch.float32 for event in result.events)
    # Conversion back to the source dtype loses no captured information.
    for event in result.events:
        torch.testing.assert_close(event.value.to(dtype).float(), event.value, rtol=0, atol=0)
    assert_no_hooks(model)


@pytest.mark.parametrize("family", ["qwen2", "qwen3", "qwen2_5_vl", "qwen3_vl"])
def test_qwen_final_layer_lens_agrees_with_native_predictions(model_factory, tokenizer, input_ids, family):
    from looking_glass.app_lens import project
    from looking_glass.qwen_trace import trace_decoder_causal_lm

    model = model_factory(family)
    captured = trace_decoder_causal_lm(model, family, input_ids, torch.ones_like(input_ids),
                                      run_id="qa-lens", layers=(0, 1), modules=("block",))
    sources = [{"layer_index": row.event.layer_index, "event_index": i,
                "module_path": row.event.module_path, "value": row.value[0]}
               for i, row in enumerate(captured.events)]
    expected_ids = captured.output.logits[0].argmax(-1).tolist()
    lens = project(model, tokenizer, family, sources, top_k=3, pinned_ids=[4],
                   input_token_ids=input_ids[0].tolist(), recorded_next_token_id=expected_ids[-1])
    assert lens["reaches_model_output"] is True
    assert lens["consistency"]["matches"] is True
    assert [row["token_id"] for row in lens["answers"]] == expected_ids
    probabilities = captured.output.logits[0].softmax(-1)
    for position, cell in enumerate(lens["layers"][-1]["cells"]):
        assert cell["pinned"][0]["probability"] == pytest.approx(float(probabilities[position, 4]), abs=1e-7)
    assert_no_hooks(model)
