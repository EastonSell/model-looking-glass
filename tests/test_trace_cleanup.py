"""Exercise real tiny Transformers forwards and the existing capture lifecycles."""
import pytest
import torch

from conftest import FAMILIES, assert_no_hooks


@pytest.mark.parametrize("family", FAMILIES)
def test_tiny_fixture_is_deterministic_and_uncached(model_factory, input_ids, family):
    model = model_factory(family)
    with torch.inference_mode():
        first = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=False)
        second = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=False)
    assert first.logits.shape == (1, 3, 64)
    assert first.past_key_values is None
    torch.testing.assert_close(first.logits, second.logits, rtol=0, atol=0)
    assert_no_hooks(model)


def test_gpt2_trace_captures_every_boundary_and_restores(model_factory, input_ids):
    from looking_glass.transformer_trace import GPT2TraceSession

    model = model_factory("gpt2")
    before = {key: value.clone() for key, value in model.state_dict().items()}
    with torch.inference_mode(), GPT2TraceSession(model, run_id="qa-gpt2") as trace:
        model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=False)
    assert len(trace.events) == 6
    assert {event.layer_index for event in trace.events} == {0, 1}
    assert all(event.value.shape == (1, 3, 32) for event in trace.events)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    assert_no_hooks(model)


def test_gpt2_exception_in_session_discards_partial_trace(model_factory, input_ids):
    from looking_glass.transformer_trace import GPT2TraceSession

    model = model_factory("gpt2")
    with pytest.raises(RuntimeError, match="injected mid-forward"):
        with torch.inference_mode(), GPT2TraceSession(model, run_id="qa-failure") as trace:
            model(input_ids=input_ids, use_cache=False)
            assert trace.events
            raise RuntimeError("injected mid-forward")
    assert trace.events == []
    assert_no_hooks(model)


def test_gpt2_mid_forward_exception_removes_partial_hooks(model_factory, input_ids, monkeypatch):
    from looking_glass.transformer_trace import GPT2TraceSession

    model = model_factory("gpt2")
    original = torch.addmm
    calls = 0

    def fail_in_mlp(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:  # qkv, attention output, then the first MLP projection
            raise RuntimeError("injected linear failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "addmm", fail_in_mlp)
    with pytest.raises(RuntimeError, match="injected linear failure"):
        with torch.inference_mode(), GPT2TraceSession(model, run_id="qa-mid-forward") as trace:
            model(input_ids=input_ids, use_cache=False)
    assert calls == 3
    assert trace.events == []
    assert_no_hooks(model)


def test_llama_trace_captures_full_vectors_without_hooks(model_factory, input_ids):
    from looking_glass.llama_trace import trace_llama_causal_lm

    model = model_factory("llama")
    result = trace_llama_causal_lm(model, input_ids, torch.ones_like(input_ids),
                                 run_id="qa-llama", layers=(0, 1))
    assert len(result.events) == 6
    assert result.tensor_bytes == 6 * 1 * 3 * 32 * 4
    assert all(event.value.shape == (1, 3, 32) for event in result.events)
    assert_no_hooks(model)
