"""Comparison invariants through real tiny model forwards, with no downloads."""
import json
import math

import pytest
import torch

from conftest import assert_no_hooks


@pytest.fixture
def compare_app(http_app):
    state, _ = http_app
    state.runtime.load_demo()
    return state


def request_data(**extra):
    return {"prompt": "hello world", "condition_a": {"kind": "base"},
            "condition_b": {"kind": "base"}, "layers": [0, 1], **extra}


def assert_controls(answer, model, before):
    assert answer["controls"] == {"hooks_remaining_before": 0, "hooks_remaining_after": 0,
                                  "base_weights_unchanged": True, "token_ids_aligned": True}
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    assert_no_hooks(model)


def test_identical_conditions_have_zero_diff_and_exact_paginated_features(compare_app):
    from looking_glass.app_compare import compare_detail, run_compare

    state = compare_app
    model = state.runtime.model
    before = {name: value.clone() for name, value in model.state_dict().items()}
    answer = run_compare(state, request_data())
    assert_controls(answer, model, before)
    assert len(answer["layer_diffs"]) == 6
    assert all(row["l2_diff"] == row["max_abs_diff"] == 0 for row in answer["layer_diffs"])
    assert all(answer["logit_shift"][k] == 0 for k in
               ("kl_a_to_b", "kl_b_to_a", "js_divergence", "total_variation"))
    rows = []
    for offset in range(0, 16, 5):
        page = compare_detail(state, answer["compare_id"], 0, "block", position=0, offset=offset, limit=5)
        assert page["total"] == 16
        rows.extend(page["features"])
    assert [row["index"] for row in rows] == list(range(16))
    assert all(row["a_val"] == row["b_val"] and row["delta"] == 0 for row in rows)
    run_compare(state, request_data())
    with pytest.raises(ValueError, match="stale"):
        compare_detail(state, answer["compare_id"], 0, "block")


@pytest.mark.parametrize("side", ["a", "b"])
@pytest.mark.parametrize("operation", ["zero", "add", "replace", "patch_from_other"])
def test_interventions_preserve_weights_hooks_and_restoration_controls(compare_app, side, operation):
    from looking_glass.app_compare import run_compare

    state = compare_app
    model = state.runtime.model
    before = {name: value.clone() for name, value in model.state_dict().items()}
    edit = {"target_condition": side, "layer": 0, "site": "block", "token_position": 1,
            "operation": operation, "feature_index": 3}
    if operation in ("add", "replace"):
        edit["value"] = .25
    answer = run_compare(state, request_data(intervention=edit))
    assert_controls(answer, model, before)
    controls = answer["intervention_result"]["controls"]
    assert controls["null_edit_max_abs_logit_delta"] == 0
    assert controls["restored_max_abs_logit_delta"] == 0
    assert answer["intervention_result"]["edit_l2"] >= 0
    json.dumps(answer, allow_nan=False)


@pytest.mark.parametrize("condition_a", [{"kind": "base"},
                                       {"kind": "adapter", "adapter_id": "qa-b", "scale": .25}])
def test_adapter_comparison_preserves_active_selection_and_has_real_diffs(compare_app, lora_factory, condition_a):
    from looking_glass.app_compare import run_compare

    state = compare_app
    runtime = state.runtime
    root, _, _ = lora_factory(module="transformer.h.0.attn.c_attn", in_features=16, out_features=48,
                              config={"fan_in_fan_out": True})
    runtime.load_adapter(str(root), adapter_id="qa-a")
    runtime.load_adapter(str(root), adapter_id="qa-b")
    runtime.activate_adapter("qa-b", scale=.3)
    previous = runtime.adapter_state()
    before = {name: value.clone() for name, value in runtime.model.state_dict().items()}
    answer = run_compare(state, request_data(condition_a=condition_a,
                                            condition_b={"kind": "adapter", "adapter_id": "qa-a"}))
    assert_controls(answer, runtime.model, before)
    assert runtime.adapter_state() == previous
    assert any(row["l2_diff"] > 0 for row in answer["layer_diffs"])
    assert answer["logit_shift"]["total_variation"] > 0


def test_full_vocabulary_metrics_match_independent_probability_oracle():
    from looking_glass.app_compare import logit_shift

    # Move probability only between two low-probability tail tokens.
    p = [.5] + [.5 / 31] * 31
    q = p.copy()
    q[30] += .001
    q[31] -= .001
    midpoint = [(a + b) / 2 for a, b in zip(p, q)]

    def kl(first, second):
        return sum(a * math.log(a / b) for a, b in zip(first, second))

    answer = logit_shift(torch.tensor(p, dtype=torch.float64).log(),
                         torch.tensor(q, dtype=torch.float64).log(), str)
    assert answer["kl_a_to_b"] == pytest.approx(kl(p, q), abs=1e-14)
    assert answer["kl_b_to_a"] == pytest.approx(kl(q, p), abs=1e-14)
    assert answer["js_divergence"] == pytest.approx((kl(p, midpoint) + kl(q, midpoint)) / 2, abs=1e-14)
    assert answer["total_variation"] == pytest.approx(.001, abs=1e-14)
    shifts = {row["token_id"]: row for row in answer["top_shifts"]}
    assert shifts[30]["delta_prob"] == pytest.approx(.001)
    assert shifts[31]["delta_prob"] == pytest.approx(-.001)


def test_intervention_mid_forward_failure_discards_comparison_and_hooks(compare_app, monkeypatch):
    from looking_glass.app_compare import run_compare

    state = compare_app
    model = state.runtime.model
    run_compare(state, request_data())
    before = {name: value.clone() for name, value in model.state_dict().items()}
    original = model.lm_head.forward
    calls = 0

    def fail_null_control(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:  # A, B, then the null intervention control.
            raise RuntimeError("qa intervention control failure")
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(model.lm_head, "forward", fail_null_control)
        with pytest.raises(RuntimeError, match="qa intervention"):
            run_compare(state, request_data(intervention={"target_condition": "b", "layer": 0,
                "site": "block", "token_position": 0, "operation": "zero"}))
    assert state.comparison is None
    assert_no_hooks(model)
    recovered = run_compare(state, request_data())
    assert_controls(recovered, model, before)


@pytest.mark.parametrize("mismatch", ["swapped_ids", "missing_id"])
def test_checkpoint_comparison_rejects_different_output_token_vocabularies(http_app, model_factory,
                                                                       tokenizer, tmp_path, mismatch):
    from looking_glass.app_compare import run_compare

    state, _ = http_app
    model = model_factory("llama")
    first, second = tmp_path / "first", tmp_path / "second"
    for root in (first, second):
        model.save_pretrained(root, safe_serialization=True)
        tokenizer.save_pretrained(root)
    # The prompt tokenizes identically; two other output token IDs change meaning.
    path = second / "tokenizer.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    vocab = saved["model"]["vocab"]
    if mismatch == "swapped_ids":
        vocab["token_7"], vocab["token_8"] = vocab["token_8"], vocab["token_7"]
    else:
        del vocab["token_63"]
    path.write_text(json.dumps(saved), encoding="utf-8")
    state.runtime.load(str(first), device="cpu")
    with pytest.raises(ValueError, match="(?i)token|vocab"):
        run_compare(state, request_data(condition_b={"kind": "checkpoint", "path": str(second)}))
    assert state.comparison is None
    assert_no_hooks(state.runtime.model)
