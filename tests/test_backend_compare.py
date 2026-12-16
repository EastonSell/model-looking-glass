"""Comparison engine: numerics, interventions, controls and the HTTP contract."""
import json

import pytest
import torch

from conftest import FAMILIES, assert_no_hooks
from test_adapter_lifecycle import target


@pytest.fixture
def compare_app(http_app, tmp_path, model_factory, tokenizer, lora_factory):
    state, request = http_app

    def prepare(family):
        source = model_factory(family)
        checkpoint = tmp_path / "base"
        source.save_pretrained(checkpoint)
        tokenizer.save_pretrained(checkpoint)
        name, _, width = target(source, family)
        root, _, _ = lora_factory(module=name, out_features=width)
        state.runtime.load(str(checkpoint), device="cpu")
        status, body, _ = request("POST", "/api/adapters/load", {"path_or_repo": str(root), "adapter_id": "qa"})
        assert status == 200, body
        return checkpoint
    return state, request, prepare


def post(request, data, expected=200):
    status, body, _ = request("POST", "/api/compare", {"prompt": "hello world test", **data})
    assert status == expected, body
    return json.loads(body)


BASE, LORA = {"kind": "base"}, {"kind": "adapter", "adapter_id": "qa", "scale": 2.0}


@pytest.mark.parametrize("family", FAMILIES)
def test_base_vs_adapter_and_detail(compare_app, family):
    state, request, prepare = compare_app
    prepare(family)
    answer = post(request, {"condition_a": BASE, "condition_b": LORA, "max_new_tokens": 3})
    assert answer["controls"] == {"hooks_remaining_before": 0, "hooks_remaining_after": 0,
                                  "base_weights_unchanged": True, "token_ids_aligned": True}
    assert len(answer["layer_diffs"]) == 6
    assert max(row["l2_diff"] for row in answer["layer_diffs"]) > 0
    assert answer["logit_shift"]["kl_a_to_b"] > 0
    assert 1 <= len(answer["condition_b"]["generated_token_ids"]) <= 3
    assert_no_hooks(state.runtime.model)
    row = next(r for r in answer["layer_diffs"] if (r["layer"], r["site"]) == (1, "block"))
    status, body, _ = request("GET", f"/api/compare/detail?compare_id={answer['compare_id']}&layer=1&site=block&position=2&offset=30&limit=8")
    detail = json.loads(body)
    assert status == 200 and [f["index"] for f in detail["features"]] == [30, 31]
    assert detail["stats"]["l2_diff"] == pytest.approx(row["per_position"][2]["l2_diff"])


@pytest.mark.parametrize("family", FAMILIES)
def test_identical_conditions_are_exactly_equal(compare_app, family):
    _, request, prepare = compare_app
    prepare(family)
    answer = post(request, {"condition_a": BASE, "condition_b": {**LORA, "scale": 0}})
    assert all(row["l2_diff"] == 0 and row["cosine_sim"] == 1 for row in answer["layer_diffs"])
    assert answer["logit_shift"]["total_variation"] == 0


@pytest.mark.parametrize("side", ["a", "b"])
def test_full_final_block_patch_recovers_other_condition(compare_app, side):
    _, request, prepare = compare_app
    prepare("qwen3")
    edit = {"target_condition": side, "layer": 1, "site": "block", "token_position": 2, "operation": "patch_from_other"}
    # The edited site is deliberately outside the displayed layers.
    result = post(request, {"condition_a": BASE, "condition_b": LORA, "layers": [0], "intervention": edit})
    experiment = result["intervention_result"]
    assert result["layers"] == [0]
    assert experiment["edit_l2"] > 0
    assert experiment["logit_shift"]["total_variation"] == pytest.approx(result["logit_shift"]["total_variation"])
    assert experiment["shift_to_other_condition"]["total_variation"] == pytest.approx(0, abs=1e-7)
    assert experiment["controls"] == {"null_edit_max_abs_logit_delta": 0, "restored_max_abs_logit_delta": 0}


@pytest.mark.parametrize("change,delta", [({"operation": "add", "feature_index": 3, "value": 2.0}, 2.0),
                                          ({"operation": "patch_from_other", "alpha": 0.0}, 0.0)])
def test_edit_size_matches_request(compare_app, change, delta):
    _, request, prepare = compare_app
    prepare("gpt2")
    edit = {"target_condition": "b", "layer": 0, "site": "mlp", "token_position": 0, **change}
    result = post(request, {"condition_a": BASE, "condition_b": LORA, "intervention": edit})
    assert result["intervention_result"]["edit_l2"] == pytest.approx(delta, abs=1e-6)


def test_checkpoint_vs_checkpoint_and_mismatch(compare_app, tmp_path, model_factory, tokenizer):
    state, request, prepare = compare_app
    prepare("qwen2")
    owner = state.runtime.model
    changed = model_factory("qwen2")
    changed.model.layers[0].mlp.down_proj.weight.data.mul_(1.5)
    for name, model in (("other", changed), ("llama", model_factory("llama"))):
        model.save_pretrained(tmp_path / name)
        tokenizer.save_pretrained(tmp_path / name)
    result = post(request, {"condition_a": BASE, "condition_b": {"kind": "checkpoint", "path": str(tmp_path / "other")}})
    rows = {(r["layer"], r["site"]): r["l2_diff"] for r in result["layer_diffs"]}
    assert rows[(0, "attention")] == 0 and rows[(0, "mlp")] > 0
    assert state.runtime.model is owner and len(state.runtime.adapters) == 1
    error = post(request, {"condition_a": BASE, "condition_b": {"kind": "checkpoint", "path": str(tmp_path / "llama")}}, 400)
    assert "share model family" in error["error"]
    assert state.comparison is None  # The failed run retired the earlier result.


@pytest.mark.parametrize("change", [
    {"layers": [9]}, {"layers": []}, {"targets": ["head"]}, {"max_new_tokens": 65}, {"unknown": 1},
    {"condition_b": {"kind": "adapter", "adapter_id": "missing"}},
    {"intervention": {"target_condition": "a", "layer": 0, "site": "mlp", "token_position": 99, "operation": "zero"}},
    {"intervention": {"target_condition": "a", "layer": 0, "site": "mlp", "token_position": 0, "operation": "add", "value": 1}},
    {"intervention": {"target_condition": "a", "layer": 0, "site": "mlp", "token_position": 0, "operation": "replace",
                      "feature_index": 1, "value": 1e39}},
])
def test_invalid_requests_leave_no_hooks_or_quarantine(compare_app, change):
    state, request, prepare = compare_app
    prepare("llama")
    post(request, {"condition_a": BASE, "condition_b": LORA, **change}, 400)
    assert_no_hooks(state.runtime.model)
    post(request, {"condition_a": BASE, "condition_b": LORA})


def test_active_adapter_capture_matches_compare_and_ends_old_binding(compare_app):
    state, request, prepare = compare_app
    prepare("llama")
    state.post("run", {"prompt": "hello world test", "settings": {"max_new_tokens": 1}})
    assert state._intervention_status()[0]
    status, _, _ = request("POST", "/api/adapters/activate", {"adapter_id": "qa", "scale": 2.0})
    assert status == 200 and not state._intervention_status()[0]
    run = state.runtime.run("hello world test", {"max_new_tokens": 1, "layers": [1], "targets": ["block"]})
    assert run["adapter"]["adapter_id"] == "qa"
    post(request, {"condition_a": BASE, "condition_b": LORA})
    assert torch.equal(run["events"][0].value[0], state.comparison["b"][(1, "block")])


def test_budget_is_enforced_before_running(compare_app):
    state, request, prepare = compare_app
    prepare("gpt2")
    state.max_trace_bytes = 1024
    assert "activation bytes" in post(request, {"condition_a": BASE, "condition_b": LORA}, 400)["error"]


@pytest.mark.parametrize("family", FAMILIES)
def test_capture_maps_layers_and_lens_matches_model_output(compare_app, family):
    state, _, prepare = compare_app
    prepare(family)
    run = state.post("run", {"prompt": "hello world test", "settings": {"max_new_tokens": 1}})
    lens = state.post("lens", {"capture_id": run["capture_id"]})
    assert lens["consistency"]["matches"]
    assert state.store.layer_map()["unmapped_events"] == 0
