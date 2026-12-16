"""Phase 2 engines: adapter X-ray, rank_slice, differential lens, sweep, triad and search fallback."""
import json

import numpy as np
import pytest
import torch

from conftest import FAMILIES, assert_no_hooks
from phase2_oracles import (dense_overlap, dense_rank_slice, dense_spectrum, dense_update, distribution_pair,
                            drift_geometry, raw_dla, restoration_pct)
from test_adapter_lifecycle import target
from test_phase2_oracles import manual_patch_forward, norm_numpy

PROMPT = "hello world test"
BASE = {"kind": "base"}


def lora(name="qa", **extra):
    return {"kind": "adapter", "adapter_id": name, **extra}


def tensors(module, seed, rank=3, inputs=32, outputs=32, size=.3):
    generator = torch.Generator().manual_seed(seed)
    return {f"base_model.model.{module}.lora_A.weight": torch.randn(rank, inputs, generator=generator) * size,
            f"base_model.model.{module}.lora_B.weight": torch.randn(outputs, rank, generator=generator) * size}


@pytest.fixture
def lab(http_app, tmp_path, model_factory, tokenizer, lora_factory):
    """A loaded tiny checkpoint plus adapters written from explicit tensors."""
    state, request = http_app

    class Lab:
        runtime = state.runtime

        def base(self, family="qwen3", name="base"):
            model = model_factory(family)
            model.save_pretrained(tmp_path / name)
            tokenizer.save_pretrained(tmp_path / name)
            if name == "base":
                state.runtime.load(str(tmp_path / name), device="cpu", mode="capture")
            return str(tmp_path / name)

        def adapter(self, name, weights, rank=3, alpha=6):
            root, _, _ = lora_factory(name, rank=rank, alpha=alpha, tensors=weights)
            state.runtime.load_adapter(str(root), adapter_id=name)

        def standard(self, family="qwen3"):
            self.base(family)
            module, _, outputs = target(state.runtime.model, family)
            for name, seed in (("qa", 1), ("qb", 2)):
                self.adapter(name, tensors(module, seed, outputs=outputs))

        def post(self, path, data, expected=200):
            status, body, _ = request("POST", path, data)
            assert status == expected, body
            if state.runtime.model is not None:
                assert_no_hooks(state.runtime.model)
            return json.loads(body, parse_constant=lambda value: pytest.fail("nonfinite JSON " + value))

        def compare(self, a=BASE, b=None, **extra):
            return self.post("/api/compare", {"prompt": PROMPT, "condition_a": a, "condition_b": b or lora(), **extra})
    lab = Lab()
    lab.state = state
    return lab


def dense(runtime, name, path):
    a, b, multiplier = runtime.adapters._get(name).pairs[path]
    return dense_update(a.numpy(), b.numpy(), multiplier)


# --- Adapter X-ray and rank_slice -------------------------------------------------------------

Q0, DOWN1 = "model.layers.0.self_attn.q_proj", "model.layers.1.mlp.down_proj"


def test_adapter_xray_matches_dense_svd(lab):
    lab.base("qwen2")
    lab.adapter("qa", {**tensors(Q0, 1), **tensors(DOWN1, 2, inputs=64)})
    lab.adapter("qb", {**tensors(Q0, 3), **tensors(DOWN1, 4, inputs=64)})
    answer = lab.post("/api/adapters/analyze", {"adapter_id": "qa", "compare_adapter_id": "qb", "top_k_sv": 3})
    assert [(m["path"], m["layer"], m["proj"], m["rank"]) for m in answer["modules"]] == [
        (Q0, 0, "q_proj", 3), (DOWN1, 1, "down_proj", 3)]
    energy = 0
    for row in answer["modules"]:
        expected = dense_spectrum(dense(lab.runtime, "qa", row["path"]), 3)
        for key in ("frobenius_norm", "effective_rank", "energy_top1", "energy_top4"):
            assert row[key] == pytest.approx(expected[key], rel=1e-10), key
        np.testing.assert_allclose(row["top_singular_values"], expected["top_singular_values"], rtol=1e-10)
        energy += expected["frobenius_norm"] ** 2
    assert answer["summary"]["total_frobenius"] == pytest.approx(energy ** .5)
    assert sum(answer["summary"]["module_energy"].values()) == pytest.approx(1)
    for row in answer["comparison"]["modules"]:
        expected = dense_overlap(dense(lab.runtime, "qa", row["path"]), dense(lab.runtime, "qb", row["path"]))
        for key, value in expected.items():
            assert row[key] == pytest.approx(value, abs=1e-10), key
    assert "weight-update alignment" in answer["comparison"]["note"]


def test_adapter_xray_zero_update_is_null_and_unshared_modules_are_listed(lab):
    lab.base("qwen2")
    zero = tensors(Q0, 1)
    zero[f"base_model.model.{Q0}.lora_B.weight"].zero_()
    lab.adapter("qa", {**zero, **tensors(DOWN1, 2, inputs=64)})
    lab.adapter("qb", tensors(Q0, 3))
    answer = lab.post("/api/adapters/analyze", {"adapter_id": "qa", "compare_adapter_id": "qb"})
    row, pair = answer["modules"][0], answer["comparison"]["modules"][0]
    assert row["frobenius_norm"] == 0
    assert row["effective_rank"] is row["energy_top1"] is row["energy_top4"] is None
    assert pair["frobenius_cosine"] is pair["norm_ratio"] is pair["subspace_overlap_u"] is None
    assert answer["comparison"]["only_in_first"] == [DOWN1] and answer["comparison"]["only_in_second"] == []


@pytest.mark.parametrize("data", [{}, {"adapter_id": "no"}, {"adapter_id": "qa", "top_k_sv": 33},
                                  {"adapter_id": "qa", "top_k_sv": True}, {"adapter_id": "qa", "x": 1}])
def test_adapter_xray_rejects_invalid_requests(lab, data):
    lab.standard()
    lab.post("/api/adapters/analyze", data, 400)


@pytest.mark.parametrize("bounds", [(0, 1), (1, 3), (0, 3)])
def test_rank_slice_matches_truncated_dense_update(lab, bounds):
    lab.standard()
    manager, model = lab.runtime.adapters, lab.runtime.model
    before = {k: v.clone() for k, v in model.state_dict().items()}
    a, b, multiplier = manager._get("qa").pairs[Q0]
    kept = a.clone(), b.clone()
    layer, x = model.get_submodule(Q0), torch.randn(1, 4, 32)
    with torch.inference_mode(), manager.applied(model, "qa", 2.0, rank_slice=bounds):
        got = layer(x) - torch.nn.functional.linear(x, layer.weight, layer.bias)
    expected = x[0].double().numpy() @ (2 * dense_rank_slice(dense_update(a, b, multiplier), *bounds)).T
    np.testing.assert_allclose(got[0].numpy(), expected, atol=1e-5)
    assert torch.equal(a, kept[0]) and torch.equal(b, kept[1])
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert_no_hooks(model)


@pytest.mark.parametrize("bounds", [[0, 4], [1, 1], [2, 1], [-1, 1], [0], [False, 1], [0, 1.5], "01"])
def test_rank_slice_rejects_invalid_bounds(lab, bounds):
    lab.standard()
    error = lab.post("/api/compare", {"prompt": PROMPT, "condition_a": BASE,
                                      "condition_b": lora(rank_slice=bounds)}, 400)
    assert "rank_slice" in error["error"]


def test_complementary_rank_slices_in_compare(lab):
    lab.standard()
    full = lab.compare(b=lora(rank_slice=[0, 3]))
    assert full["condition_b"]["rank_slice"] == [0, 3]
    assert lab.compare(a=lora(), b=lora(rank_slice=[0, 3]))["logit_shift"]["total_variation"] < 1e-6
    assert lab.compare(a=lora(), b=lora(rank_slice=[0, 1]))["logit_shift"]["total_variation"] > 1e-6


# --- Differential lens ------------------------------------------------------------------------

@pytest.mark.parametrize("family", FAMILIES)
def test_lens_matches_dense_readout_and_model_output(lab, monkeypatch, family):
    from looking_glass.app_lens import decoder_modules

    lab.standard(family)
    compared = lab.compare(a=lora("qa"), b=lora("qb", scale=-1.5))
    model, saved = lab.runtime.model, lab.state.comparison
    with monkeypatch.context() as patch:
        patch.setattr(model, "forward", lambda *_, **__: pytest.fail("the lens must not run the model"))
        status = lab.post("/api/compare/lens", {"compare_id": compared["compare_id"], "top_k": 4,
                                                "pinned_token_ids": [7, 40], "resolve_text": "world"})
    norm, head, _ = decoder_modules(model, family)
    weight = head.weight.detach().double().numpy()
    assert [row["layer"] for row in status["layers"]] == [0, 1]
    for row in status["layers"]:
        vector = {s: {site: saved[s][(row["layer"], site)][-1].numpy() for site in ("attention", "mlp", "block")} for s in "ab"}
        logits = {s: norm_numpy(vector[s]["block"][None], norm, family)[0] @ weight.T for s in "ab"}
        expected = distribution_pair(logits["a"], logits["b"])
        for key in ("kl_a_to_b", "kl_b_to_a", "js_divergence", "total_variation", "a_entropy", "b_entropy"):
            assert row[key] == pytest.approx(expected[key], abs=1e-6), key
        for pinned in row["pinned"]:
            token = pinned["token_id"]
            assert (pinned["a_rank"], pinned["b_rank"]) == (expected["a_rank"][token], expected["b_rank"][token])
            assert pinned["b_prob"] == pytest.approx(expected["b_prob"][token], abs=1e-7)
            assert pinned["delta_logit"] == pytest.approx(expected["delta_logit"][token], abs=2e-6)
        assert [t["token_id"] for t in row["a_top"]] == np.argsort(-logits["a"])[:4].tolist()
        order = np.argsort(expected["delta_logit"])
        assert [t["token_id"] for t in row["delta_top_suppressed"]] == order[:4].tolist()
        assert [t["token_id"] for t in row["delta_top_promoted"]] == order[::-1][:4].tolist()
        shown = {t["token_id"] for t in row["pinned"] + row["delta_top_promoted"] + row["delta_top_suppressed"]}
        assert shown <= {t["token_id"] for t in row["dla"]}
        for site in ("attention", "mlp"):
            reference = raw_dla(vector["b"][site].astype(float) - vector["a"][site], weight)
            for token in row["dla"]:
                assert token[site] == pytest.approx(reference[token["token_id"]], abs=1e-10)
    for key in ("kl_a_to_b", "kl_b_to_a", "js_divergence", "total_variation"):
        assert status["layers"][-1][key] == pytest.approx(compared["logit_shift"][key], abs=1e-9)
    assert status["consistency"]["a_max_abs_logit_delta"] < 1e-6
    assert status["consistency"]["b_max_abs_logit_delta"] < 1e-6
    assert status["dla_mode"] == "raw_unembed_projection" and "nonlinear" in status["dla_normalization_note"]
    assert status["resolved"][0]["token_id"] == 5


def test_lens_without_components_and_for_identical_conditions(lab):
    lab.standard()
    compared = lab.compare(b=BASE, targets=["block"], layers=[0])
    answer = lab.post("/api/compare/lens", {"compare_id": compared["compare_id"], "position": 1})
    row = answer["layers"][0]
    assert answer["position"] == 1 and answer["consistency"] is None
    assert row["js_divergence"] == row["total_variation"] == 0
    assert row["delta_top_promoted"] == row["delta_top_suppressed"] == [] and row["dla"] is None


def test_lens_uses_each_checkpoints_own_readout(lab, tmp_path, model_factory, tokenizer):
    lab.standard()
    other = model_factory("qwen3")
    other.lm_head.weight.data.mul_(1.7)
    other.save_pretrained(tmp_path / "other")
    tokenizer.save_pretrained(tmp_path / "other")
    compared = lab.compare(b={"kind": "checkpoint", "path": str(tmp_path / "other")})
    answer = lab.post("/api/compare/lens", {"compare_id": compared["compare_id"]})
    assert answer["layers"][-1]["kl_a_to_b"] == pytest.approx(compared["logit_shift"]["kl_a_to_b"], abs=1e-9)
    assert compared["logit_shift"]["kl_a_to_b"] > 0


def test_lens_rejects_stale_or_unusable_comparisons(lab):
    lab.standard()
    compared = lab.compare()
    good = {"compare_id": compared["compare_id"]}
    for bad in ({"compare_id": "x"}, {}, {**good, "position": 3}, {**good, "top_k": 11}, {**good, "z": 1},
                {**good, "pinned_token_ids": [64]}, {**good, "pinned_token_ids": [1, 1]}):
        lab.post("/api/compare/lens", bad, 400)
    lab.post("/api/compare/lens", good)
    lab.post("/api/adapters/unload", {"adapter_id": "qa"})
    lab.adapter("qa", tensors(DOWN1, 9, inputs=64))  # Same ID, different weights.
    assert "stale" in lab.post("/api/compare/lens", good, 400)["error"]
    compared = lab.compare(targets=["mlp"])
    assert "block" in lab.post("/api/compare/lens", {"compare_id": compared["compare_id"]}, 400)["error"]


# --- Causal sweep -----------------------------------------------------------------------------

def modules_for(model):
    return {(layer, site): getattr(block, {"attention": "self_attn", "mlp": "mlp"}.get(site, ""), block)
            for layer, block in enumerate(model.model.layers) for site in ("attention", "mlp", "block")}


@pytest.mark.parametrize("cumulative", [False, True])
@pytest.mark.parametrize("side", ["a", "b"])
def test_sweep_matches_manual_patched_forwards(lab, side, cumulative):
    lab.standard()
    model, adapters = lab.runtime.model, lab.runtime.adapters
    ids, names = lab.runtime.tokenizer(PROMPT, return_tensors="pt")["input_ids"], {"a": "qa", "b": "qb"}
    donor = "b" if side == "a" else "a"
    clean = {}
    for key, name in names.items():
        # manual_patch_forward asserts zero hooks, so use merged copies instead of scoped adapters.
        import copy
        merged = copy.deepcopy(model)
        merged.get_submodule(Q0).weight.data.add_(torch.tensor(dense(lab.runtime, name, Q0), dtype=torch.float32))
        clean[key] = merged, *manual_patch_forward(merged, ids, modules_for(merged))
    answer = lab.post("/api/compare/sweep", {"prompt": PROMPT, "condition_a": lora("qa"), "condition_b": lora("qb"),
        "target_condition": side, "sites": ["attention", "mlp", "block"], "cumulative": cumulative})
    assert answer["controls"] == {"hooks_remaining_before": 0, "hooks_remaining_after": 0, "base_weights_unchanged": True,
                                  "token_ids_aligned": True, "null_edit_max_abs_logit_delta": 0, "restored_max_abs_logit_delta": 0}
    target_model, before, _ = clean[side]
    _, donor_logits, vectors = clean[donor]
    baseline = distribution_pair(before, donor_logits)
    assert answer["baseline"]["js_divergence"] == pytest.approx(baseline["js_divergence"], abs=1e-7)
    assert [(p["layer"], p["site"]) for p in answer["points"]] == [(l, s) for l in (0, 1) for s in ("attention", "mlp", "block")]
    top = int(np.argmax(donor_logits))
    assert answer["top_token"]["token_id"] == top
    for point in answer["points"]:
        layers = range(point["layer"] + 1) if cumulative else [point["layer"]]
        after, _ = manual_patch_forward(target_model, ids, modules_for(target_model),
                                        replacements={(l, point["site"]): vectors[(l, point["site"])] for l in layers})
        to_donor, change = distribution_pair(after, donor_logits), distribution_pair(before, after)
        assert point["kl_to_donor"] == pytest.approx(to_donor["kl_a_to_b"], abs=1e-7)
        assert point["kl_before_after"] == pytest.approx(change["kl_a_to_b"], abs=1e-7)
        assert point["js_to_donor"] == pytest.approx(to_donor["js_divergence"], abs=1e-7)
        assert point["tv_to_donor"] == pytest.approx(to_donor["total_variation"], abs=1e-7)
        assert point["js_restoration_pct"] == pytest.approx(
            restoration_pct(baseline["js_divergence"], to_donor["js_divergence"]), abs=.1)
        assert point["top_token_delta_prob"] == pytest.approx(change["b_prob"][top] - change["a_prob"][top], abs=1e-7)
    assert answer["points"][-1]["js_restoration_pct"] == pytest.approx(100, abs=.1)


def test_sweep_keeps_negative_restoration_and_nulls_zero_baseline(lab):
    lab.standard()
    data = {"prompt": PROMPT, "condition_a": BASE, "condition_b": lora(), "target_condition": "a", "layers": [1]}
    worse = lab.post("/api/compare/sweep", {**data, "alpha": -3.0})["points"][0]
    assert worse["js_restoration_pct"] < 0 and worse["tv_restoration_pct"] < 0
    same = lab.post("/api/compare/sweep", {**data, "condition_b": BASE})["points"][0]
    assert same["edit_l2"] == 0 and same["js_restoration_pct"] is same["tv_restoration_pct"] is None


@pytest.mark.parametrize("change", [{"max_points": 1}, {"max_points": 49}, {"max_points": 0}, {"target_condition": "c"},
    {"sites": ["head"]}, {"sites": []}, {"layers": [2]}, {"token_position": 3}, {"token_position": -1}, {"cumulative": 1},
    {"alpha": "1"}, {"prompt": ""}, {"x": 1}])
def test_sweep_rejects_invalid_requests(lab, change):
    lab.standard()
    data = {"prompt": PROMPT, "condition_a": BASE, "condition_b": lora(), "target_condition": "a"}
    lab.post("/api/compare/sweep", {**data, **change}, 400)
    lab.post("/api/compare/sweep", data)


def test_sweep_failure_removes_hooks_and_keeps_earlier_comparison(lab, monkeypatch):
    lab.standard()
    compared, model, calls = lab.compare(), lab.runtime.model, []
    original = model.lm_head.forward

    def fail(*args):
        calls.append(1)
        if len(calls) == 4:
            raise RuntimeError("qa failure")
        return original(*args)
    data = {"prompt": PROMPT, "condition_a": BASE, "condition_b": lora(), "target_condition": "a"}
    with monkeypatch.context() as patch:
        patch.setattr(model.lm_head, "forward", fail)
        lab.post("/api/compare/sweep", data, 500)
    lab.post("/api/compare/sweep", data)
    lab.post("/api/compare/lens", {"compare_id": compared["compare_id"]})


# --- Triad ------------------------------------------------------------------------------------

def test_triad_matches_dense_geometry(lab):
    lab.standard()
    conditions = [lora("qa"), lora("qb"), lora("qa", scale=-2.0), lora("qa", scale=0)]
    answer = lab.post("/api/compare/triad", {"prompt": PROMPT, "anchor": BASE, "conditions": conditions,
                                             "sites": ["block", "mlp"], "token_position": 1})
    hidden, logits = [], []
    for condition in conditions:
        shift = lab.compare(b=condition)["logit_shift"]
        logits.append(shift)
        hidden.append({k: v[1].double().numpy() for k, v in lab.state.comparison["b"].items()})
        anchor = {k: v[1].double().numpy() for k, v in lab.state.comparison["a"].items()}
    assert [(r["layer"], r["site"]) for r in answer["geometry"]] == [(0, "mlp"), (0, "block"), (1, "mlp"), (1, "block")]
    for row in answer["geometry"]:
        key = row["layer"], row["site"]
        for item in row["conditions"]:
            assert item["l2_from_anchor"] == pytest.approx(np.linalg.norm(hidden[item["index"]][key] - anchor[key]), abs=1e-12)
        assert len(row["pairs"]) == 12
        for pair in row["pairs"]:
            expected = drift_geometry(anchor[key], hidden[pair["teacher"]][key], hidden[pair["student"]][key])
            for name in ("alignment_cosine", "transfer_ratio", "orthogonal_drift_frac"):
                assert pair[name] == (None if expected[name] is None else pytest.approx(expected[name], abs=1e-9)), name
            if 3 in (pair["teacher"], pair["student"]):
                assert pair["alignment_cosine"] is None
    for item, shift in zip(answer["outputs"], logits):
        assert item["js_divergence"] == pytest.approx(shift["js_divergence"], abs=1e-12)
        assert item["kl_anchor_to_condition"] == pytest.approx(shift["kl_a_to_b"], abs=1e-12)
    assert answer["controls"]["base_weights_unchanged"] and answer["controls"]["hooks_remaining_after"] == 0


def test_triad_trajectory_is_the_exact_three_dimensional_svd(lab):
    lab.standard()
    answer = lab.post("/api/compare/triad", {"prompt": PROMPT, "anchor": BASE, "conditions": [lora("qa"), lora("qb")]})
    rows = []
    for condition in (BASE, lora("qa"), lora("qb")):
        lab.compare(b=condition)
        rows += [lab.state.comparison["b"][(layer, "block")][-1].double().numpy() for layer in (0, 1)]
    matrix = np.array(rows)
    matrix -= matrix.mean(axis=0)
    u, s, _ = np.linalg.svd(matrix, full_matrices=False)
    path = answer["trajectory_3d"][0]
    assert [(p["condition"], p["layer"]) for p in path["points"]] == [(c, l) for c in (None, 0, 1) for l in (0, 1)]
    got = np.array([[p["x"], p["y"], p["z"]] for p in path["points"]])
    np.testing.assert_allclose(got @ got.T, (u[:, :3] * s[:3] ** 2) @ u[:, :3].T, atol=1e-9)
    np.testing.assert_allclose(path["explained_variance"], s[:3] ** 2 / sum(s ** 2), atol=1e-12)


def test_triad_with_no_drift_is_null_and_finite(lab):
    lab.standard()
    answer = lab.post("/api/compare/triad", {"prompt": PROMPT, "anchor": BASE, "conditions": [BASE, BASE], "layers": [0]})
    assert answer["geometry"][0]["pairs"][0]["transfer_ratio"] is None
    assert answer["trajectory_3d"][0]["explained_variance"] is None
    assert all(p["x"] == p["y"] == p["z"] == 0 for p in answer["trajectory_3d"][0]["points"])


@pytest.mark.parametrize("change", [{"conditions": [BASE]}, {"conditions": [BASE] * 8}, {"anchor": None}, {"sites": ["x"]},
                                    {"layers": [5]}, {"token_position": 9}, {"x": 1}])
def test_triad_rejects_invalid_requests(lab, change):
    lab.standard()
    lab.post("/api/compare/triad", {"prompt": PROMPT, "anchor": BASE, "conditions": [lora("qa"), lora("qb")], **change}, 400)


# --- Dataset search fallback ------------------------------------------------------------------

def hub(total, *, fail=503):
    from urllib.parse import parse_qs, urlsplit

    from looking_glass import app_hf_bridge as bridge
    calls = []

    def get(url, token):
        path, query = urlsplit(url).path, parse_qs(urlsplit(url).query)
        calls.append(path)
        if path == "/search":
            raise bridge.HFStatusError(fail, "Hugging Face returned HTTP")
        start, count = int(query["offset"][0]), int(query["length"][0])
        assert count <= 100
        return json.dumps({"num_rows_total": total, "rows": [
            {"row_idx": i, "row": {"prompt": f"row {i}", "answer": 'said "Yes"' if i % 10 == 0 else "no"}}
            for i in range(start, min(total, start + count))]}).encode()
    return bridge.HFBridge(get=get, vault=lambda: None, environ={}), calls


def test_search_503_scans_a_bounded_window():
    source, calls = hub(8725)
    page = source.dataset("qa/traces", "solved", "train", offset=2, limit=3, q='said "yes"')
    assert page["search_mode"] == "local_window_fallback" and page["scanned_rows"] == 500
    assert page["total"] == 50 and page["dataset_rows"] == 8725 and page["search_complete"] is False
    assert [item["id"] for item in page["items"]] == ["20", "30", "40"]
    assert calls == ["/search"] + ["/rows"] * 5
    small, calls = hub(120)
    page = small.dataset("qa/traces", "solved", "train", q="yes")
    assert page["scanned_rows"] == 120 and page["search_complete"] is True and calls.count("/rows") == 2


def test_search_does_not_fall_back_for_other_errors():
    source, calls = hub(120, fail=403)
    with pytest.raises(ValueError):
        source.dataset("qa/traces", "solved", "train", q="yes")
    assert calls == ["/search"]


def test_http_503_is_typed(monkeypatch):
    from urllib.error import HTTPError

    from looking_glass import app_hf_bridge as bridge

    class Opener:
        def open(self, request, timeout):
            raise HTTPError(request.full_url, 503, "busy", {}, None)
    monkeypatch.setattr(bridge, "build_opener", lambda *_: Opener())
    with pytest.raises(bridge.HFStatusError, match="HTTP 503") as caught:
        bridge.http_get("https://datasets-server.huggingface.co/search?q=x", "hf_" + "S" * 30)
    assert caught.value.code == 503 and "SSSS" not in str(caught.value)
