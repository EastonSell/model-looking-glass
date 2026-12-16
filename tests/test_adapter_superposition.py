"""Offline tiny-model tests for multi-adapter algebraic superposition & linear interference (Task #34)."""
from __future__ import annotations

import copy
import json
import threading
import urllib.request

import pytest
import torch
from safetensors.torch import save_file

from conftest import FAMILIES, assert_no_hooks
from looking_glass import adapter_superposition, app_compare, app_distill
from looking_glass.adapter_superposition import RATIO_EPS, evaluate_superposition, non_additivity_metrics
from looking_glass.app import AppState, create_server
from looking_glass.app_adapters import AdapterManager, validate_recipe
from looking_glass.app_runtime import LocalModelRuntime
from test_jacobian_lens_qwen import build_tiny_model


def _lora_targets(model, family):
    """Return (attn_l0, mlp_l0, attn_l1) with (in_features, out_features) on a >=2-layer tiny model."""
    if family == "gpt2":
        c_attn0 = model.get_submodule("transformer.h.0.attn.c_attn").weight.shape
        c_fc0 = model.get_submodule("transformer.h.0.mlp.c_fc").weight.shape
        c_attn1 = model.get_submodule("transformer.h.1.attn.c_attn").weight.shape
        return [
            ("transformer.h.0.attn.c_attn", int(c_attn0[0]), int(c_attn0[1])),
            ("transformer.h.0.mlp.c_fc", int(c_fc0[0]), int(c_fc0[1])),
            ("transformer.h.1.attn.c_attn", int(c_attn1[0]), int(c_attn1[1])),
        ]
    prefix = "model.language_model.layers" if family in ("qwen2_5_vl", "qwen3_vl") else "model.layers"
    blocks = model.model.language_model.layers if family in ("qwen2_5_vl", "qwen3_vl") else model.model.layers
    q0 = blocks[0].self_attn.q_proj
    up0 = blocks[0].mlp.up_proj
    q1 = blocks[1].self_attn.q_proj
    return [
        (f"{prefix}.0.self_attn.q_proj", q0.in_features, q0.out_features),
        (f"{prefix}.0.mlp.up_proj", up0.in_features, up0.out_features),
        (f"{prefix}.1.self_attn.q_proj", q1.in_features, q1.out_features),
    ]


def make_lora(tmp_path, family, model, *, name, rank=2, seed=11, target_indices=(0, 1, 2), alpha=None):
    """Create a synthetic PEFT safetensors LoRA targeting selected layers/projections."""
    all_targets = _lora_targets(model, family)
    chosen = [all_targets[i] for i in target_indices]
    gen = torch.Generator().manual_seed(seed)
    tensors = {}
    for path, in_w, out_w in chosen:
        a = torch.randn(rank, in_w, generator=gen, dtype=torch.float32) * 0.35
        b = torch.randn(out_w, rank, generator=gen, dtype=torch.float32) * 0.35
        tensors[f"base_model.model.{path}.lora_A.weight"] = a
        tensors[f"base_model.model.{path}.lora_B.weight"] = b
    root = tmp_path / name
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": rank * 2 if alpha is None else alpha,
        "target_modules": sorted({p.rsplit(".", 1)[-1] for p, _, _ in chosen}),
        "bias": "none",
        "fan_in_fan_out": family == "gpt2",
    }
    (root / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    save_file(tensors, str(root / "adapter_model.safetensors"))
    return root


def _merge_recipe_into_copy(model, manager, recipe):
    """Independent oracle: physically merge sum_i alpha_i * dW_i into a deep copy of base weights."""
    merged = copy.deepcopy(model)
    normalized = validate_recipe(recipe, min_terms=1)
    with torch.no_grad():
        for term in normalized:
            scale = term["scale"]
            if not scale:
                continue
            entry = manager._get(term["adapter_id"])
            pairs = entry.pairs if term["rank_slice"] is None else manager._sliced_pairs(entry, tuple(term["rank_slice"]))
            for path, (a, b, multiplier) in pairs.items():
                delta_w = (b.double() @ a.double()) * (multiplier * scale)
                mod = merged.get_submodule(path)
                if type(mod).__name__ == "Conv1D":
                    mod.weight.add_(delta_w.T.to(mod.weight.dtype))
                else:
                    mod.weight.add_(delta_w.to(mod.weight.dtype))
    merged.eval()
    return merged


@pytest.mark.parametrize("family", FAMILIES)
def test_multi_adapter_applied_matches_independent_merged_weights(tmp_path, family):
    model = build_tiny_model(family, num_layers=3, seed=2101)
    root_a = make_lora(tmp_path, family, model, name=f"a-{family}", rank=2, seed=101, target_indices=(0, 1, 2))
    root_b = make_lora(tmp_path, family, model, name=f"b-{family}", rank=2, seed=202, target_indices=(0, 2))
    root_c = make_lora(tmp_path, family, model, name=f"c-{family}", rank=2, seed=303, target_indices=(1, 2))
    manager = AdapterManager()
    ids = torch.tensor([[4, 5, 6, 7, 8]], dtype=torch.int64)
    try:
        manager.load(model, family, str(root_a), device="cpu", adapter_id="a")
        manager.load(model, family, str(root_b), device="cpu", adapter_id="b")
        manager.load(model, family, str(root_c), device="cpu", adapter_id="c")

        recipe = [
            ("a", 0.85),
            ("b", -0.6, [0, 1]),
            ("c", 0.4, [1, 2]),
        ]
        merged = _merge_recipe_into_copy(model, manager, recipe)

        with torch.inference_mode():
            expected_logits = merged(input_ids=ids, use_cache=False).logits
            with manager.applied(model, recipe):
                actual_logits = model(input_ids=ids, use_cache=False).logits
            with manager.applied_many(model, list(reversed(recipe))):
                reversed_logits = model(input_ids=ids, use_cache=False).logits

        torch.testing.assert_close(actual_logits, expected_logits, rtol=5e-5, atol=5e-5)
        torch.testing.assert_close(actual_logits, reversed_logits, rtol=1e-6, atol=1e-6)
        assert_no_hooks(model)
    finally:
        manager.clear()


@pytest.mark.parametrize("family", FAMILIES)
def test_antipodal_and_zero_cancellation_are_exact_and_emit_json_null(tmp_path, family):
    model = build_tiny_model(family, num_layers=2, seed=2202)
    root_a = make_lora(tmp_path, family, model, name=f"antipodal-{family}", rank=2, seed=404)
    manager = AdapterManager()
    ids = torch.tensor([[4, 5, 6, 7]], dtype=torch.int64)
    try:
        manager.load(model, family, str(root_a), device="cpu", adapter_id="a")
        manager.load(model, family, str(root_a), device="cpu", adapter_id="a_twin")

        # 1. Antipodal self-cancellation (+1.25*a - 1.25*a) and twin cancellation (+1*a - 1*a_twin)
        for recipe in ([("a", 1.25), ("a", -1.25)], [("a", 1.0), ("a_twin", -1.0)]):
            with torch.inference_mode():
                base_logits = model(input_ids=ids, use_cache=False).logits
                with manager.applied(model, recipe):
                    comb_logits = model(input_ids=ids, use_cache=False).logits
            torch.testing.assert_close(comb_logits, base_logits, rtol=0.0, atol=0.0)

            rep = evaluate_superposition(model, family, ids, manager, recipe)
            encoded = json.dumps(rep, allow_nan=False)
            decoded = json.loads(encoded)
            assert rep["controls"]["hooks_remaining_before"] == 0
            assert rep["controls"]["hooks_remaining_after"] == 0
            assert rep["controls"]["base_weights_unchanged"] is True
            assert rep["controls"]["adapter_weights_unchanged"] is True

            # Every layer/site has 0 combined delta, 0 linear prediction, 0 residual -> null normalized ratios
            for row in decoded["layer_site_metrics"]:
                assert row["combined_delta_l2"] == 0.0
                assert row["linear_pred_delta_l2"] == 0.0
                assert row["non_additivity_l2"] == 0.0
                assert row["non_additivity_norm_by_linear"] is None
                assert row["non_additivity_norm_by_combined"] is None
                assert row["cosine_actual_vs_linear"] is None
                if row["sum_term_l2"] > RATIO_EPS:
                    assert row["cancellation_ratio"] == 0.0
                    assert row["non_additivity_norm_by_term_sum"] == 0.0
                else:
                    assert row["cancellation_ratio"] is None

            ls = decoded["logit_superposition"]
            assert ls["logit_combined_delta_l2"] == 0.0
            assert ls["logit_linear_pred_delta_l2"] == 0.0
            assert ls["logit_non_additivity_l2"] == 0.0
            assert ls["logit_non_additivity_norm_by_linear"] is None
            assert ls["logit_non_additivity_norm_by_combined"] is None
            assert ls["logit_cosine_actual_vs_linear"] is None
            assert ls["kl_linear_to_combined"] == 0.0
            assert ls["kl_combined_to_linear"] == 0.0
            assert ls["js_linear_vs_combined"] == 0.0
            assert ls["tv_linear_vs_combined"] == 0.0

        # 2. All-zero scales recipe: 0 hooks installed, every ratio is JSON null
        zero_rep = evaluate_superposition(model, family, ids, manager, [("a", 0.0), ("a_twin", 0.0)])
        for row in zero_rep["layer_site_metrics"]:
            assert row["non_additivity_l2"] == 0.0
            assert row["non_additivity_norm_by_linear"] is None
            assert row["non_additivity_norm_by_combined"] is None
            assert row["non_additivity_norm_by_term_sum"] is None
            assert row["cancellation_ratio"] is None
            assert row["cosine_actual_vs_linear"] is None

        # 3. Convex self-partition (+0.4*a + 0.6*a == 1.0*a): exact match to linear prediction
        part_rep = evaluate_superposition(model, family, ids, manager, [("a", 0.4), ("a", 0.6)])
        assert part_rep["forward_count"] == 5  # base + a@1.0 + a@0.4 + a@0.6 + combined
        for row in part_rep["layer_site_metrics"]:
            assert row["non_additivity_l2"] < 1e-5
            if row["linear_pred_delta_l2"] > RATIO_EPS:
                assert row["cosine_actual_vs_linear"] == pytest.approx(1.0, abs=1e-6)
        assert part_rep["logit_superposition"]["kl_linear_to_combined"] < 1e-10
        assert_no_hooks(model)
    finally:
        manager.clear()


@pytest.mark.parametrize("family", FAMILIES)
def test_multi_term_and_decimal_cancellation_exact_across_all_families(tmp_path, family):
    """A + B - A - B and 0.1*A + 0.2*A - 0.3*A merge to exact 0 hooks and emit JSON null ratios."""
    model = build_tiny_model(family, num_layers=2, seed=2250)
    root_a = make_lora(tmp_path, family, model, name=f"cancel-a-{family}", rank=2, seed=411)
    root_b = make_lora(tmp_path, family, model, name=f"cancel-b-{family}", rank=2, seed=412)
    manager = AdapterManager()
    ids = torch.tensor([[4, 5, 6, 7]], dtype=torch.int64)
    try:
        manager.load(model, family, str(root_a), device="cpu", adapter_id="a")
        manager.load(model, family, str(root_b), device="cpu", adapter_id="b")
        recipes = [
            [("a", 1.0), ("b", 1.0), ("a", -1.0), ("b", -1.0)],
            [("a", 0.1), ("a", 0.2), ("a", -0.3)],
        ]
        with torch.inference_mode():
            base_logits = model(input_ids=ids, use_cache=False).logits
        for recipe in recipes:
            with torch.inference_mode(), manager.applied_many(model, recipe):
                comb_logits = model(input_ids=ids, use_cache=False).logits
            torch.testing.assert_close(comb_logits, base_logits, rtol=0.0, atol=0.0)

            rep = evaluate_superposition(model, family, ids, manager, recipe)
            decoded = json.loads(json.dumps(rep, allow_nan=False))
            for row in decoded["layer_site_metrics"]:
                assert row["combined_delta_l2"] == 0.0
                assert row["non_additivity_norm_by_combined"] is None
                assert row["non_additivity_norm_by_linear"] is None
                assert row["interaction_norm_by_combined"] is None
            ls = decoded["logit_superposition"]
            assert ls["logit_combined_delta_l2"] == 0.0
            assert ls["logit_non_additivity_norm_by_combined"] is None
            assert ls["logit_non_additivity_norm_by_linear"] is None
            assert ls["logit_interaction_norm_by_combined"] is None
            assert ls["kl_linear_to_combined"] == 0.0
        assert_no_hooks(model)
    finally:
        manager.clear()


def test_superposition_matches_independent_float64_oracle_and_detects_nonlinearity(tmp_path):
    """Independent float64 verification of layer×site non-additivity and logit/KL deviation."""
    model = build_tiny_model("qwen3", num_layers=3, seed=2303)
    root_a = make_lora(tmp_path, "qwen3", model, name="euphoric", rank=2, seed=501)
    root_b = make_lora(tmp_path, "qwen3", model, name="dysphoric", rank=2, seed=502)
    manager = AdapterManager()
    ids = torch.tensor([[4, 5, 6, 7, 8]], dtype=torch.int64)
    try:
        manager.load(model, "qwen3", str(root_a), device="cpu", adapter_id="euphoric")
        manager.load(model, "qwen3", str(root_b), device="cpu", adapter_id="dysphoric")
        alpha, beta = 1.2, -0.8
        recipe = [{"adapter_id": "euphoric", "scale": alpha}, {"adapter_id": "dysphoric", "scale": beta}]
        report = evaluate_superposition(model, "qwen3", ids, manager, recipe, token_position=3)
        assert report["forward_count"] == 6  # base + euphoric@1 + dysphoric@1 + euphoric@1.2 + dysphoric@-0.8 + combined
        assert report["token_position"] == 3
        assert report["model_dtype"] == "float32"

        # Independent capture via merged models
        m_a = _merge_recipe_into_copy(model, manager, [("euphoric", 1.0)])
        m_b = _merge_recipe_into_copy(model, manager, [("dysphoric", 1.0)])
        m_as = _merge_recipe_into_copy(model, manager, [("euphoric", alpha)])
        m_bs = _merge_recipe_into_copy(model, manager, [("dysphoric", beta)])
        m_ab = _merge_recipe_into_copy(model, manager, recipe)

        def capture_block_and_logits(m):
            saved = {}
            handles = []
            for idx, blk in enumerate(m.model.layers):
                def rec(i):
                    return lambda _mod, _in, out: saved.__setitem__(i, (out if torch.is_tensor(out) else out[0])[0].detach().double())
                handles.append(blk.register_forward_hook(rec(idx)))
            try:
                with torch.inference_mode():
                    logits = m(input_ids=ids, use_cache=False).logits[0, -1].detach().double()
            finally:
                for h in handles:
                    h.remove()
            return saved, logits

        h0, z0 = capture_block_and_logits(model)
        ha, za = capture_block_and_logits(m_a)
        hb, zb = capture_block_and_logits(m_b)
        has, zas = capture_block_and_logits(m_as)
        hbs, zbs = capture_block_and_logits(m_bs)
        hab, zab = capture_block_and_logits(m_ab)

        block_rows = {row["layer"]: row for row in report["layer_site_metrics"] if row["site"] == "block"}
        for layer in range(3):
            dh_comb = hab[layer][3] - h0[layer][3]
            dh_a = ha[layer][3] - h0[layer][3]
            dh_b = hb[layer][3] - h0[layer][3]
            dh_as = has[layer][3] - h0[layer][3]
            dh_bs = hbs[layer][3] - h0[layer][3]
            dh_lin = alpha * dh_a + beta * dh_b
            dh_scaled_sum = dh_as + dh_bs
            res = dh_comb - dh_lin
            scale_nl = dh_scaled_sum - dh_lin
            inter = dh_comb - dh_scaled_sum
            torch.testing.assert_close(scale_nl + inter, res, rtol=1e-12, atol=1e-12)

            row = block_rows[layer]
            assert row["non_additivity_l2"] == pytest.approx(float(res.norm()), rel=1e-4, abs=1e-5)
            assert row["scale_nonlinearity_l2"] == pytest.approx(float(scale_nl.norm()), rel=1e-4, abs=1e-5)
            assert row["interaction_l2"] == pytest.approx(float(inter.norm()), rel=1e-4, abs=1e-5)
            assert row["combined_delta_l2"] == pytest.approx(float(dh_comb.norm()), rel=1e-4, abs=1e-5)
            assert row["linear_pred_delta_l2"] == pytest.approx(float(dh_lin.norm()), rel=1e-4, abs=1e-5)
            assert row["scaled_sum_delta_l2"] == pytest.approx(float(dh_scaled_sum.norm()), rel=1e-4, abs=1e-5)
            assert row["non_additivity_norm_by_linear"] == pytest.approx(
                float(res.norm() / dh_lin.norm()), rel=1e-4, abs=1e-5
            )
            assert row["non_additivity_norm_by_term_sum"] == pytest.approx(
                float(res.norm() / (abs(alpha) * dh_a.norm() + abs(beta) * dh_b.norm())), rel=1e-4, abs=1e-5
            )
            assert row["interaction_norm_by_scaled_sum"] == pytest.approx(
                float(inter.norm() / dh_scaled_sum.norm()), rel=1e-4, abs=1e-5
            )
            # Non-additivity and interaction must be strictly positive and well above float32 rounding floor
            assert row["non_additivity_l2"] > 1e-4
            assert row["interaction_l2"] > 1e-4
            assert row["non_additivity_near_rounding_floor"] is False
            assert row["interaction_near_rounding_floor"] is False

        z_lin = z0 + alpha * (za - z0) + beta * (zb - z0)
        z_scaled_sum = z0 + (zas - z0) + (zbs - z0)
        ls = report["logit_superposition"]
        assert ls["logit_non_additivity_l2"] == pytest.approx(float((zab - z_lin).norm()), rel=1e-4, abs=1e-5)
        assert ls["logit_scale_nonlinearity_l2"] == pytest.approx(float((z_scaled_sum - z_lin).norm()), rel=1e-4, abs=1e-5)
        assert ls["logit_interaction_l2"] == pytest.approx(float((zab - z_scaled_sum).norm()), rel=1e-4, abs=1e-5)
        log_lin = torch.log_softmax(z_lin, -1)
        log_scaled = torch.log_softmax(z_scaled_sum, -1)
        log_comb = torch.log_softmax(zab, -1)
        kl_lc = float((log_lin.exp() * (log_lin - log_comb)).sum())
        kl_sc = float((log_scaled.exp() * (log_scaled - log_comb)).sum())
        assert ls["kl_linear_to_combined"] == pytest.approx(kl_lc, rel=1e-3, abs=1e-6)
        assert ls["kl_scaled_sum_to_combined"] == pytest.approx(kl_sc, rel=1e-3, abs=1e-6)
        assert ls["kl_linear_to_combined"] > 0.0
        assert ls["kl_scaled_sum_to_combined"] > 0.0
        assert ls["js_linear_vs_combined"] > 0.0
        assert ls["tv_linear_vs_combined"] > 0.0
        assert "does not imply linear superposition" in report["note"]
        assert_no_hooks(model)
    finally:
        manager.clear()


def test_scale_nonlinearity_vs_interaction_zero_other_scale_and_unit_reuse(tmp_path):
    """Interaction is exactly 0 when the other adapter's scale is 0; scale_nonlinearity is 0 for A + B."""
    model = build_tiny_model("qwen3", num_layers=3, seed=2310)
    root_a = make_lora(tmp_path, "qwen3", model, name="scale-a", rank=2, seed=511)
    root_b = make_lora(tmp_path, "qwen3", model, name="scale-b", rank=2, seed=512)
    manager = AdapterManager()
    ids = torch.tensor([[4, 5, 6, 7, 8]], dtype=torch.int64)
    try:
        manager.load(model, "qwen3", str(root_a), device="cpu", adapter_id="a")
        manager.load(model, "qwen3", str(root_b), device="cpu", adapter_id="b")

        # 2*A + 0*B and -1*A + 0*B: B does nothing -> interaction == 0 everywhere, residual == scale_nonlinearity
        for alpha in (2.0, -1.0):
            rep = evaluate_superposition(model, "qwen3", ids, manager, [("a", alpha), ("b", 0.0)])
            assert rep["forward_count"] == 5  # base + a@1 + b@1 + a@alpha + combined (0*b reuses base)
            for row in rep["layer_site_metrics"]:
                assert row["interaction_l2"] == 0.0
                assert row["interaction_max_abs"] == 0.0
                assert row["scale_nonlinearity_l2"] == pytest.approx(row["non_additivity_l2"], rel=1e-12, abs=1e-12)
            last_blk = [r for r in rep["layer_site_metrics"] if r["layer"] == 2 and r["site"] == "block"][0]
            assert last_blk["scale_nonlinearity_l2"] > 1e-4
            ls = rep["logit_superposition"]
            assert ls["logit_interaction_l2"] == 0.0
            assert ls["kl_scaled_sum_to_combined"] == 0.0
            assert ls["js_scaled_sum_vs_combined"] == 0.0
            assert ls["tv_scaled_sum_vs_combined"] == 0.0
            assert ls["logit_scale_nonlinearity_l2"] == pytest.approx(ls["logit_non_additivity_l2"], rel=1e-12, abs=1e-12)

        # A + B: both scales == 1.0 -> reuses 1.0 runs (4 forwards), scale_nonlinearity == 0 everywhere
        rep_add = evaluate_superposition(model, "qwen3", ids, manager, [("a", 1.0), ("b", 1.0)])
        assert rep_add["forward_count"] == 4
        for row in rep_add["layer_site_metrics"]:
            assert row["scale_nonlinearity_l2"] == 0.0
            assert row["interaction_l2"] == pytest.approx(row["non_additivity_l2"], rel=1e-12, abs=1e-12)
        assert rep_add["logit_superposition"]["logit_scale_nonlinearity_l2"] == 0.0
        assert rep_add["logit_superposition"]["kl_linear_to_scaled_sum"] == 0.0

        # A - B: reuses A@1.0 (5 forwards), separates B's scale nonlinearity from cross-adapter interaction
        rep_sub = evaluate_superposition(model, "qwen3", ids, manager, [("a", 1.0), ("b", -1.0)])
        assert rep_sub["forward_count"] == 5
        last_sub = [r for r in rep_sub["layer_site_metrics"] if r["layer"] == 2 and r["site"] == "block"][0]
        assert last_sub["scale_nonlinearity_l2"] > 1e-4
        assert last_sub["interaction_l2"] > 1e-4

        # Order-invariant recipe_weights_hash: A - B == -B + A
        h_ab = manager.recipe_weights_hash([("a", 1.0), ("b", -1.0)], min_terms=2)
        h_ba = manager.recipe_weights_hash([("b", -1.0), ("a", 1.0)], min_terms=2)
        h_diff = manager.recipe_weights_hash([("a", 1.0), ("b", 1.0)], min_terms=2)
        assert h_ab == h_ba
        assert h_ab != h_diff
        assert_no_hooks(model)
    finally:
        manager.clear()


def test_bf16_linear_oproj_reports_dtype_and_flags_rounding_floor(tmp_path):
    """Low-precision bf16 rounding noise on a strictly linear o_proj edit is flagged via rounding_scale_l2."""
    model_fp32 = build_tiny_model("qwen3", num_layers=2, seed=2320)
    model_bf16 = copy.deepcopy(model_fp32).to(torch.bfloat16)
    o0 = model_fp32.model.layers[0].self_attn.o_proj
    path = "model.layers.0.self_attn.o_proj"

    def make_small_oproj_lora(name, seed):
        gen = torch.Generator().manual_seed(seed)
        a = torch.randn(2, o0.in_features, generator=gen, dtype=torch.float32) * 0.08
        b = torch.randn(o0.out_features, 2, generator=gen, dtype=torch.float32) * 0.08
        root = tmp_path / name
        root.mkdir(parents=True, exist_ok=True)
        cfg = {
            "peft_type": "LORA",
            "r": 2,
            "lora_alpha": 2,
            "target_modules": ["o_proj"],
            "bias": "none",
        }
        (root / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
        save_file(
            {
                f"base_model.model.{path}.lora_A.weight": a,
                f"base_model.model.{path}.lora_B.weight": b,
            },
            str(root / "adapter_model.safetensors"),
        )
        return root

    root_a = make_small_oproj_lora("oproj-a", 801)
    root_b = make_small_oproj_lora("oproj-b", 802)
    ids = torch.tensor([[4, 5, 6, 7]], dtype=torch.int64)

    mgr_fp32, mgr_bf16 = AdapterManager(), AdapterManager()
    try:
        mgr_fp32.load(model_fp32, "qwen3", str(root_a), device="cpu", adapter_id="a")
        mgr_fp32.load(model_fp32, "qwen3", str(root_b), device="cpu", adapter_id="b")
        mgr_bf16.load(model_bf16, "qwen3", str(root_a), device="cpu", adapter_id="a")
        mgr_bf16.load(model_bf16, "qwen3", str(root_b), device="cpu", adapter_id="b")

        rep_fp32 = evaluate_superposition(model_fp32, "qwen3", ids, mgr_fp32, [("a", 1.0), ("b", 1.0)], layers=[0], sites=["attention"])
        rep_bf16 = evaluate_superposition(model_bf16, "qwen3", ids, mgr_bf16, [("a", 1.0), ("b", 1.0)], layers=[0], sites=["attention"])

        assert rep_fp32["model_dtype"] == "float32"
        assert rep_bf16["model_dtype"] == "bfloat16"
        assert rep_bf16["model_dtype_eps"] == pytest.approx(float(torch.finfo(torch.bfloat16).eps))

        row_fp32 = rep_fp32["layer_site_metrics"][0]
        row_bf16 = rep_bf16["layer_site_metrics"][0]
        assert row_fp32["activation_dtype"] == "float32"
        assert row_bf16["activation_dtype"] == "bfloat16"
        assert row_bf16["rounding_scale_l2"] == pytest.approx(
            float(torch.finfo(torch.bfloat16).eps) * row_bf16["base_norm_l2"]
        )
        assert row_bf16["rounding_scale_l2"] > 1000.0 * row_fp32["rounding_scale_l2"]
        # Layer 0 attention output is strictly linear in o_proj; bf16 rounding residual is flagged near floor.
        assert row_bf16["non_additivity_l2"] > 0.0
        assert row_bf16["non_additivity_near_rounding_floor"] is True
        assert row_bf16["interaction_near_rounding_floor"] is True
        assert rep_bf16["logit_superposition"]["logit_dtype"] == "bfloat16"
        assert rep_bf16["logit_superposition"]["logit_rounding_scale_l2"] > 0.0
        assert_no_hooks(model_fp32)
        assert_no_hooks(model_bf16)
    finally:
        mgr_fp32.clear()
        mgr_bf16.clear()


def test_non_additivity_unit_oracle_ratio_boundary():
    """Direct numeric oracle checking RATIO_EPS null threshold."""
    eps_vec = torch.tensor([1e-13, 0.0], dtype=torch.float64)
    metrics = non_additivity_metrics(eps_vec, [eps_vec, eps_vec], [1.0, -1.0])
    assert metrics["non_additivity_norm_by_linear"] is None
    assert metrics["non_additivity_norm_by_combined"] is None
    assert metrics["non_additivity_norm_by_term_sum"] is None
    assert metrics["cancellation_ratio"] is None
    assert metrics["cosine_actual_vs_linear"] is None

    v1 = torch.tensor([3.0, 0.0], dtype=torch.float64)
    v2 = torch.tensor([0.0, 4.0], dtype=torch.float64)
    # Combined = (3, 4) + (0, 5) = (3, 9), linear = (3, 4) => residual = (0, 5), norm 5
    m2 = non_additivity_metrics(torch.tensor([3.0, 9.0]), [v1, v2], [1.0, 1.0])
    assert m2["linear_pred_delta_l2"] == pytest.approx(5.0)
    assert m2["non_additivity_l2"] == pytest.approx(5.0)
    assert m2["non_additivity_norm_by_linear"] == pytest.approx(1.0)
    assert m2["sum_term_l2"] == pytest.approx(7.0)
    assert m2["non_additivity_norm_by_term_sum"] == pytest.approx(5.0 / 7.0)
    assert m2["pairwise_term_cosines"][0]["unit_cosine"] == pytest.approx(0.0)


def test_error_paths_hook_cleanup_immutability_and_repeated_swaps(tmp_path, monkeypatch):
    model = build_tiny_model("llama", num_layers=2, seed=2404)
    other = build_tiny_model("llama", num_layers=2, seed=2405)
    root_a = make_lora(tmp_path, "llama", model, name="err-a", rank=2, seed=601)
    root_b = make_lora(tmp_path, "llama", model, name="err-b", rank=2, seed=602)
    manager = AdapterManager()
    ids = torch.tensor([[4, 5, 6, 7]], dtype=torch.int64)
    try:
        manager.load(model, "llama", str(root_a), device="cpu", adapter_id="a")
        manager.load(model, "llama", str(root_b), device="cpu", adapter_id="b")
        before_state = {k: v.clone() for k, v in model.state_dict().items()}
        before_a = {k: (a.clone(), b.clone()) for k, (a, b, _) in manager._get("a").pairs.items()}
        before_b = {k: (a.clone(), b.clone()) for k, (a, b, _) in manager._get("b").pairs.items()}

        # 1. Exception inside applied_many body removes all hooks cleanly
        with pytest.raises(RuntimeError, match="boom"):
            with manager.applied_many(model, [("a", 1.0), ("b", -1.0)]):
                raise RuntimeError("boom")
        assert_no_hooks(model)

        # 2. Mid-forward exception inside evaluate_superposition removes all hooks cleanly
        calls = {"n": 0}
        real_forward = model.model.layers[-1].forward

        def fail_third(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] >= 3:
                raise RuntimeError("injected forward failure")
            return real_forward(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(model.model.layers[-1], "forward", fail_third)
            with pytest.raises(RuntimeError, match="injected forward failure"):
                evaluate_superposition(model, "llama", ids, manager, [("a", 1.0), ("b", -0.5)])
        assert_no_hooks(model)

        # 3. Pre-installed hooks rejected before running evaluate_superposition
        with manager.applied(model, "a", 1.0):
            with pytest.raises(ValueError, match="0 pre-installed forward hooks"):
                evaluate_superposition(model, "llama", ids, manager, [("a", 1.0), ("b", -1.0)])
        assert_no_hooks(model)

        # 4. Validation errors
        with pytest.raises(ValueError, match="2 to 8"):
            evaluate_superposition(model, "llama", ids, manager, [("a", 1.0)])
        with pytest.raises(ValueError, match="per-adapter scale"):
            with manager.applied(model, [("a", 1.0), ("b", 1.0)], scale=0.5):
                pass
        with pytest.raises(ValueError, match="another loaded base model"):
            with manager.applied_many(other, [("a", 1.0), ("b", 1.0)]):
                pass
        with pytest.raises(ValueError, match="unknown adapter_id"):
            with manager.applied_many(model, [("a", 1.0), ("missing", 1.0)]):
                pass

        # 5. Repeated swap loop leaves 0 hooks and unchanged tensors
        for step in range(25):
            s1 = (step % 5 - 2) * 0.25
            s2 = ((step + 2) % 5 - 2) * 0.25
            with torch.inference_mode(), manager.applied(model, [("a", s1), ("b", s2)]):
                out = model(input_ids=ids, use_cache=False).logits
                assert torch.isfinite(out).all()
            assert_no_hooks(model)

        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, before_state[name], rtol=0.0, atol=0.0)
        for name, (a, b, _) in manager._get("a").pairs.items():
            torch.testing.assert_close(a, before_a[name][0], rtol=0.0, atol=0.0)
            torch.testing.assert_close(b, before_a[name][1], rtol=0.0, atol=0.0)
        for name, (a, b, _) in manager._get("b").pairs.items():
            torch.testing.assert_close(a, before_b[name][0], rtol=0.0, atol=0.0)
            torch.testing.assert_close(b, before_b[name][1], rtol=0.0, atol=0.0)
    finally:
        manager.clear()


def test_compare_lens_sweep_triad_and_http_superposition_end_to_end(tmp_path, model_factory, tokenizer):
    source = model_factory("qwen2")
    checkpoint = tmp_path / "ckpt-qwen2"
    source.save_pretrained(checkpoint, safe_serialization=True)
    tokenizer.save_pretrained(checkpoint)
    root_a = make_lora(tmp_path, "qwen2", source, name="euphoric", rank=2, seed=701)
    root_b = make_lora(tmp_path, "qwen2", source, name="dysphoric", rank=2, seed=702)

    runtime = LocalModelRuntime(max_model_bytes=16 * 1024**2)
    state = AppState(
        runtime=runtime,
        export_root=tmp_path / "exports",
        download_root=tmp_path / "downloads",
        lens_root=tmp_path / "lenses",
        max_model_bytes=16 * 1024**2,
    )
    server = create_server(state, port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        state.post("load", {"path": str(checkpoint), "device": "cpu", "mode": "capture"})
        runtime.load_adapter(str(root_a), adapter_id="euphoric", label="Euphoric")
        runtime.load_adapter(str(root_b), adapter_id="dysphoric", label="Dysphoric")

        recipe_cond = {
            "kind": "adapter_recipe",
            "adapters": [
                {"adapter_id": "euphoric", "scale": 1.0},
                {"adapter_id": "dysphoric", "scale": -1.0},
            ],
        }

        # 1. Single-adapter Compare still works unchanged
        single_cmp = app_compare.run_compare(state, {
            "prompt": "hello world test",
            "condition_a": {"kind": "base"},
            "condition_b": {"kind": "adapter", "adapter_id": "euphoric", "scale": 1.0},
        })
        assert single_cmp["controls"]["hooks_remaining_after"] == 0
        assert single_cmp["controls"]["base_weights_unchanged"] is True

        # 2. Multi-adapter Compare + Diff Logit Lens + stale invalidation on constituent unload
        cmp_res = app_compare.run_compare(state, {
            "prompt": "hello world test",
            "condition_a": {"kind": "base"},
            "condition_b": recipe_cond,
        })
        assert cmp_res["condition_b"]["kind"] == "adapter_recipe"
        assert "Euphoric" in cmp_res["condition_b"]["label"]
        assert "Dysphoric" in cmp_res["condition_b"]["label"]
        assert cmp_res["controls"]["hooks_remaining_before"] == 0
        assert cmp_res["controls"]["hooks_remaining_after"] == 0
        assert cmp_res["controls"]["base_weights_unchanged"] is True

        lens_res = app_distill.run_lens(state, {"compare_id": cmp_res["compare_id"], "top_k": 3})
        assert lens_res["consistency"]["a_max_abs_logit_delta"] < 1e-4
        assert lens_res["consistency"]["b_max_abs_logit_delta"] < 1e-4

        # 3. Causal Patching Sweep with adapter_recipe condition
        sweep_res = app_distill.run_sweep(state, {
            "prompt": "hello world test",
            "condition_a": {"kind": "base"},
            "condition_b": recipe_cond,
            "target_condition": "a",
            "sites": ["block"],
        })
        assert sweep_res["controls"]["hooks_remaining_after"] == 0
        assert sweep_res["controls"]["null_edit_max_abs_logit_delta"] == 0.0

        # 4. Triad with anchor=base and conditions=[euphoric, dysphoric, euphoric - dysphoric]
        triad_res = app_distill.run_triad(state, {
            "prompt": "hello world test",
            "anchor": {"kind": "base"},
            "conditions": [
                {"kind": "adapter", "adapter_id": "euphoric", "scale": 1.0},
                {"kind": "adapter", "adapter_id": "dysphoric", "scale": 1.0},
                recipe_cond,
            ],
            "sites": ["block"],
        })
        assert len(triad_res["outputs"]) == 3
        assert triad_res["controls"]["hooks_remaining_after"] == 0

        # 5. Live loopback HTTP POST /api/compare/superposition
        payload = json.dumps({
            "prompt": "hello world test",
            "adapters": [
                {"adapter_id": "euphoric", "scale": 1.0},
                {"adapter_id": "dysphoric", "scale": -1.0},
            ],
            "sites": ["attention", "mlp", "block"],
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/compare/superposition",
            data=payload,
            headers={"Content-Type": "application/json", "X-MLG-Token": state.token},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            assert resp.status == 200
            sup = json.loads(resp.read().decode("utf-8"))
        assert sup["format"] == "model-looking-glass-adapter-superposition-v1"
        assert sup["forward_count"] == 5  # base + euphoric@1 + dysphoric@1 + dysphoric@-1 + combined
        assert sup["controls"]["hooks_remaining_before"] == 0
        assert sup["controls"]["hooks_remaining_after"] == 0
        assert sup["controls"]["base_weights_unchanged"] is True
        assert sup["controls"]["adapter_weights_unchanged"] is True
        assert len(sup["layer_site_metrics"]) == 2 * 3
        assert sup["logit_superposition"]["kl_linear_to_combined"] >= 0.0
        assert sup["logit_superposition"]["kl_scaled_sum_to_combined"] >= 0.0

        # 5b. Byte budget accounts for extra scaled runs: A - B (5 fwds) rejected when only 4.5 fwds fit, A + B (4 fwds) fits
        width = runtime.model.config.hidden_size
        seq_len = len(sup["tokens"])
        per_fwd_bytes = 2 * 3 * seq_len * width * 4
        orig_max_bytes = state.max_trace_bytes
        try:
            retained = sum((store.summary() or {}).get("total_bytes", 0) for store in (state.store, state.experiment_store))
            state.max_trace_bytes = retained + state.reference.total_bytes + int(4.5 * per_fwd_bytes)
            with pytest.raises(ValueError, match="activation bytes"):
                app_distill.run_superposition(state, {
                    "prompt": "hello world test",
                    "adapters": [{"adapter_id": "euphoric", "scale": 1.0}, {"adapter_id": "dysphoric", "scale": -1.0}],
                    "sites": ["attention", "mlp", "block"],
                })
            ok_add = app_distill.run_superposition(state, {
                "prompt": "hello world test",
                "adapters": [{"adapter_id": "euphoric", "scale": 1.0}, {"adapter_id": "dysphoric", "scale": 1.0}],
                "sites": ["attention", "mlp", "block"],
            })
            assert ok_add["forward_count"] == 4
        finally:
            state.max_trace_bytes = orig_max_bytes

        # 6. Unloading one constituent adapter invalidates the recipe comparison in run_lens
        runtime.unload_adapter("dysphoric")
        with pytest.raises(ValueError, match="stale"):
            app_distill.run_lens(state, {"compare_id": cmp_res["compare_id"]})
        assert_no_hooks(runtime.model)
    finally:
        server.shutdown()
        server.server_close()
        runtime.unload()
