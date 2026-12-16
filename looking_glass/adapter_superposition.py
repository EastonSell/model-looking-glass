"""Multi-adapter algebraic superposition and non-additivity diagnostics (Task #34).

Composes ``k >= 2`` loaded LoRA adapters simultaneously on one base model with signed
scalar weights ``[(adapter_id_i, alpha_i[, rank_slice_i]), ...]`` without mutating
base or adapter weights, and measures:

- Layer x site activation superposition non-additivity:
    ``r = dh(sum_i alpha_i A_i) - sum_i alpha_i dh(A_i)``
  and its exact vector decomposition ``r = scale_nonlinearity + interaction``:
    ``scale_nonlinearity = sum_i [dh(alpha_i A_i) - alpha_i dh(A_i)]``
    ``interaction        = dh(sum_i alpha_i A_i) - sum_i dh(alpha_i A_i)``
  (absolute and normalized ratios, returning ``None`` / JSON ``null`` whenever the
  denominator is ``<= 1e-12``), plus cancellation ratios, cosines, pairwise constituent
  cosines, and dtype-aware rounding-floor guides ``eps(dtype) * ||h_base||``.
- Full-vocabulary float64 logit and probability divergence (KL, JS, TV) comparing the
  actual composed output against both the unit-scale linear prediction
  ``z_base + sum_i alpha_i (z(A_i) - z_base)`` and the individually-scaled sum
  ``z_base + sum_i (z(alpha_i A_i) - z_base)``.

Linear addition in LoRA weight space does not imply linear superposition in activations
or logits because of attention softmax, normalization, and MLP nonlinearities; all
metrics are reported as diagnostics rather than assuming linearity.
"""
from __future__ import annotations

import torch

from .app_adapters import validate_recipe
from .app_compare import (
    SharedPrompt,
    _admit,
    _index,
    distribution_metrics,
    format_recipe_label,
    parse_layers,
    parse_sites,
    require,
    token_rank,
    weight_checksum,
)
from .jacobian_lens import FAMILIES as JLENS_FAMILIES, model_fingerprint
from .qwen_trace import (
    ROLES,
    boundary_hooks,
    capture_tensor,
    count_forward_hooks,
    decoder_forward,
    decoder_layout,
)

RATIO_EPS = 1e-12
ROUNDING_FLAG_FACTOR = 4.0
TOP_TOKENS = 10
TOP_SHIFTS = 20

SUPERPOSITION_NOTE = (
    "Linear addition in LoRA weight space (sum_i alpha_i * dW_i) does not imply linear "
    "superposition in activations or logits because of attention softmax, normalization, "
    "and MLP nonlinearities. Total non-additivity r = dh(sum alpha_i A_i) - sum alpha_i dh(A_i) "
    "decomposes as vectors into single-adapter scale nonlinearity "
    "sum_i [dh(alpha_i A_i) - alpha_i dh(A_i)] plus cross-adapter interaction "
    "dh(sum alpha_i A_i) - sum_i dh(alpha_i A_i). Ratios whose denominator is <= 1e-12 are "
    "reported as null. Per-row rounding_scale_l2 = eps(dtype) * ||base|| and "
    "*_near_rounding_floor flags (residual <= 4 * rounding_scale_l2) are rough low-precision "
    "guides rather than strict bounds."
)


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _dtype_eps(dtype: torch.dtype) -> float:
    return float(torch.finfo(dtype).eps)


def _rounding_scale(base_norm: float, dtype: torch.dtype) -> float:
    return float(_dtype_eps(dtype) * float(base_norm))


def _near_rounding_floor(residual_l2: float, rounding_scale: float,
                         factor: float = ROUNDING_FLAG_FACTOR) -> bool:
    return bool(residual_l2 > 0.0 and rounding_scale > 0.0 and residual_l2 <= factor * rounding_scale)


def _ratio(numerator: float, denominator: float):
    return float(numerator / denominator) if denominator > RATIO_EPS else None


def _cosine(a: torch.Tensor, b: torch.Tensor):
    a_flat = a.double().reshape(-1)
    b_flat = b.double().reshape(-1)
    norm_a = float(a_flat.norm())
    norm_b = float(b_flat.norm())
    if min(norm_a, norm_b) <= RATIO_EPS:
        return None
    return max(-1.0, min(1.0, float(a_flat @ b_flat) / (norm_a * norm_b)))


def non_additivity_metrics(combined_delta: torch.Tensor, term_deltas: list[torch.Tensor],
                           scales: list[float], *,
                           scaled_term_deltas: list[torch.Tensor] | None = None,
                           base_norm: float | None = None,
                           dtype: torch.dtype | None = None) -> dict:
    """Float64 superposition non-additivity, scale-nonlinearity, and interaction statistics."""
    comb = combined_delta.double().reshape(-1)
    terms = [t.double().reshape(-1) for t in term_deltas]
    linear_pred = torch.zeros_like(comb)
    for scale, delta in zip(scales, terms):
        linear_pred = linear_pred + float(scale) * delta

    if scaled_term_deltas is None:
        scaled_terms = [float(scale) * delta for scale, delta in zip(scales, terms)]
    else:
        scaled_terms = [t.double().reshape(-1) for t in scaled_term_deltas]
    scaled_sum = torch.zeros_like(comb)
    for delta in scaled_terms:
        scaled_sum = scaled_sum + delta

    residual = comb - linear_pred
    scale_nl = scaled_sum - linear_pred
    interaction = comb - scaled_sum

    non_add_l2 = float(residual.norm())
    max_abs_res = float(residual.abs().max()) if residual.numel() else 0.0
    scale_nl_l2 = float(scale_nl.norm())
    scale_nl_max_abs = float(scale_nl.abs().max()) if scale_nl.numel() else 0.0
    inter_l2 = float(interaction.norm())
    inter_max_abs = float(interaction.abs().max()) if interaction.numel() else 0.0

    comb_l2 = float(comb.norm())
    lin_l2 = float(linear_pred.norm())
    scaled_sum_l2 = float(scaled_sum.norm())
    term_l2s = [float(abs(float(scale)) * delta.norm()) for scale, delta in zip(scales, terms)]
    sum_term_l2 = float(sum(term_l2s))
    scaled_term_l2s = [float(delta.norm()) for delta in scaled_terms]
    sum_scaled_term_l2 = float(sum(scaled_term_l2s))

    pairs = []
    for i in range(len(terms)):
        for j in range(i + 1, len(terms)):
            pairs.append({
                "i": i,
                "j": j,
                "unit_cosine": _cosine(terms[i], terms[j]),
                "signed_cosine": _cosine(float(scales[i]) * terms[i], float(scales[j]) * terms[j]),
                "scaled_cosine": _cosine(scaled_terms[i], scaled_terms[j]),
            })

    out = {
        "non_additivity_l2": non_add_l2,
        "max_abs_residual": max_abs_res,
        "combined_delta_l2": comb_l2,
        "linear_pred_delta_l2": lin_l2,
        "sum_term_l2": sum_term_l2,
        "term_delta_l2": term_l2s,
        "non_additivity_norm_by_linear": _ratio(non_add_l2, lin_l2),
        "non_additivity_norm_by_combined": _ratio(non_add_l2, comb_l2),
        "non_additivity_norm_by_term_sum": _ratio(non_add_l2, sum_term_l2),
        "cancellation_ratio": _ratio(comb_l2, sum_term_l2),
        "cosine_actual_vs_linear": _cosine(comb, linear_pred),
        "scaled_sum_delta_l2": scaled_sum_l2,
        "sum_scaled_term_l2": sum_scaled_term_l2,
        "scaled_term_delta_l2": scaled_term_l2s,
        "scale_nonlinearity_l2": scale_nl_l2,
        "scale_nonlinearity_max_abs": scale_nl_max_abs,
        "scale_nonlinearity_norm_by_linear": _ratio(scale_nl_l2, lin_l2),
        "scale_nonlinearity_norm_by_term_sum": _ratio(scale_nl_l2, sum_term_l2),
        "interaction_l2": inter_l2,
        "interaction_max_abs": inter_max_abs,
        "interaction_norm_by_scaled_sum": _ratio(inter_l2, scaled_sum_l2),
        "interaction_norm_by_combined": _ratio(inter_l2, comb_l2),
        "interaction_norm_by_scaled_term_sum": _ratio(inter_l2, sum_scaled_term_l2),
        "interaction_cancellation_ratio": _ratio(comb_l2, sum_scaled_term_l2),
        "cosine_actual_vs_scaled_sum": _cosine(comb, scaled_sum),
        "pairwise_term_cosines": pairs,
    }
    if base_norm is not None and dtype is not None:
        rscale = _rounding_scale(base_norm, dtype)
        out["base_norm_l2"] = float(base_norm)
        out["rounding_scale_l2"] = rscale
        out["non_additivity_near_rounding_floor"] = _near_rounding_floor(non_add_l2, rscale)
        out["scale_nonlinearity_near_rounding_floor"] = _near_rounding_floor(scale_nl_l2, rscale)
        out["interaction_near_rounding_floor"] = _near_rounding_floor(inter_l2, rscale)
    return out


def logit_non_additivity_metrics(base_logits: torch.Tensor, combined_logits: torch.Tensor,
                                 term_logits: list[torch.Tensor], scales: list[float],
                                 label_fn=None, *,
                                 scaled_term_logits: list[torch.Tensor] | None = None,
                                 logit_dtype: torch.dtype | None = None) -> dict:
    """Full-vocabulary float64 logit & distribution deviation from linear and scaled-sum predictions."""
    label = label_fn if callable(label_fn) else (lambda token_id: f"<{token_id}>")
    z0 = base_logits.double().reshape(-1)
    z_comb = combined_logits.double().reshape(-1)
    term_deltas = [z.double().reshape(-1) - z0 for z in term_logits]
    if scaled_term_logits is None:
        scaled_term_deltas = [float(scale) * delta for scale, delta in zip(scales, term_deltas)]
    else:
        scaled_term_deltas = [z.double().reshape(-1) - z0 for z in scaled_term_logits]

    comb_delta = z_comb - z0
    lin_delta = torch.zeros_like(z0)
    for scale, delta in zip(scales, term_deltas):
        lin_delta = lin_delta + float(scale) * delta
    scaled_sum_delta = torch.zeros_like(z0)
    for delta in scaled_term_deltas:
        scaled_sum_delta = scaled_sum_delta + delta

    z_lin = z0 + lin_delta
    z_scaled_sum = z0 + scaled_sum_delta

    eff_dtype = logit_dtype if logit_dtype is not None else base_logits.dtype
    vec = non_additivity_metrics(
        comb_delta,
        term_deltas,
        scales,
        scaled_term_deltas=scaled_term_deltas,
        base_norm=float(z0.norm()),
        dtype=eff_dtype,
    )
    div_lin_comb, log_lin, log_comb = distribution_metrics(z_lin, z_comb)
    div_scaled_comb, log_scaled, _ = distribution_metrics(z_scaled_sum, z_comb)
    div_lin_scaled, _, _ = distribution_metrics(z_lin, z_scaled_sum)
    div_base_comb, log_base, _ = distribution_metrics(z0, z_comb)
    div_base_lin, _, _ = distribution_metrics(z0, z_lin)
    div_base_scaled, _, _ = distribution_metrics(z0, z_scaled_sum)

    p_base, p_lin, p_scaled, p_comb = log_base.exp(), log_lin.exp(), log_scaled.exp(), log_comb.exp()

    def top(logits, logs, probs):
        ids = torch.topk(logits, min(TOP_TOKENS, logits.numel())).indices.tolist()
        return [{
            "token_id": i,
            "text": label(i),
            "logit": float(logits[i]),
            "logprob": float(logs[i]),
            "prob": float(probs[i]),
            "rank": n + 1,
        } for n, i in enumerate(ids)]

    prob_res = p_comb - p_lin
    top_dev = []
    for i in torch.topk(prob_res.abs(), min(TOP_SHIFTS, prob_res.numel())).indices.tolist():
        top_dev.append({
            "token_id": i,
            "text": label(i),
            "base_logit": float(z0[i]),
            "linear_logit": float(z_lin[i]),
            "scaled_sum_logit": float(z_scaled_sum[i]),
            "combined_logit": float(z_comb[i]),
            "delta_logit_from_linear": float(z_comb[i] - z_lin[i]),
            "delta_logit_from_scaled_sum": float(z_comb[i] - z_scaled_sum[i]),
            "base_prob": float(p_base[i]),
            "linear_prob": float(p_lin[i]),
            "scaled_sum_prob": float(p_scaled[i]),
            "combined_prob": float(p_comb[i]),
            "delta_prob_from_linear": float(prob_res[i]),
            "delta_prob_from_scaled_sum": float(p_comb[i] - p_scaled[i]),
            "linear_rank": token_rank(z_lin, i),
            "scaled_sum_rank": token_rank(z_scaled_sum, i),
            "combined_rank": token_rank(z_comb, i),
        })

    return {
        "logit_dtype": _dtype_name(eff_dtype),
        "logit_base_norm_l2": vec["base_norm_l2"],
        "logit_rounding_scale_l2": vec["rounding_scale_l2"],
        "logit_non_additivity_l2": vec["non_additivity_l2"],
        "logit_non_additivity_max_abs": vec["max_abs_residual"],
        "logit_non_additivity_near_rounding_floor": vec["non_additivity_near_rounding_floor"],
        "logit_combined_delta_l2": vec["combined_delta_l2"],
        "logit_linear_pred_delta_l2": vec["linear_pred_delta_l2"],
        "logit_sum_term_l2": vec["sum_term_l2"],
        "logit_term_delta_l2": vec["term_delta_l2"],
        "logit_non_additivity_norm_by_linear": vec["non_additivity_norm_by_linear"],
        "logit_non_additivity_norm_by_combined": vec["non_additivity_norm_by_combined"],
        "logit_non_additivity_norm_by_term_sum": vec["non_additivity_norm_by_term_sum"],
        "logit_cancellation_ratio": vec["cancellation_ratio"],
        "logit_cosine_actual_vs_linear": vec["cosine_actual_vs_linear"],
        "logit_scaled_sum_delta_l2": vec["scaled_sum_delta_l2"],
        "logit_sum_scaled_term_l2": vec["sum_scaled_term_l2"],
        "logit_scaled_term_delta_l2": vec["scaled_term_delta_l2"],
        "logit_scale_nonlinearity_l2": vec["scale_nonlinearity_l2"],
        "logit_scale_nonlinearity_max_abs": vec["scale_nonlinearity_max_abs"],
        "logit_scale_nonlinearity_norm_by_linear": vec["scale_nonlinearity_norm_by_linear"],
        "logit_scale_nonlinearity_norm_by_term_sum": vec["scale_nonlinearity_norm_by_term_sum"],
        "logit_scale_nonlinearity_near_rounding_floor": vec["scale_nonlinearity_near_rounding_floor"],
        "logit_interaction_l2": vec["interaction_l2"],
        "logit_interaction_max_abs": vec["interaction_max_abs"],
        "logit_interaction_norm_by_scaled_sum": vec["interaction_norm_by_scaled_sum"],
        "logit_interaction_norm_by_combined": vec["interaction_norm_by_combined"],
        "logit_interaction_norm_by_scaled_term_sum": vec["interaction_norm_by_scaled_term_sum"],
        "logit_interaction_cancellation_ratio": vec["interaction_cancellation_ratio"],
        "logit_cosine_actual_vs_scaled_sum": vec["cosine_actual_vs_scaled_sum"],
        "logit_interaction_near_rounding_floor": vec["interaction_near_rounding_floor"],
        "kl_linear_to_combined": div_lin_comb["kl_a_to_b"],
        "kl_combined_to_linear": div_lin_comb["kl_b_to_a"],
        "js_linear_vs_combined": div_lin_comb["js_divergence"],
        "tv_linear_vs_combined": div_lin_comb["total_variation"],
        "kl_scaled_sum_to_combined": div_scaled_comb["kl_a_to_b"],
        "kl_combined_to_scaled_sum": div_scaled_comb["kl_b_to_a"],
        "js_scaled_sum_vs_combined": div_scaled_comb["js_divergence"],
        "tv_scaled_sum_vs_combined": div_scaled_comb["total_variation"],
        "kl_linear_to_scaled_sum": div_lin_scaled["kl_a_to_b"],
        "kl_scaled_sum_to_linear": div_lin_scaled["kl_b_to_a"],
        "js_linear_vs_scaled_sum": div_lin_scaled["js_divergence"],
        "tv_linear_vs_scaled_sum": div_lin_scaled["total_variation"],
        "combined_vs_base": {
            "kl_base_to_combined": div_base_comb["kl_a_to_b"],
            "kl_combined_to_base": div_base_comb["kl_b_to_a"],
            "js_divergence": div_base_comb["js_divergence"],
            "total_variation": div_base_comb["total_variation"],
        },
        "linear_vs_base": {
            "kl_base_to_linear": div_base_lin["kl_a_to_b"],
            "kl_linear_to_base": div_base_lin["kl_b_to_a"],
            "js_divergence": div_base_lin["js_divergence"],
            "total_variation": div_base_lin["total_variation"],
        },
        "scaled_sum_vs_base": {
            "kl_base_to_scaled_sum": div_base_scaled["kl_a_to_b"],
            "kl_scaled_sum_to_base": div_base_scaled["kl_b_to_a"],
            "js_divergence": div_base_scaled["js_divergence"],
            "total_variation": div_base_scaled["total_variation"],
        },
        "base_top_tokens": top(z0, log_base, p_base),
        "linear_top_tokens": top(z_lin, log_lin, p_lin),
        "scaled_sum_top_tokens": top(z_scaled_sum, log_scaled, p_scaled),
        "combined_top_tokens": top(z_comb, log_comb, p_comb),
        "top_non_additivity_tokens": top_dev,
    }


def _capture_forward(model, family, ids, mask, points, adapter_ctx):
    """Run one uncached inference forward under ``adapter_ctx`` and capture ``points`` + final logits."""
    layout = decoder_layout(model, family)
    saved = {}
    dtypes = {}

    def recorder(point):
        def hook(_module, _inputs, output):
            value = capture_tensor(output)[0][0]
            dtypes[point] = value.dtype
            saved[point] = value.detach().to("cpu", torch.float32, copy=True)
        return hook

    hooks = [(layout.path(*point), recorder(point)) for point in points]
    with torch.inference_mode(), adapter_ctx:
        with boundary_hooks(model, hooks):
            output = decoder_forward(model, ids, mask, last_only=True, use_cache=False)
        logit_dtype = output.logits.dtype
        logits = output.logits[0, -1].detach().to("cpu", torch.float64, copy=True)
    require(bool(torch.isfinite(logits).all()) and all(bool(torch.isfinite(v).all()) for v in saved.values()),
            "The model produced nonfinite values during superposition evaluation")
    if len(saved) != len(points):
        raise RuntimeError("a selected decoder boundary did not run during superposition evaluation")
    return {"hidden": saved, "logits": logits, "dtypes": dtypes, "logit_dtype": logit_dtype}


def _planned_forward_count(normalized: list[dict]) -> int:
    """Exact number of forward passes needed for ``normalized`` (reusing base for 0.0 and unit runs for 1.0)."""
    unique_constituents = {
        (term["adapter_id"], tuple(term["rank_slice"]) if term["rank_slice"] is not None else None)
        for term in normalized
    }
    extra_scaled = {
        (term["adapter_id"], tuple(term["rank_slice"]) if term["rank_slice"] is not None else None, term["scale"])
        for term in normalized
        if term["scale"] not in (0.0, 1.0)
    }
    return len(unique_constituents) + len(extra_scaled) + 2


def evaluate_superposition(model, family, input_ids, adapter_manager, recipe, *,
                           attention_mask=None, layers=None, sites=ROLES,
                           token_position=None, label_fn=None) -> dict:
    """Offline Python API for multi-adapter algebraic superposition & non-additivity diagnostics.

    Runs ``base``, each unique unit-scale constituent ``(adapter_id, rank_slice)`` at scale 1.0,
    each unique non-unit/non-zero scaled constituent ``(adapter_id, rank_slice, alpha_i)``
    (reusing base for ``alpha_i == 0`` and unit runs for ``alpha_i == 1``), and the simultaneous
    composed recipe ``sum_i alpha_i A_i`` without mutating base or adapter weights, verifying
    0 leaked hooks and unchanged tensors.
    """
    require(adapter_manager is not None, "adapter_manager is required")
    layout = decoder_layout(model, family)
    normalized = adapter_manager.check_recipe(model, recipe, min_terms=2)
    require(count_forward_hooks(model) == 0,
            "evaluate_superposition requires 0 pre-installed forward hooks on the model")
    require(torch.is_tensor(input_ids) and input_ids.dtype == torch.int64
            and input_ids.ndim == 2 and input_ids.shape[0] == 1 and input_ids.shape[1] >= 1,
            "input_ids must be an int64 tensor of shape [1, tokens]")
    seq_len = int(input_ids.shape[1])
    require(seq_len <= layout.max_positions,
            f"prompt length {seq_len} exceeds model context limit {layout.max_positions}")
    device = layout.lm_head.weight.device
    model_dtype = layout.lm_head.weight.dtype
    ids = input_ids.to(device)
    if attention_mask is None:
        mask = torch.ones_like(ids, dtype=torch.int64, device=device)
    else:
        require(torch.is_tensor(attention_mask) and tuple(attention_mask.shape) == tuple(ids.shape),
                "attention_mask must match input_ids shape")
        mask = attention_mask.to(device)

    depth = len(layout.blocks)
    chosen_layers = list(range(depth)) if layers is None else parse_layers(layers)
    require(chosen_layers[-1] < depth, f"layers must be below {depth} for this model")
    chosen_sites = parse_sites(list(sites))
    pos = seq_len - 1 if token_position is None else _index(token_position, "token_position")
    require(pos < seq_len, f"token_position must be below {seq_len} for this prompt")
    points = [(layer, site) for layer in chosen_layers for site in chosen_sites]

    hooks_before = count_forward_hooks(model)
    base_checksum = weight_checksum(model)
    unique_ids = sorted({term["adapter_id"] for term in normalized})
    adapter_hashes_before = {aid: adapter_manager.live_weights_hash(aid) for aid in unique_ids}

    # 1. Base forward (no adapters)
    base_run = _capture_forward(model, family, ids, mask, points, adapter_manager.applied(model, None))

    # 2. Unique unit-scale constituents (scale=1.0, preserving optional rank_slice)
    constituent_runs = {}
    for term in normalized:
        key = (term["adapter_id"], tuple(term["rank_slice"]) if term["rank_slice"] is not None else None)
        if key not in constituent_runs:
            constituent_runs[key] = _capture_forward(
                model, family, ids, mask, points,
                adapter_manager.applied(model, term["adapter_id"], 1.0, term["rank_slice"]),
            )

    # 3. Unique individually-scaled constituents (reusing base for scale==0.0 and unit run for scale==1.0)
    scaled_runs = {}
    for term in normalized:
        scale = term["scale"]
        if scale in (0.0, 1.0):
            continue
        rslice = tuple(term["rank_slice"]) if term["rank_slice"] is not None else None
        s_key = (term["adapter_id"], rslice, scale)
        if s_key not in scaled_runs:
            scaled_runs[s_key] = _capture_forward(
                model, family, ids, mask, points,
                adapter_manager.applied(model, term["adapter_id"], scale, term["rank_slice"]),
            )

    def _scaled_run(term):
        scale = term["scale"]
        if scale == 0.0:
            return base_run
        rslice = tuple(term["rank_slice"]) if term["rank_slice"] is not None else None
        if scale == 1.0:
            return constituent_runs[(term["adapter_id"], rslice)]
        return scaled_runs[(term["adapter_id"], rslice, scale)]

    # 4. Simultaneous composed recipe sum_i alpha_i * A_i
    combined_run = _capture_forward(
        model, family, ids, mask, points,
        adapter_manager.applied_many(model, normalized),
    )

    hooks_after = count_forward_hooks(model)
    base_unchanged = weight_checksum(model) == base_checksum
    adapter_unchanged = all(
        adapter_manager.live_weights_hash(aid) == adapter_hashes_before[aid]
        for aid in unique_ids
    )

    scales = [term["scale"] for term in normalized]
    term_keys = [
        (term["adapter_id"], tuple(term["rank_slice"]) if term["rank_slice"] is not None else None)
        for term in normalized
    ]
    term_scaled_runs = [_scaled_run(term) for term in normalized]

    layer_site_metrics = []
    for point in points:
        h0 = base_run["hidden"][point]
        h0_d = h0.double()
        row_dtype = base_run["dtypes"][point]
        h_comb = combined_run["hidden"][point]
        dh_comb = h_comb.double() - h0_d
        dh_terms = [constituent_runs[key]["hidden"][point].double() - h0_d for key in term_keys]
        dh_scaled = [run["hidden"][point].double() - h0_d for run in term_scaled_runs]

        pos_stats = non_additivity_metrics(
            dh_comb[pos],
            [d[pos] for d in dh_terms],
            scales,
            scaled_term_deltas=[d[pos] for d in dh_scaled],
            base_norm=float(h0_d[pos].norm()),
            dtype=row_dtype,
        )
        seq_stats = non_additivity_metrics(
            dh_comb,
            dh_terms,
            scales,
            scaled_term_deltas=dh_scaled,
            base_norm=float(h0_d.norm()),
            dtype=row_dtype,
        )
        per_position = []
        for p in range(seq_len):
            p_m = non_additivity_metrics(
                dh_comb[p],
                [d[p] for d in dh_terms],
                scales,
                scaled_term_deltas=[d[p] for d in dh_scaled],
                base_norm=float(h0_d[p].norm()),
                dtype=row_dtype,
            )
            per_position.append({
                "position": p,
                "non_additivity_l2": p_m["non_additivity_l2"],
                "scale_nonlinearity_l2": p_m["scale_nonlinearity_l2"],
                "interaction_l2": p_m["interaction_l2"],
                "combined_delta_l2": p_m["combined_delta_l2"],
                "linear_pred_delta_l2": p_m["linear_pred_delta_l2"],
                "scaled_sum_delta_l2": p_m["scaled_sum_delta_l2"],
                "non_additivity_norm_by_linear": p_m["non_additivity_norm_by_linear"],
                "non_additivity_norm_by_term_sum": p_m["non_additivity_norm_by_term_sum"],
                "interaction_norm_by_scaled_sum": p_m["interaction_norm_by_scaled_sum"],
                "cancellation_ratio": p_m["cancellation_ratio"],
                "cosine_actual_vs_linear": p_m["cosine_actual_vs_linear"],
                "rounding_scale_l2": p_m["rounding_scale_l2"],
                "non_additivity_near_rounding_floor": p_m["non_additivity_near_rounding_floor"],
                "interaction_near_rounding_floor": p_m["interaction_near_rounding_floor"],
            })

        layer_site_metrics.append({
            "layer": point[0],
            "site": point[1],
            "token_position": pos,
            "activation_dtype": _dtype_name(row_dtype),
            **pos_stats,
            "all_positions": {
                "non_additivity_l2": seq_stats["non_additivity_l2"],
                "scale_nonlinearity_l2": seq_stats["scale_nonlinearity_l2"],
                "interaction_l2": seq_stats["interaction_l2"],
                "combined_delta_l2": seq_stats["combined_delta_l2"],
                "linear_pred_delta_l2": seq_stats["linear_pred_delta_l2"],
                "scaled_sum_delta_l2": seq_stats["scaled_sum_delta_l2"],
                "sum_term_l2": seq_stats["sum_term_l2"],
                "sum_scaled_term_l2": seq_stats["sum_scaled_term_l2"],
                "non_additivity_norm_by_linear": seq_stats["non_additivity_norm_by_linear"],
                "non_additivity_norm_by_combined": seq_stats["non_additivity_norm_by_combined"],
                "non_additivity_norm_by_term_sum": seq_stats["non_additivity_norm_by_term_sum"],
                "interaction_norm_by_scaled_sum": seq_stats["interaction_norm_by_scaled_sum"],
                "interaction_norm_by_combined": seq_stats["interaction_norm_by_combined"],
                "interaction_norm_by_scaled_term_sum": seq_stats["interaction_norm_by_scaled_term_sum"],
                "cancellation_ratio": seq_stats["cancellation_ratio"],
                "cosine_actual_vs_linear": seq_stats["cosine_actual_vs_linear"],
                "cosine_actual_vs_scaled_sum": seq_stats["cosine_actual_vs_scaled_sum"],
                "base_norm_l2": seq_stats["base_norm_l2"],
                "rounding_scale_l2": seq_stats["rounding_scale_l2"],
                "non_additivity_near_rounding_floor": seq_stats["non_additivity_near_rounding_floor"],
                "scale_nonlinearity_near_rounding_floor": seq_stats["scale_nonlinearity_near_rounding_floor"],
                "interaction_near_rounding_floor": seq_stats["interaction_near_rounding_floor"],
            },
            "per_position": per_position,
        })

    logit_stats = logit_non_additivity_metrics(
        base_run["logits"],
        combined_run["logits"],
        [constituent_runs[key]["logits"] for key in term_keys],
        scales,
        label_fn=label_fn,
        scaled_term_logits=[run["logits"] for run in term_scaled_runs],
        logit_dtype=base_run["logit_dtype"],
    )

    recipe_out = []
    for term in normalized:
        rec = adapter_manager.record(term["adapter_id"])
        item = {
            "adapter_id": term["adapter_id"],
            "label": rec["label"],
            "scale": term["scale"],
            "weights_hash": rec["weights_hash"],
        }
        if term["rank_slice"] is not None:
            item["rank_slice"] = term["rank_slice"]
        recipe_out.append(item)

    base_fp = model_fingerprint(model, family) if family in JLENS_FAMILIES else None
    return {
        "format": "model-looking-glass-adapter-superposition-v1",
        "family": family,
        "model_dtype": _dtype_name(model_dtype),
        "model_dtype_eps": _dtype_eps(model_dtype),
        "rounding_flag_factor": ROUNDING_FLAG_FACTOR,
        "base_fingerprint": base_fp,
        "recipe": recipe_out,
        "recipe_label": format_recipe_label(recipe_out),
        "recipe_weights_hash": adapter_manager.recipe_weights_hash(normalized, min_terms=2),
        "token_position": pos,
        "layers": chosen_layers,
        "sites": chosen_sites,
        "forward_count": len(constituent_runs) + len(scaled_runs) + 2,
        "layer_site_metrics": layer_site_metrics,
        "logit_superposition": logit_stats,
        "controls": {
            "hooks_remaining_before": hooks_before,
            "hooks_remaining_after": hooks_after,
            "base_weights_unchanged": base_unchanged,
            "adapter_weights_unchanged": adapter_unchanged,
            "token_ids_aligned": True,
        },
        "note": SUPERPOSITION_NOTE,
    }


def run_superposition(state, data) -> dict:
    """Loopback API handler for ``POST /api/compare/superposition``."""
    allowed = {"prompt", "adapters", "layers", "sites", "token_position"}
    require(type(data) is dict and not set(data) - allowed, "Unknown superposition option")
    normalized = validate_recipe(data.get("adapters"), min_terms=2)
    sites = parse_sites(data.get("sites"))
    layers = parse_layers(data.get("layers"))
    position = None if data.get("token_position") is None else _index(data["token_position"], "token_position")

    for term in normalized:
        state.runtime.adapters.record(term["adapter_id"])
        if term["rank_slice"] is not None:
            state.runtime.adapters.check_slice(term["adapter_id"], term["rank_slice"])

    retained = sum((store.summary() or {}).get("total_bytes", 0) for store in (state.store, state.experiment_store))
    budget = state.max_trace_bytes - retained - state.reference.total_bytes
    expected_forwards = _planned_forward_count(normalized)

    shared = SharedPrompt(data.get("prompt"))
    recipe_cond = {"kind": "adapter_recipe", "adapters": [
        {k: v for k, v in term.items() if v is not None} for term in normalized
    ]}
    with shared.condition(state, {"kind": "base"}) as (runtime, ids, mask):
        pos = shared.position(position)
        chosen_layers = shared.layers(layers)
        _, _, width, _ = shared.geometry
        points_count = len(chosen_layers) * len(sites)
        needed = expected_forwards * points_count * len(shared.ids) * width * 4
        require(needed <= budget,
                f"Superposition needs {needed} activation bytes but {max(0, budget)} remain; "
                "choose fewer layers or sites, shorten the prompt, or clear retained captures")
        _admit(runtime, recipe_cond, len(shared.ids), 1)
        report = evaluate_superposition(
            runtime.model,
            runtime._info["family"],
            ids,
            runtime.adapters,
            normalized,
            attention_mask=mask,
            layers=chosen_layers,
            sites=sites,
            token_position=pos,
            label_fn=shared.label,
        )
        del ids, mask

    report["prompt"] = data["prompt"]
    report["tokens"] = shared.tokens()
    if shared.vram is not None:
        report["vram_bytes"] = shared.vram
    return report
