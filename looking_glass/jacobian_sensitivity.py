"""Bounded directional second moments of the existing per-prompt J-lens.

Explicit Python API only; no implicit model runs, downloads or artifact changes.
The caller serializes model/adapter access and owns device-memory admission.
"""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
import math

import torch

from .jacobian_lens import (
    ESTIMATOR_SECOND_MOMENT,
    LENS_BASIS_UNVERIFIED,
    MODALITY_SCOPE,
    SITE_BLOCK_OUTPUT,
    SKIP_FIRST,
    adapter_binding,
    artifact_composite_fingerprint,
    composite_lens_fingerprint,
    decoder_stack,
    model_fingerprint,
    prompt_set_digest,
    reject_visual_tokens,
    require,
    second_moment_spec_digest,
    valid_positions,
)
from .model_ownership import ModelLease
from .qwen_trace import count_forward_hooks

MAX_PROMPTS = 128
MAX_TOKENS = 128
MAX_WIDTH = 16384
MAX_DIRECTIONS = 32
MAX_OUTPUTS = 4096
MAX_BACKWARD_PASSES = 32768


def _real_tensor(value, name):
    tensor = torch.as_tensor(value)
    require(not tensor.is_complex() and tensor.dtype != torch.bool, f"{name} must be real")
    tensor = tensor.detach().to(device="cpu", dtype=torch.float64).clone()
    require(bool(torch.isfinite(tensor).all()), f"{name} must be finite")
    return tensor


def _prompt_responses(model, family, ids, directions, layer, indices, output_weights,
                      dim_batch, skip_first):
    """Stream rows into directions; never construct J or G (width x width)."""
    decoder, blocks = decoder_stack(model, family)
    positions = valid_positions(ids.shape[1], skip_first)
    captured, handles = {}, []

    def source_hook(_module, _inputs, output):
        tensor = output if torch.is_tensor(output) else output[0]
        tensor.requires_grad_(True)
        captured["source"] = tensor

    def target_hook(_module, _inputs, output):
        captured["target"] = output if torch.is_tensor(output) else output[0]

    responses = torch.empty(len(directions), len(indices), dtype=torch.float64)
    trace = 0.
    lease = ModelLease(model)
    try:
        lease.acquire()
        handles.append(blocks[layer].register_forward_hook(source_hook))
        handles.append(blocks[-1].register_forward_hook(target_hook))
        with torch.inference_mode(False), torch.enable_grad():
            decoder(input_ids=ids.detach().clone().expand(dim_batch, -1), use_cache=False)
            source, target = captured["source"], captured["target"]
            valid = torch.tensor(positions, device=target.device)
            cotangent = torch.zeros_like(target)
            for start in range(0, len(indices), dim_batch):
                stop = min(start + dim_batch, len(indices))
                count = stop - start
                batch = torch.arange(count, device=target.device)
                outputs = torch.tensor(indices[start:stop], device=target.device)
                cotangent.zero_()
                cotangent[batch[:, None], valid[None, :], outputs[:, None]] = 1.
                gradient, = torch.autograd.grad(target, source, grad_outputs=cotangent,
                                                retain_graph=stop < len(indices))
                # Same position reduction and float32 rows as prompt_jacobians.
                rows = gradient[:count].index_select(1, valid.to(source.device)).float().mean(1)
                rows = rows.to(device="cpu", dtype=torch.float64)
                require(bool(torch.isfinite(rows).all()), "nonfinite Jacobian rows")
                metric = output_weights[start:stop]
                responses[:, start:stop] = (directions @ rows.T) * metric.sqrt()
                trace += float((rows.square().sum(1) * metric).sum())
                del gradient, rows
    finally:
        for handle in reversed(handles):
            handle.remove()
        captured.clear()
        lease.release()
    require(bool(torch.isfinite(responses).all()) and math.isfinite(trace),
            "sensitivity arithmetic exceeded finite range")
    return responses, trace


def _summarize(records, directions, prompt_ids, weights, atol, rtol):
    """Weighted online moments: retained storage O(directions * outputs)."""
    mean = None
    energy = torch.zeros(len(directions), dtype=torch.float64)
    energy_m2 = torch.zeros_like(energy)
    norm_mean = torch.zeros_like(energy)
    trace_mean, total = 0., 0.
    for response, trace, weight in records:
        if weight == 0.:
            continue
        if mean is None:
            mean = torch.zeros_like(response)
        current = response.square().sum(1)
        require(bool(torch.isfinite(current).all()), "response energy exceeded finite range")
        total += weight
        ratio = weight / total
        difference = current - energy
        energy += ratio * difference
        energy_m2 += weight * difference * (current - energy)
        mean += ratio * (response - mean)
        norm_mean += ratio * (current.sqrt() - norm_mean)
        trace_mean += ratio * (trace - trace_mean)
    mean_energy = mean.square().sum(1)
    reference = trace_mean * directions.square().sum(1)
    require(all(bool(torch.isfinite(x).all()) for x in (energy, energy_m2, mean_energy, reference)),
            "sensitivity moments exceeded finite range")
    inactive = energy <= atol * reference
    fraction = torch.where(norm_mean > 0., (1. - mean_energy.sqrt() / norm_mean).clamp(0., 1.), 0.)
    sum_w2 = float(weights.square().sum())
    stderr = ((energy_m2.clamp_min(0.) / (1. - sum_w2) * sum_w2).sqrt().tolist()
              if sum_w2 < 1. else [None] * len(directions))
    labels = []
    for i in range(len(directions)):
        if not bool(directions[i].any()):
            labels.append("zero_perturbation")
        elif inactive[i]:
            labels.append("locally_inactive_for_declared_sample")
        elif fraction[i] <= rtol:
            labels.append("local_response")
        elif mean_energy[i].sqrt() <= rtol * norm_mean[i]:
            labels.append("averaging_cancellation")
        else:
            labels.append("partial_averaging_cancellation")
    return {
        "sample_count": len(prompt_ids), "positive_weight_sample_count": int((weights > 0).sum()),
        "prompt_ids": prompt_ids, "prompt_weights": weights.tolist(),
        "effective_sample_count": 1. / sum_w2,
        "mean_lens_energy": mean_energy.tolist(), "mean_squared_response": energy.tolist(),
        "response_variance": (energy - mean_energy).clamp_min(0.).tolist(),
        "cancellation_fraction": [None if inactive[i] else float(fraction[i]) for i in range(len(directions))],
        "cancellation_detected": [bool(not inactive[i] and fraction[i] > rtol) for i in range(len(directions))],
        "classification": labels, "inactivity_energy_scale": reference.tolist(),
        "second_moment_standard_error": stderr,
        "uncertainty": "weighted sample-energy variance / (1-sum(w^2)), times sum(w^2); "
                       "standard error assumes independent prompts, not independent tokens; "
                       "undefined for one effective sample; no confidence or transfer claim",
    }


@torch.inference_mode(False)
def evaluate_sensitivity(model, family, calibration_prompts, heldout_prompts, directions, *,
                         layer=0, output_indices=None, output_weights=None, prompt_weights=None,
                         dim_batch=8, skip_first=SKIP_FIRST, atol=1e-12, rtol=1e-2,
                         adapter_manager=None, adapter_id=None, adapter_scale=1.0,
                         adapter_rank_slice=None):
    """Compare mean-lens and second-moment energies on disjoint prompt sets.

    Prompt sets are nonempty dicts ``{id: int64 tensor[1,tokens]}``. Directions
    are fixed, unnormalized rows [D,width]. Weights are normalized per split;
    output weights define a diagonal metric and are NOT normalized. None means
    all final-residual coordinates, subject to output/work caps. The model must
    already be in eval mode with frozen parameters. Existing grad buffers and
    installed adapter hooks are preserved. When ``adapter_manager`` and
    ``adapter_id`` are supplied, evaluation runs inside ``adapter_manager.applied``
    and binds the report to a composite adapter fingerprint. IDs and identical
    token sequences cannot cross splits; semantic/group disjointness is the
    caller's contract. rtol is a chosen cancellation reporting threshold, not a
    significance test; read cancellation_fraction for the continuous value.
    """
    _, blocks = decoder_stack(model, family)
    width = model.lm_head.weight.shape[1]
    require(type(layer) is int and 0 <= layer < len(blocks) - 1, "invalid source layer")
    require(1 <= width <= MAX_WIDTH, "model width exceeds sensitivity cap")
    require(not any(module.training for module in model.modules()), "model must be in eval mode")
    require(not any(p.requires_grad for p in model.parameters()), "model parameters must be frozen")
    binding = adapter_binding(adapter_manager, adapter_id, scale=adapter_scale,
                              rank_slice=adapter_rank_slice, model=model)
    external_hooks = count_forward_hooks(model) > 0
    if binding["adapter_id"] is not None:
        require(not external_hooks,
                "cannot apply adapter_id while forward hooks are already installed on the model; "
                "exit any active AdapterManager.applied(...) or foreign hook context first")
    require(type(dim_batch) is int and 1 <= dim_batch <= 16, "dim_batch must be from 1 to 16")
    require(all(type(x) in (int, float) and math.isfinite(x) and 0. <= x < 1. for x in (atol, rtol)),
            "tolerances must be finite and in [0,1)")
    vectors = _real_tensor(directions, "directions")
    require(vectors.ndim == 2 and 1 <= len(vectors) <= MAX_DIRECTIONS and vectors.shape[1] == width,
            "directions must have shape [1..32, model width]")
    indices = list(range(width)) if output_indices is None else list(output_indices)
    require(1 <= len(indices) <= MAX_OUTPUTS and all(type(i) is int and 0 <= i < width for i in indices)
            and len(set(indices)) == len(indices), "output indices must be unique, in range and within cap")
    metric = torch.ones(len(indices), dtype=torch.float64) if output_weights is None else _real_tensor(output_weights, "output weights")
    require(metric.shape == (len(indices),) and bool((metric >= 0).all()) and bool((metric > 0).any()),
            "output weights must be nonnegative with a positive entry, one per output")
    splits = [calibration_prompts, heldout_prompts]
    require(all(type(split) is dict and split for split in splits), "provide nonempty calibration and heldout prompt dicts")
    require(sum(map(len, splits)) <= MAX_PROMPTS, "prompt count exceeds sensitivity cap")
    require(not set(calibration_prompts).intersection(heldout_prompts), "calibration and heldout IDs must be disjoint")
    all_ids = set(calibration_prompts) | set(heldout_prompts)
    require(all(type(key) is str and key.strip() for key in all_ids), "prompt IDs must be nonempty strings")
    require(prompt_weights is None or (type(prompt_weights) is dict and set(prompt_weights) == all_ids),
            "prompt weights must cover exactly both splits")
    weights_by_split, seen = [], set()
    for split in splits:
        values = []
        for key, ids in split.items():
            require(torch.is_tensor(ids) and ids.dtype == torch.int64 and ids.ndim == 2
                    and ids.shape[0] == 1 and 1 <= ids.shape[1] <= MAX_TOKENS,
                    "prompts must be int64 [1,tokens] within token cap")
            require(bool((ids >= 0).all()) and bool((ids < model.lm_head.weight.shape[0]).all()),
                    "prompt token ID is outside vocabulary")
            reject_visual_tokens(model, family, ids)
            valid_positions(ids.shape[1], skip_first)
            signature = tuple(ids[0].tolist())
            require(signature not in seen, "duplicate token sequence; use disjoint independent prompts")
            seen.add(signature)
            value = 1. if prompt_weights is None else prompt_weights[key]
            require(type(value) in (int, float) and math.isfinite(value) and value >= 0.,
                    "prompt weights must be finite and nonnegative")
            values.append(value)
        weights = torch.tensor(values, dtype=torch.float64)
        require(bool((weights > 0).any()), "each split needs positive prompt weight")
        weights /= weights.max()
        weights /= weights.sum()
        weights_by_split.append(weights)
    passes = sum(map(len, splits)) * math.ceil(len(indices) / dim_batch)
    require(passes <= MAX_BACKWARD_PASSES, "backward work exceeds sensitivity cap")
    cal_weights = {key: float(w) for key, w in zip(calibration_prompts, weights_by_split[0].tolist())}
    held_weights = {key: float(w) for key, w in zip(heldout_prompts, weights_by_split[1].tolist())}
    cal_hash = prompt_set_digest(
        calibration_prompts, skip_first=skip_first, max_tokens=MAX_TOKENS, prompt_weights=cal_weights,
    )
    held_hash = prompt_set_digest(
        heldout_prompts, skip_first=skip_first, max_tokens=MAX_TOKENS, prompt_weights=held_weights,
    )
    p_hash = hashlib.sha256(
        json.dumps(
            {
                "version": "model-looking-glass-split-prompt-set-v1",
                "calibration_prompt_hash": cal_hash,
                "heldout_prompt_hash": held_hash,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    spec_hash = second_moment_spec_digest(
        directions=vectors,
        output_indices=indices,
        output_weights=metric,
        calibration_prompt_hash=cal_hash,
        heldout_prompt_hash=held_hash,
    )
    base_fp = model_fingerprint(model, family)
    if external_hooks and binding["adapter_id"] is None:
        lens_basis = LENS_BASIS_UNVERIFIED
        state_fp = None
        art_fp = None
    else:
        lens_basis = binding["lens_basis"]
        state_fp = composite_lens_fingerprint(
            base_fingerprint=base_fp, family=family, layer_count=len(blocks), width=width,
            adapter_id=binding["adapter_id"], adapter_weights_hash=binding["adapter_weights_hash"],
            adapter_scale=binding["adapter_scale"], adapter_rank_slice=binding["adapter_rank_slice"],
            site=SITE_BLOCK_OUTPUT, source_layers=[layer], estimator_mode=ESTIMATOR_SECOND_MOMENT,
        )
        art_fp = artifact_composite_fingerprint(
            state_fingerprint=state_fp, base_fingerprint=base_fp, family=family,
            layer_count=len(blocks), width=width,
            adapter_id=binding["adapter_id"], adapter_weights_hash=binding["adapter_weights_hash"],
            adapter_scale=binding["adapter_scale"], adapter_rank_slice=binding["adapter_rank_slice"],
            site=SITE_BLOCK_OUTPUT, source_layers=[layer], prompt_set_hash=p_hash,
            estimator_mode=ESTIMATOR_SECOND_MOMENT, second_moment_spec_hash=spec_hash,
        )
    adapter_ctx = (
        adapter_manager.applied(model, binding["adapter_id"], binding["adapter_scale"],
                                rank_slice=binding["adapter_rank_slice"])
        if binding["adapter_id"] is not None else nullcontext()
    )
    summaries = []
    with adapter_ctx:
        for split, weights in zip(splits, weights_by_split):
            records = ((*_prompt_responses(model, family, ids, vectors, layer, indices, metric, dim_batch, skip_first),
                        float(weight)) for ids, weight in zip(split.values(), weights))
            summaries.append(_summarize(records, vectors, list(split), weights, atol, rtol))
    full = len(indices) == width
    return {
        "format": "model-looking-glass-directional-sensitivity-v1", "family": family,
        "layer_count": len(blocks), "source_layer": layer, "width": width, "directions": vectors.tolist(),
        "site": SITE_BLOCK_OUTPUT, "estimator_mode": ESTIMATOR_SECOND_MOMENT,
        "modality_scope": MODALITY_SCOPE,
        "base_fingerprint": base_fp, "fingerprint": state_fp, "artifact_fingerprint": art_fp,
        "prompt_set_hash": p_hash, "second_moment_spec_hash": spec_hash, "lens_basis": lens_basis,
        "external_hooks_present": external_hooks,
        "adapter_id": binding["adapter_id"],
        "adapter_weights_hash": binding["adapter_weights_hash"],
        "adapter_scale": binding["adapter_scale"],
        "adapter_rank_slice": binding["adapter_rank_slice"],
        "output_basis": "shared final-block residual coordinates, before final norm/unembedding",
        "output_scope": "full_output" if full else "selected_output_approximation",
        "operator_scope": ("unweighted_full_output_second_moment" if full and bool((metric == 1.).all())
                           else "weighted_full_output_second_moment" if full else "selected_output_second_moment"),
        "second_moment_operator": "E[J^T diag(output_weights) J] evaluated only on supplied directions; no dense G",
        "output_indices": indices, "output_weights": metric.tolist(),
        "normalization": "weighted prompt mean; target-position sum, source-position mean; no width/direction normalization",
        "skip_first": skip_first, "atol": atol, "rtol": rtol, "backward_passes": passes,
        "calibration": summaries[0], "heldout": summaries[1],
        "heldout_minus_calibration_energy": [b - a for a, b in zip(summaries[0]["mean_squared_response"],
                                                                   summaries[1]["mean_squared_response"])],
        "scope": "Local sensitivity for declared prompts/outputs/directions; within-prompt position cancellation remains. "
                 "Low energy does not establish semantic transfer or finite-edit behavioral silence. "
                 "Finite-edit behavior is not evaluated by this report.",
    }
