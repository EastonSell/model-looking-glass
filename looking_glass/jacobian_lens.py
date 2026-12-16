"""Jacobian lens: fit, save, load and apply.

The Jacobian lens (Anthropic, "Verbalizable Representations Form a Global
Workspace in Language Models", 2026) reads a residual-stream vector ``h`` at
layer ``l`` by first carrying it into the final layer's basis with an averaged
Jacobian, then decoding it with the model's own final norm and unembedding::

    lens_l(h) = unembed(final_norm(J_l @ h)),    J_l = E[d h_final / d h_l]

Estimator.  This module follows the estimator of Anthropic's reference
implementation (github.com/anthropics/jacobian-lens, ``jlens.fitting``,
Apache-2.0) so that a lens fitted here means the same thing; the code is
independent.  For one prompt and one output dimension ``i``, a one-hot
cotangent is placed on dimension ``i`` of the final block's output at every
valid target position at once and back-propagated.  The gradient at source
position ``p`` is then the sum over later target positions of
``d h_final[p'][i] / d h_l[p]``.  Its mean over valid source positions is row
``i`` of that prompt's ``J_l``.  Rows are averaged over prompts.

Valid positions skip the first ``skip_first`` tokens (they behave as attention
sinks) and the last token.

Cost: one forward and ``ceil(d_model / dim_batch)`` backward passes per prompt.
That is why the app only fits on a GPU; applying a fitted lens is one matrix
product per layer and runs anywhere.
"""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import struct

import torch

from .model_ownership import ModelLease
from .qwen_trace import DECODER_FAMILIES, QWEN_VL_FAMILIES, count_forward_hooks, decoder_layout

SKIP_FIRST = 16
MAX_TOKENS = 128
DIM_BATCH = 8
FORMAT = "model-looking-glass-jacobian-lens-v1"
COMPOSITE_VERSION = "model-looking-glass-lens-binding-v1"
FAMILIES = DECODER_FAMILIES
TEXT_DECODER_FAMILIES = DECODER_FAMILIES
VISUAL_TOKEN_FAMILIES = ()
MODALITY_SCOPE = "text_decoder_only"

LENS_BASIS_BASE = "base_fixed"
LENS_BASIS_ADAPTED = "adapted"
LENS_BASIS_UNVERIFIED = "external_hooks_unverified"
LENS_BASES = (LENS_BASIS_BASE, LENS_BASIS_ADAPTED)

SITE_BLOCK_OUTPUT = "block_output"
SITES = (SITE_BLOCK_OUTPUT,)

ESTIMATOR_FULL_EXACT = "full_exact"
ESTIMATOR_SELECTED_COTANGENT = "selected_cotangent"
ESTIMATOR_SECOND_MOMENT = "second_moment"
ESTIMATOR_MODES = (ESTIMATOR_FULL_EXACT, ESTIMATOR_SELECTED_COTANGENT, ESTIMATOR_SECOND_MOMENT)

_DECODER_PATHS = {
    "gpt2": ("transformer", "transformer.h"),
    "llama": ("model", "model.layers"),
    "qwen2": ("model", "model.layers"),
    "qwen3": ("model", "model.layers"),
    "qwen2_5_vl": ("model.language_model", "model.language_model.layers"),
    "qwen3_vl": ("model.language_model", "model.language_model.layers"),
}
_UNSUPPORTED_FAMILY_MSG = "The Jacobian lens supports GPT-2, standard Llama, Qwen2, Qwen3, Qwen2.5-VL and Qwen3-VL text decoders only"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _validate_hex64(value, name):
    require(type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value),
            f"invalid {name}")
    return value


def _canonical_scale(scale):
    require(type(scale) in (int, float) and math.isfinite(scale) and abs(scale) <= 100,
            "adapter_scale must be a finite number between -100 and 100")
    value = float(scale)
    return 0.0 if value == 0.0 else value


def _scale_hex(scale):
    return struct.pack("!d", _canonical_scale(scale)).hex()


def _canonical_rank_slice(rank_slice):
    if rank_slice is None:
        return None
    require(type(rank_slice) in (list, tuple) and len(rank_slice) == 2
            and all(type(x) is int for x in rank_slice) and 0 <= rank_slice[0] < rank_slice[1],
            "adapter_rank_slice must be [start, end] with 0 <= start < end")
    return [int(rank_slice[0]), int(rank_slice[1])]


def _canonical_source_layers(source_layers, layer_count):
    require(type(layer_count) is int and layer_count >= 2, "layer_count must be an integer >= 2")
    if source_layers is None:
        return list(range(layer_count - 1))
    require(type(source_layers) in (list, tuple) and len(source_layers) > 0
            and all(type(layer) is int and 0 <= layer < layer_count - 1 for layer in source_layers)
            and len(set(source_layers)) == len(source_layers),
            "source_layers must be unique integers in range(layer_count - 1)")
    return sorted(int(layer) for layer in source_layers)


def _normalize_token_list(tokens):
    if torch.is_tensor(tokens):
        require(tokens.dtype == torch.int64 and tokens.ndim in (1, 2),
                "prompt token tensor must be int64 of rank 1 or 2")
        if tokens.ndim == 2:
            require(tokens.shape[0] == 1, "2D prompt token tensor must have batch size 1")
            tokens = tokens[0]
        values = [int(x) for x in tokens.detach().cpu().tolist()]
    else:
        require(type(tokens) in (list, tuple) and all(type(x) is int for x in tokens),
                "prompt tokens must be a list/tuple of ints or an int64 tensor")
        values = [int(x) for x in tokens]
    require(len(values) > 0, "prompt tokens must be nonempty")
    return values


def prompt_set_digest(prompts, *, skip_first=SKIP_FIRST, max_tokens=MAX_TOKENS, prompt_weights=None):
    """Deterministic SHA-256 over the ordered prompts (or keyed prompt splits) used to fit/evaluate."""
    require(type(skip_first) is int and skip_first >= 0, "skip_first must be a nonnegative integer")
    require(type(max_tokens) is int and max_tokens >= 1, "max_tokens must be a positive integer")
    digest = hashlib.sha256(b"model-looking-glass-prompt-set-v1")
    digest.update(json.dumps({"skip_first": skip_first, "max_tokens": max_tokens}, sort_keys=True).encode("utf-8"))
    if isinstance(prompts, dict):
        require(bool(prompts), "prompts mapping must be nonempty")
        items = []
        for key in sorted(prompts):
            require(type(key) is str and bool(key), "prompt IDs must be nonempty strings")
            weight = None if prompt_weights is None else float(prompt_weights[key])
            items.append([key, _normalize_token_list(prompts[key]),
                          None if weight is None else struct.pack("!d", 0.0 if weight == 0.0 else weight).hex()])
        digest.update(json.dumps({"kind": "mapping", "items": items}, separators=(",", ":")).encode("utf-8"))
    else:
        require(type(prompts) in (list, tuple) and bool(prompts), "prompts sequence must be nonempty")
        items = [_normalize_token_list(item) for item in prompts]
        digest.update(json.dumps({"kind": "sequence", "items": items}, separators=(",", ":")).encode("utf-8"))
    return digest.hexdigest()


def cotangent_basis_digest(cotangents):
    """Deterministic SHA-256 over a frozen [K, width] float32 cotangent basis matrix."""
    tensor = torch.as_tensor(cotangents)
    require(tensor.ndim == 2 and tensor.shape[0] >= 1 and tensor.shape[1] >= 1
            and not tensor.is_complex() and tensor.dtype != torch.bool,
            "cotangents must be a real 2D tensor of shape [K, width]")
    clean = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    require(bool(torch.isfinite(clean).all()), "cotangents must be finite")
    digest = hashlib.sha256(b"model-looking-glass-cotangent-basis-v1")
    digest.update(json.dumps(list(clean.shape)).encode("utf-8"))
    digest.update(clean.numpy().tobytes())
    return digest.hexdigest()


def second_moment_spec_digest(*, directions, output_indices, output_weights,
                              calibration_prompt_hash, heldout_prompt_hash):
    """Deterministic SHA-256 over second-moment split membership, directions, output indices and weights."""
    _validate_hex64(calibration_prompt_hash, "calibration_prompt_hash")
    _validate_hex64(heldout_prompt_hash, "heldout_prompt_hash")
    dir_t = torch.as_tensor(directions)
    require(dir_t.ndim == 2 and dir_t.shape[0] >= 1 and dir_t.shape[1] >= 1
            and not dir_t.is_complex() and dir_t.dtype != torch.bool,
            "directions must be a real 2D tensor")
    dir_clean = dir_t.detach().to(device="cpu", dtype=torch.float64).contiguous()
    require(bool(torch.isfinite(dir_clean).all()), "directions must be finite")
    dir_clean = torch.where(dir_clean == 0.0, torch.zeros_like(dir_clean), dir_clean)

    require(type(output_indices) in (list, tuple) and len(output_indices) >= 1
            and all(type(i) is int and i >= 0 for i in output_indices)
            and len(set(output_indices)) == len(output_indices),
            "output_indices must be unique nonnegative integers")
    indices = [int(i) for i in output_indices]

    w_t = torch.as_tensor(output_weights)
    require(w_t.ndim == 1 and w_t.shape[0] == len(indices)
            and not w_t.is_complex() and w_t.dtype != torch.bool,
            "output_weights must be a real 1D tensor matching output_indices")
    w_clean = w_t.detach().to(device="cpu", dtype=torch.float64).contiguous()
    require(bool(torch.isfinite(w_clean).all()), "output_weights must be finite")
    w_clean = torch.where(w_clean == 0.0, torch.zeros_like(w_clean), w_clean)

    digest = hashlib.sha256(b"model-looking-glass-second-moment-spec-v1")
    meta = {
        "calibration_prompt_hash": calibration_prompt_hash,
        "heldout_prompt_hash": heldout_prompt_hash,
        "directions_shape": list(dir_clean.shape),
        "output_indices": indices,
    }
    digest.update(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    digest.update(dir_clean.numpy().tobytes())
    digest.update(w_clean.numpy().tobytes())
    return digest.hexdigest()


def adapter_binding(adapter_manager, adapter_id, *, scale=1.0, rank_slice=None, model=None):
    """Resolve and validate base-fixed vs adapter-scoped binding metadata."""
    if adapter_id is None:
        require(rank_slice is None, "adapter_rank_slice requires an active adapter_id")
        return {
            "lens_basis": LENS_BASIS_BASE,
            "adapter_id": None,
            "adapter_weights_hash": None,
            "adapter_scale": None,
            "adapter_rank_slice": None,
        }
    require(adapter_manager is not None, "adapter_manager is required when adapter_id is specified")
    entry = adapter_manager._get(adapter_id)
    if model is not None and entry.model() is not model:
        raise ValueError("adapter belongs to another loaded base model")
    adapter_manager.check_frozen(adapter_id)
    canonical_scale = _canonical_scale(scale)
    checked_slice = None if rank_slice is None else list(adapter_manager.check_slice(adapter_id, rank_slice))
    weights_hash = _validate_hex64(adapter_manager.weights_hash(adapter_id), "adapter_weights_hash")
    return {
        "lens_basis": LENS_BASIS_ADAPTED,
        "adapter_id": adapter_id,
        "adapter_weights_hash": weights_hash,
        "adapter_scale": canonical_scale,
        "adapter_rank_slice": checked_slice,
    }


def composite_lens_fingerprint(*, base_fingerprint, family, layer_count, width,
                               adapter_id=None, adapter_weights_hash=None,
                               adapter_scale=None, adapter_rank_slice=None,
                               site=SITE_BLOCK_OUTPUT, source_layers=None,
                               estimator_mode=ESTIMATOR_FULL_EXACT,
                               cotangent_basis_hash=None):
    """State-scoped fingerprint for a Jacobian lens or sensitivity basis.

    For base-fixed full-exact block-output lenses, this returns ``base_fingerprint``
    unchanged so existing saved lenses remain 100% compatible.  For adapted lenses
    (or non-default sites/estimators), it returns a composite SHA-256 binding
    base weights, adapter identity/weights hash, scale, rank_slice, layer/site,
    and estimator mode.
    """
    _validate_hex64(base_fingerprint, "base_fingerprint")
    require(family in FAMILIES, _UNSUPPORTED_FAMILY_MSG)
    require(type(layer_count) is int and layer_count >= 2, "layer_count must be an integer >= 2")
    require(type(width) is int and width >= 1, "width must be a positive integer")
    require(site in SITES, f"unsupported lens site: {site}")
    require(estimator_mode in ESTIMATOR_MODES, f"unsupported estimator_mode: {estimator_mode}")
    canonical_layers = _canonical_source_layers(source_layers, layer_count)
    if cotangent_basis_hash is not None:
        _validate_hex64(cotangent_basis_hash, "cotangent_basis_hash")
    if estimator_mode == ESTIMATOR_SELECTED_COTANGENT:
        require(cotangent_basis_hash is not None, "selected_cotangent mode requires cotangent_basis_hash")
    else:
        require(cotangent_basis_hash is None, "cotangent_basis_hash is only valid for selected_cotangent mode")

    if adapter_id is None:
        require(adapter_weights_hash is None and adapter_scale is None and adapter_rank_slice is None,
                "base-fixed lens fingerprint cannot carry adapter fields")
        lens_basis = LENS_BASIS_BASE
        scale_hex = None
        rslice = None
        if (site == SITE_BLOCK_OUTPUT and estimator_mode == ESTIMATOR_FULL_EXACT
                and canonical_layers == list(range(layer_count - 1)) and cotangent_basis_hash is None):
            return base_fingerprint
    else:
        require(type(adapter_id) is str and bool(adapter_id), "adapter_id must be a nonempty string")
        _validate_hex64(adapter_weights_hash, "adapter_weights_hash")
        scale_hex = _scale_hex(adapter_scale)
        rslice = _canonical_rank_slice(adapter_rank_slice)
        lens_basis = LENS_BASIS_ADAPTED

    payload = {
        "version": COMPOSITE_VERSION,
        "kind": "state",
        "base_fingerprint": base_fingerprint,
        "family": family,
        "layer_count": layer_count,
        "width": width,
        "lens_basis": lens_basis,
        "adapter_id": adapter_id,
        "adapter_weights_hash": adapter_weights_hash,
        "adapter_scale_hex": scale_hex,
        "adapter_rank_slice": rslice,
        "site": site,
        "source_layers": canonical_layers,
        "estimator_mode": estimator_mode,
        "cotangent_basis_hash": cotangent_basis_hash,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def artifact_composite_fingerprint(*, state_fingerprint, base_fingerprint, family, layer_count, width,
                                   adapter_id=None, adapter_weights_hash=None,
                                   adapter_scale=None, adapter_rank_slice=None,
                                   site=SITE_BLOCK_OUTPUT, source_layers=None,
                                   prompt_set_hash=None, estimator_mode=ESTIMATOR_FULL_EXACT,
                                   cotangent_basis_hash=None, second_moment_spec_hash=None):
    """Full provenance fingerprint binding model/adapter state, site, estimator mode and prompt set."""
    _validate_hex64(state_fingerprint, "state_fingerprint")
    expected_state = composite_lens_fingerprint(
        base_fingerprint=base_fingerprint, family=family, layer_count=layer_count, width=width,
        adapter_id=adapter_id, adapter_weights_hash=adapter_weights_hash,
        adapter_scale=adapter_scale, adapter_rank_slice=adapter_rank_slice,
        site=site, source_layers=source_layers, estimator_mode=estimator_mode,
        cotangent_basis_hash=cotangent_basis_hash,
    )
    require(state_fingerprint == expected_state, "state_fingerprint does not match declared binding fields")
    if prompt_set_hash is not None:
        _validate_hex64(prompt_set_hash, "prompt_set_hash")
    if estimator_mode == ESTIMATOR_SECOND_MOMENT:
        require(second_moment_spec_hash is not None,
                "second_moment mode requires second_moment_spec_hash")
        _validate_hex64(second_moment_spec_hash, "second_moment_spec_hash")
    else:
        require(second_moment_spec_hash is None,
                "second_moment_spec_hash is only valid for second_moment mode")
    payload = {
        "version": COMPOSITE_VERSION,
        "kind": "artifact",
        "state_fingerprint": state_fingerprint,
        "base_fingerprint": base_fingerprint,
        "family": family,
        "layer_count": layer_count,
        "width": width,
        "lens_basis": LENS_BASIS_BASE if adapter_id is None else LENS_BASIS_ADAPTED,
        "adapter_id": adapter_id,
        "adapter_weights_hash": adapter_weights_hash,
        "adapter_scale_hex": None if adapter_id is None else _scale_hex(adapter_scale),
        "adapter_rank_slice": _canonical_rank_slice(adapter_rank_slice),
        "site": site,
        "source_layers": _canonical_source_layers(source_layers, layer_count),
        "prompt_set_hash": prompt_set_hash,
        "estimator_mode": estimator_mode,
        "cotangent_basis_hash": cotangent_basis_hash,
    }
    if estimator_mode == ESTIMATOR_SECOND_MOMENT:
        payload["second_moment_spec_hash"] = second_moment_spec_hash
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def model_state_identity(model, family, *, adapter_manager=None, adapter_id=None,
                         adapter_scale=1.0, adapter_rank_slice=None,
                         site=SITE_BLOCK_OUTPUT, source_layers=None,
                         estimator_mode=ESTIMATOR_FULL_EXACT, cotangent_basis_hash=None):
    """Build the full validated identity dict for a live (model, optional adapter) state."""
    layout = _layout(model, family)
    layer_count = len(layout.blocks)
    width = int(layout.lm_head.weight.shape[1])
    support = modality_support(family)
    base_fp = model_fingerprint(model, family)
    binding = adapter_binding(adapter_manager, adapter_id, scale=adapter_scale,
                              rank_slice=adapter_rank_slice, model=model)
    if binding["adapter_id"] is not None:
        require(count_forward_hooks(model) == 0,
                "cannot apply adapter_id while forward hooks are already installed on the model; "
                "exit any active AdapterManager.applied(...) or foreign hook context first")
    canonical_layers = _canonical_source_layers(source_layers, layer_count)
    fp = composite_lens_fingerprint(
        base_fingerprint=base_fp, family=family, layer_count=layer_count, width=width,
        adapter_id=binding["adapter_id"], adapter_weights_hash=binding["adapter_weights_hash"],
        adapter_scale=binding["adapter_scale"], adapter_rank_slice=binding["adapter_rank_slice"],
        site=site, source_layers=canonical_layers, estimator_mode=estimator_mode,
        cotangent_basis_hash=cotangent_basis_hash,
    )
    return {
        "fingerprint": fp,
        "base_fingerprint": base_fp,
        "family": family,
        "layer_count": layer_count,
        "width": width,
        "modality_scope": support["modality_scope"],
        "text_decoder_supported": support["text_decoder_supported"],
        "visual_tokens_supported": support["visual_tokens_supported"],
        "decoder_path": support["decoder_path"],
        "site": site,
        "source_layers": canonical_layers,
        "estimator_mode": estimator_mode,
        "cotangent_basis_hash": cotangent_basis_hash,
        **binding,
    }


def _describe_basis(lens_basis, adapter_id, adapter_scale, adapter_rank_slice):
    if lens_basis == LENS_BASIS_BASE:
        return "base_fixed"
    if lens_basis != LENS_BASIS_ADAPTED:
        return str(lens_basis)
    desc = f"adapted(adapter_id={adapter_id!r}, scale={adapter_scale}"
    if adapter_rank_slice is not None:
        desc += f", rank_slice={adapter_rank_slice}"
    return desc + ")"


def verify_lens_binding(lens_or_report, expected_identity, *, allow_cross_basis=False):
    """Verify a fitted lens or sensitivity report matches ``expected_identity``.

    Always rejects base-model, family, shape, modality, site, or estimator mismatches.
    Refuses silent reuse of a base-fixed lens on an adapted state (or across mismatched
    adapter/weights/scale/rank_slice) unless ``allow_cross_basis=True`` is explicitly
    requested, in which case an explicit cross-basis label and warning are returned.
    """
    require(type(allow_cross_basis) is bool, "allow_cross_basis must be a boolean")
    require(isinstance(expected_identity, dict), "expected_identity must be a dict")

    def field(obj, key, default=None):
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    lens_basis = field(lens_or_report, "lens_basis", LENS_BASIS_BASE)
    target_basis = expected_identity.get("lens_basis", LENS_BASIS_BASE)
    require(lens_basis in LENS_BASES,
            f"Jacobian lens/report has unverified or unsupported lens_basis ({lens_basis!r}); "
            "cannot verify or cross-basis bind unverified external-hook outputs")
    require(target_basis in LENS_BASES,
            f"target expected_identity has unverified or unsupported lens_basis ({target_basis!r})")
    require(not bool(field(lens_or_report, "external_hooks_present", False)),
            "Jacobian report was produced with external hooks present and cannot be verified")
    require(field(lens_or_report, "fingerprint") is not None and expected_identity.get("fingerprint") is not None,
            "Jacobian lens/report and expected_identity must carry non-null state fingerprints")

    lens_base_fp = field(lens_or_report, "base_fingerprint", field(lens_or_report, "fingerprint"))
    target_base_fp = expected_identity.get("base_fingerprint", expected_identity.get("fingerprint"))
    require(lens_base_fp == target_base_fp,
            "Jacobian lens base_fingerprint does not match the loaded base model")
    require(field(lens_or_report, "family") == expected_identity.get("family"),
            "Jacobian lens family does not match the loaded model")
    lens_layer_count = field(lens_or_report, "layer_count")
    if lens_layer_count is not None and expected_identity.get("layer_count") is not None:
        require(lens_layer_count == expected_identity["layer_count"],
                "Jacobian lens layer_count does not match the loaded model")
    require(field(lens_or_report, "width") == expected_identity.get("width"),
            "Jacobian lens width does not match the loaded model")
    require(field(lens_or_report, "modality_scope", MODALITY_SCOPE)
            == expected_identity.get("modality_scope", MODALITY_SCOPE),
            "Jacobian lens modality_scope does not match the loaded model")
    require(field(lens_or_report, "site", SITE_BLOCK_OUTPUT)
            == expected_identity.get("site", SITE_BLOCK_OUTPUT),
            "Jacobian lens site does not match the requested site")
    lens_mode = field(lens_or_report, "estimator_mode", ESTIMATOR_FULL_EXACT)
    target_mode = expected_identity.get("estimator_mode", ESTIMATOR_FULL_EXACT)
    require(lens_mode == target_mode,
            f"Jacobian lens estimator_mode ({lens_mode}) does not match expected ({target_mode})")
    if lens_mode == ESTIMATOR_SELECTED_COTANGENT:
        require(field(lens_or_report, "cotangent_basis_hash") == expected_identity.get("cotangent_basis_hash"),
                "selected_cotangent lens cotangent_basis_hash does not match the requested cotangent basis")

    lens_adapter = {
        "adapter_id": field(lens_or_report, "adapter_id"),
        "adapter_weights_hash": field(lens_or_report, "adapter_weights_hash"),
        "adapter_scale": field(lens_or_report, "adapter_scale"),
        "adapter_rank_slice": field(lens_or_report, "adapter_rank_slice"),
    }
    target_adapter = {
        "adapter_id": expected_identity.get("adapter_id"),
        "adapter_weights_hash": expected_identity.get("adapter_weights_hash"),
        "adapter_scale": expected_identity.get("adapter_scale"),
        "adapter_rank_slice": expected_identity.get("adapter_rank_slice"),
    }
    exact = (
        field(lens_or_report, "fingerprint") == expected_identity.get("fingerprint")
        and lens_basis == target_basis
        and lens_adapter == target_adapter
    )
    if exact:
        return {
            "basis_match": "exact",
            "cross_basis": False,
            "lens_basis": lens_basis,
            "target_basis": target_basis,
            "lens_fingerprint": field(lens_or_report, "fingerprint"),
            "target_fingerprint": expected_identity.get("fingerprint"),
            "lens_adapter": lens_adapter if lens_basis == LENS_BASIS_ADAPTED else None,
            "target_adapter": target_adapter if target_basis == LENS_BASIS_ADAPTED else None,
            "warning": None,
        }

    lens_desc = _describe_basis(lens_basis, lens_adapter["adapter_id"],
                                lens_adapter["adapter_scale"], lens_adapter["adapter_rank_slice"])
    target_desc = _describe_basis(target_basis, target_adapter["adapter_id"],
                                  target_adapter["adapter_scale"], target_adapter["adapter_rank_slice"])
    if not allow_cross_basis:
        raise ValueError(
            f"Jacobian lens adapter/basis mismatch: lens is {lens_desc}, "
            f"but target model state is {target_desc}. Refusing silent cross-basis reuse; "
            "fit a matching adapter-scoped lens or explicitly request allow_cross_basis=True."
        )
    return {
        "basis_match": "cross_basis",
        "cross_basis": True,
        "lens_basis": lens_basis,
        "target_basis": target_basis,
        "lens_fingerprint": field(lens_or_report, "fingerprint"),
        "target_fingerprint": expected_identity.get("fingerprint"),
        "lens_adapter": lens_adapter if lens_basis == LENS_BASIS_ADAPTED else None,
        "target_adapter": target_adapter if target_basis == LENS_BASIS_ADAPTED else None,
        "warning": (
            f"Cross-basis projection explicitly requested: applying {lens_desc} Jacobian lens "
            f"to {target_desc} residuals on the same base model."
        ),
    }


def modality_support(family):
    """Describe text-decoder vs visual-token Jacobian-lens support for ``family``."""
    require(family in FAMILIES, _UNSUPPORTED_FAMILY_MSG)
    decoder_path, block_prefix = _DECODER_PATHS[family]
    if family == "qwen2_5_vl":
        visual_note = (
            "Qwen2.5-VL text decoder only (model.model.language_model); "
            "vision encoder, multimodal projector and visual-token paths are not traced or differentiated."
        )
    elif family == "qwen3_vl":
        visual_note = (
            "Qwen3-VL text decoder only (model.model.language_model); "
            "vision encoder, multimodal projector and visual-token paths are not traced or differentiated."
        )
    else:
        visual_note = "Text decoder only; visual-token inputs are not supported."
    return {
        "family": family,
        "decoder_path": decoder_path,
        "block_prefix": block_prefix,
        "modality_scope": MODALITY_SCOPE,
        "text_decoder_supported": True,
        "visual_tokens_supported": False,
        "visual_note": visual_note,
    }


def _layout(model, family):
    require(family in FAMILIES, _UNSUPPORTED_FAMILY_MSG)
    return decoder_layout(model, family)


def _visual_token_ids(model, family):
    """Return configured image/video/vision placeholder token IDs for Qwen VL families."""
    if family not in QWEN_VL_FAMILIES:
        return ()
    config = getattr(model, "config", None)
    ids = []
    for attr in ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id"):
        value = getattr(config, attr, None)
        if type(value) is int and value >= 0:
            ids.append(value)
    return tuple(sorted(set(ids)))


def reject_visual_tokens(model, family, input_ids):
    """Reject Qwen VL image/video/vision placeholder token IDs for text-only Jacobian APIs."""
    visual_ids = _visual_token_ids(model, family)
    if visual_ids:
        visual_tensor = torch.tensor(visual_ids, dtype=input_ids.dtype, device=input_ids.device)
        label = "Qwen3-VL" if family == "qwen3_vl" else "Qwen2.5-VL"
        require(
            not bool(torch.isin(input_ids, visual_tensor).any()),
            f"{label} text-decoder Jacobian APIs support text-only prompts; "
            "image/video/vision placeholder tokens are not supported",
        )


def decoder_stack(model, family):
    """Return (text_decoder, blocks) for a supported causal language model.

    For multimodal checkpoints such as Qwen2.5-VL, this returns the nested
    text decoder (``model.model.language_model``) and its blocks only; visual
    encoder and multimodal projector/token paths are not covered.
    """
    layout = _layout(model, family)
    return layout.decoder, layout.blocks


def valid_positions(sequence_length, skip_first=SKIP_FIRST):
    """Positions included in the average: after the first ``skip_first``, before the last."""
    require(type(skip_first) is int and skip_first >= 0, "skip_first must be a nonnegative integer")
    positions = list(range(skip_first, sequence_length - 1))
    require(positions, f"prompt too short: {sequence_length} tokens, need more than {skip_first + 1}")
    return positions


def model_fingerprint(model, family):
    """Identify the loaded weights so a lens is only ever applied to the model it was fitted on.

    Hashes the dimensions, the unembedding, and one weight from the first and
    last block of the text decoder.  For Qwen2.5-VL this fingerprints the text
    decoder only and does not cover vision-encoder weights.  This is an identity
    check for local files, not a security boundary.
    """
    layout = _layout(model, family)
    blocks = layout.blocks
    digest = hashlib.sha256(FORMAT.encode())
    unembedding = layout.lm_head.weight
    digest.update(json.dumps([family, len(blocks), list(unembedding.shape)]).encode())
    chosen = [unembedding]
    for block in (blocks[0], blocks[-1]):
        largest = None
        for parameter in block.parameters():
            if parameter.ndim == 2 and (largest is None or parameter.numel() > largest.numel()):
                largest = parameter
        require(largest is not None, "model blocks have no weight matrices to fingerprint")
        chosen.append(largest)
    for tensor in chosen:
        digest.update(tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes())
    return digest.hexdigest()


def _validate_jacobian_inputs(model, family, input_ids, *, dim_batch, skip_first,
                              adapter_manager=None, adapter_id=None, adapter_scale=1.0,
                              adapter_rank_slice=None):
    require(type(dim_batch) is int and 1 <= dim_batch <= 256, "dim_batch must be an integer from 1 to 256")
    layout = _layout(model, family)
    blocks = layout.blocks
    last = len(blocks) - 1
    require(last >= 1, "The Jacobian lens needs a model with at least two layers")
    require(not any(module.training for module in model.modules()), "model must be in eval mode")
    require(not any(parameter.requires_grad for parameter in model.parameters()),
            "model parameters must not require gradients while fitting")
    binding = adapter_binding(adapter_manager, adapter_id, scale=adapter_scale,
                              rank_slice=adapter_rank_slice, model=model)
    if binding["adapter_id"] is not None:
        require(count_forward_hooks(model) == 0,
                "cannot apply adapter_id while forward hooks are already installed on the model; "
                "exit any active AdapterManager.applied(...) or foreign hook context first")
    device = layout.lm_head.weight.device
    require(torch.is_tensor(input_ids) and input_ids.dtype == torch.int64
            and input_ids.ndim == 2 and input_ids.shape[0] == 1 and input_ids.device == device,
            "input_ids must be an int64 tensor of shape [1, tokens] on the model's device")
    seq_len = int(input_ids.shape[1])
    require(seq_len <= layout.max_positions,
            f"prompt length {seq_len} exceeds model context limit {layout.max_positions}")
    require(bool((input_ids >= 0).all()) and bool((input_ids < layout.vocab_size).all()),
            "input_ids contains a token ID outside the vocabulary")
    reject_visual_tokens(model, family, input_ids)
    positions = valid_positions(seq_len, skip_first)
    return layout, seq_len, positions, binding


def prompt_jacobians(model, family, input_ids, *, dim_batch=DIM_BATCH, skip_first=SKIP_FIRST,
                     adapter_manager=None, adapter_id=None, adapter_scale=1.0, adapter_rank_slice=None):
    """Per-layer Jacobian estimate for one tokenised prompt.

    ``input_ids`` is a ``[1, tokens]`` integer tensor on the model's device.
    Returns ``(jacobians, valid_count)`` where ``jacobians[layer]`` is a
    ``[d_model, d_model]`` float32 CPU tensor for every layer below the last.

    The caller owns locking.  Model parameters (and any loaded LoRA tensors)
    must not require gradients; the graph is rooted at the first block's output,
    so no parameter gradient is ever computed or stored.  When ``adapter_manager``
    and ``adapter_id`` are provided, ``model`` must have no pre-installed forward
    hooks (preventing double-application) and fitting runs inside
    ``adapter_manager.applied(...)`` with guaranteed hook cleanup.  When called
    without ``adapter_id``, any pre-installed forward hooks remain active during
    the forward pass and this function returns raw matrices without provenance
    metadata, so callers feeding results into a ``base_fixed`` ``LensFit`` must
    ensure ``count_forward_hooks(model) == 0``.  For Qwen2.5-VL this runs the
    nested text decoder only; visual tokens and image inputs are not supported.
    """
    layout, seq_len, positions, binding = _validate_jacobian_inputs(
        model, family, input_ids, dim_batch=dim_batch, skip_first=skip_first,
        adapter_manager=adapter_manager, adapter_id=adapter_id,
        adapter_scale=adapter_scale, adapter_rank_slice=adapter_rank_slice,
    )
    decoder, blocks = layout.decoder, layout.blocks
    last = len(blocks) - 1

    outputs = {}

    def record(index):
        def hook(_module, _inputs, output):
            tensor = output if torch.is_tensor(output) else output[0]
            if index in outputs:
                raise RuntimeError(f"decoder block {index} ran more than once in one forward")
            if tuple(tensor.shape) != (dim_batch, seq_len, layout.hidden_size):
                raise RuntimeError("unexpected decoder block output shape")
            if index == 0:
                tensor.requires_grad_(True)     # root of the graph: nothing earlier is retained
            outputs[index] = tensor
        return hook

    lease = ModelLease(model)
    handles = []
    try:
        lease.acquire()
        adapter_ctx = (
            adapter_manager.applied(model, binding["adapter_id"], binding["adapter_scale"],
                                    rank_slice=binding["adapter_rank_slice"])
            if binding["adapter_id"] is not None else nullcontext()
        )
        with adapter_ctx:
            try:
                for index, block in enumerate(blocks):
                    handles.append(block.register_forward_hook(record(index)))
                with torch.inference_mode(False), torch.enable_grad():
                    batch_ids = input_ids.detach().clone().expand(dim_batch, -1)
                    decoder(input_ids=batch_ids, use_cache=False)
                    if len(outputs) != len(blocks):
                        raise RuntimeError("missing decoder block output during Jacobian forward")
                    target = outputs[last]                              # [dim_batch, tokens, d_model]
                    sources = [outputs[index] for index in range(last)]
                    width = target.shape[-1]
                    valid = torch.tensor(positions, dtype=torch.long, device=target.device)
                    rows = torch.arange(dim_batch, device=target.device)
                    cotangent = torch.zeros_like(target)
                    jacobians = [torch.zeros(width, width, dtype=torch.float32) for _ in sources]
                    starts = list(range(0, width, dim_batch))
                    for start in starts:
                        count = min(dim_batch, width - start)
                        # Batch element b carries output dimension start + b, at every valid target position.
                        cotangent.zero_()
                        cotangent[rows[:count, None], valid[None, :], start + rows[:count, None]] = 1.0
                        gradients = torch.autograd.grad(target, sources, grad_outputs=cotangent,
                                                        retain_graph=start != starts[-1])
                        for layer, gradient in enumerate(gradients):
                            chunk = gradient[:count].index_select(1, valid.to(gradient.device)).float().mean(dim=1)
                            jacobians[layer][start:start + count] = chunk.cpu()
                        del gradients
            finally:
                for handle in reversed(handles):
                    handle.remove()
                handles.clear()
                outputs.clear()
    finally:
        lease.release()
    for matrix in jacobians:
        require(bool(torch.isfinite(matrix).all()), "Jacobian estimate is not finite")
    return {layer: matrix for layer, matrix in enumerate(jacobians)}, len(positions)


def prompt_cotangent_jacobians(model, family, input_ids, cotangents, *, dim_batch=DIM_BATCH,
                               skip_first=SKIP_FIRST, adapter_manager=None, adapter_id=None,
                               adapter_scale=1.0, adapter_rank_slice=None):
    """Selected-cotangent ``U @ J_l`` estimate for one prompt without materialising full ``J_l``.

    ``cotangents`` is a frozen/detached real 2D tensor of shape ``[K, d_model]``.
    Returns ``({layer: [K, d_model] float32 CPU tensor}, valid_count)`` where row ``k``
    equals ``cotangents[k]^T J_l`` under the exact same position reduction as
    ``prompt_jacobians``.  Passing ``adapter_id`` requires ``count_forward_hooks(model) == 0``
    before applying; calling without ``adapter_id`` runs under any active foreign hooks
    without emitting provenance metadata.
    """
    layout, seq_len, positions, binding = _validate_jacobian_inputs(
        model, family, input_ids, dim_batch=dim_batch, skip_first=skip_first,
        adapter_manager=adapter_manager, adapter_id=adapter_id,
        adapter_scale=adapter_scale, adapter_rank_slice=adapter_rank_slice,
    )
    raw = torch.as_tensor(cotangents)
    require(raw.ndim == 2 and not raw.is_complex() and raw.dtype != torch.bool
            and 1 <= raw.shape[0] <= layout.hidden_size and raw.shape[1] == layout.hidden_size,
            f"cotangents must be a real 2D tensor of shape [1..{layout.hidden_size}, {layout.hidden_size}]")
    basis = raw.detach().to(device="cpu", dtype=torch.float32).clone()
    require(bool(torch.isfinite(basis).all()), "cotangents must be finite")
    k_count = int(basis.shape[0])
    effective_batch = min(dim_batch, k_count)
    decoder, blocks = layout.decoder, layout.blocks
    last = len(blocks) - 1

    outputs = {}

    def record(index):
        def hook(_module, _inputs, output):
            tensor = output if torch.is_tensor(output) else output[0]
            if index in outputs:
                raise RuntimeError(f"decoder block {index} ran more than once in one forward")
            if tuple(tensor.shape) != (effective_batch, seq_len, layout.hidden_size):
                raise RuntimeError("unexpected decoder block output shape")
            if index == 0:
                tensor.requires_grad_(True)
            outputs[index] = tensor
        return hook

    lease = ModelLease(model)
    handles = []
    try:
        lease.acquire()
        adapter_ctx = (
            adapter_manager.applied(model, binding["adapter_id"], binding["adapter_scale"],
                                    rank_slice=binding["adapter_rank_slice"])
            if binding["adapter_id"] is not None else nullcontext()
        )
        with adapter_ctx:
            try:
                for index, block in enumerate(blocks):
                    handles.append(block.register_forward_hook(record(index)))
                with torch.inference_mode(False), torch.enable_grad():
                    batch_ids = input_ids.detach().clone().expand(effective_batch, -1)
                    decoder(input_ids=batch_ids, use_cache=False)
                    if len(outputs) != len(blocks):
                        raise RuntimeError("missing decoder block output during cotangent Jacobian forward")
                    target = outputs[last]
                    sources = [outputs[index] for index in range(last)]
                    width = target.shape[-1]
                    valid = torch.tensor(positions, dtype=torch.long, device=target.device)
                    basis_dev = basis.to(device=target.device, dtype=target.dtype)
                    cotangent = torch.zeros_like(target)
                    projected = [torch.zeros(k_count, width, dtype=torch.float32) for _ in sources]
                    starts = list(range(0, k_count, effective_batch))
                    for start in starts:
                        count = min(effective_batch, k_count - start)
                        cotangent.zero_()
                        cotangent[:count, valid, :] = basis_dev[start:start + count, None, :]
                        gradients = torch.autograd.grad(target, sources, grad_outputs=cotangent,
                                                        retain_graph=start != starts[-1])
                        for layer, gradient in enumerate(gradients):
                            chunk = gradient[:count].index_select(1, valid.to(gradient.device)).float().mean(dim=1)
                            projected[layer][start:start + count] = chunk.cpu()
                        del gradients
            finally:
                for handle in reversed(handles):
                    handle.remove()
                handles.clear()
                outputs.clear()
    finally:
        lease.release()
    for matrix in projected:
        require(bool(torch.isfinite(matrix).all()), "Cotangent Jacobian estimate is not finite")
    return {layer: matrix for layer, matrix in enumerate(projected)}, len(positions)


class LensFit:
    """Running mean of per-prompt Jacobians (full exact or selected cotangent) for one model state."""

    def __init__(self, fingerprint, family, layer_count, width, *, skip_first=SKIP_FIRST, max_tokens=MAX_TOKENS,
                 base_fingerprint=None, adapter_id=None, adapter_weights_hash=None,
                 adapter_scale=None, adapter_rank_slice=None, site=SITE_BLOCK_OUTPUT,
                 estimator_mode=ESTIMATOR_FULL_EXACT, cotangents=None):
        require(family in FAMILIES, _UNSUPPORTED_FAMILY_MSG)
        require(estimator_mode in (ESTIMATOR_FULL_EXACT, ESTIMATOR_SELECTED_COTANGENT),
                "LensFit supports full_exact or selected_cotangent estimator_mode")
        self.base_fingerprint = fingerprint if base_fingerprint is None else base_fingerprint
        self.adapter_id = adapter_id
        self.adapter_weights_hash = adapter_weights_hash
        self.adapter_scale = None if adapter_id is None else _canonical_scale(adapter_scale)
        self.adapter_rank_slice = _canonical_rank_slice(adapter_rank_slice)
        self.site = site
        self.estimator_mode = estimator_mode
        if estimator_mode == ESTIMATOR_SELECTED_COTANGENT:
            require(cotangents is not None, "selected_cotangent LensFit requires cotangents")
            basis = torch.as_tensor(cotangents).detach().to(device="cpu", dtype=torch.float32).clone()
            require(basis.ndim == 2 and 1 <= basis.shape[0] <= width and basis.shape[1] == width
                    and bool(torch.isfinite(basis).all()),
                    "cotangents must be a finite [K, width] tensor")
            self.cotangents = basis
            self.cotangent_basis_hash = cotangent_basis_digest(basis)
            rows = int(basis.shape[0])
        else:
            require(cotangents is None, "cotangents is only valid for selected_cotangent mode")
            self.cotangents = None
            self.cotangent_basis_hash = None
            rows = width
        expected_fp = composite_lens_fingerprint(
            base_fingerprint=self.base_fingerprint, family=family, layer_count=layer_count, width=width,
            adapter_id=self.adapter_id, adapter_weights_hash=self.adapter_weights_hash,
            adapter_scale=self.adapter_scale, adapter_rank_slice=self.adapter_rank_slice,
            site=self.site, estimator_mode=self.estimator_mode,
            cotangent_basis_hash=self.cotangent_basis_hash,
        )
        require(fingerprint == expected_fp, "LensFit fingerprint does not match declared model/adapter binding")
        self.fingerprint, self.family = fingerprint, family
        self.layer_count, self.width = layer_count, width
        self.skip_first, self.max_tokens = skip_first, max_tokens
        self.sums = {layer: torch.zeros(rows, width, dtype=torch.float32) for layer in range(layer_count - 1)}
        self.prompts = 0
        self.positions = 0
        self.skipped = 0
        self.last_change = None
        self._fitted_prompts = []

    def add(self, jacobians, valid_count, *, token_ids=None):
        """Fold one prompt in; ``last_change`` is how far it moved the running mean (falls as 1/n)."""
        require(sorted(jacobians) == sorted(self.sums), "prompt Jacobians do not match the fitted layers")
        for layer, matrix in jacobians.items():
            require(tuple(matrix.shape) == tuple(self.sums[layer].shape),
                    "prompt Jacobian shape does not match LensFit")
        if token_ids is not None:
            self._fitted_prompts.append(_normalize_token_list(token_ids))
        if self.prompts:
            change = 0.0
            for layer, matrix in jacobians.items():
                mean = self.sums[layer] / self.prompts
                change = max(change, float((matrix - mean).norm() / ((self.prompts + 1) * mean.norm().clamp_min(1e-30))))
            self.last_change = change
        for layer, matrix in jacobians.items():
            self.sums[layer] += matrix
        self.prompts += 1
        self.positions += valid_count

    def lens(self):
        require(self.prompts > 0, "no prompt was long enough to fit on")
        matrices = {layer: total / self.prompts for layer, total in self.sums.items()}
        p_hash = (
            prompt_set_digest(self._fitted_prompts, skip_first=self.skip_first, max_tokens=self.max_tokens)
            if len(self._fitted_prompts) == self.prompts else None
        )
        return JacobianLens(
            matrices, fingerprint=self.fingerprint, family=self.family,
            layer_count=self.layer_count, prompts=self.prompts, positions=self.positions,
            skip_first=self.skip_first, max_tokens=self.max_tokens,
            base_fingerprint=self.base_fingerprint, adapter_id=self.adapter_id,
            adapter_weights_hash=self.adapter_weights_hash, adapter_scale=self.adapter_scale,
            adapter_rank_slice=self.adapter_rank_slice, site=self.site,
            prompt_set_hash=p_hash, estimator_mode=self.estimator_mode,
            cotangents=self.cotangents, cotangent_basis_hash=self.cotangent_basis_hash,
        )


class JacobianLens:
    """Fitted ``J_l`` (or ``U @ J_l``) matrices for every layer below the last, bound to one model/adapter state."""

    def __init__(self, matrices, *, fingerprint, family, layer_count, prompts, positions, skip_first, max_tokens,
                 origin="fitted in this app", base_fingerprint=None, adapter_id=None,
                 adapter_weights_hash=None, adapter_scale=None, adapter_rank_slice=None,
                 site=SITE_BLOCK_OUTPUT, prompt_set_hash=None, estimator_mode=ESTIMATOR_FULL_EXACT,
                 cotangents=None, cotangent_basis_hash=None):
        support = modality_support(family)
        require(site in SITES, f"unsupported lens site: {site}")
        require(estimator_mode in (ESTIMATOR_FULL_EXACT, ESTIMATOR_SELECTED_COTANGENT),
                "JacobianLens supports full_exact or selected_cotangent estimator_mode")
        require(matrices and sorted(matrices) == list(range(layer_count - 1)),
                "a Jacobian lens needs one matrix for every layer below the last")
        first_matrix = next(iter(matrices.values()))
        require(first_matrix.ndim == 2, "Jacobian matrices must be 2D")
        rows, width = int(first_matrix.shape[0]), int(first_matrix.shape[1])
        if estimator_mode == ESTIMATOR_FULL_EXACT:
            require(rows == width, "full_exact Jacobian matrices must be square")
            require(cotangents is None and cotangent_basis_hash is None,
                    "full_exact lens cannot include cotangents")
            clean_cotangents = None
            clean_cotangent_hash = None
        else:
            require(cotangents is not None, "selected_cotangent lens requires cotangents")
            clean_cotangents = torch.as_tensor(cotangents).detach().to(device="cpu", dtype=torch.float32).clone()
            require(tuple(clean_cotangents.shape) == (rows, width)
                    and bool(torch.isfinite(clean_cotangents).all()),
                    "selected_cotangent cotangents shape must match [K, width] and be finite")
            computed_hash = cotangent_basis_digest(clean_cotangents)
            if cotangent_basis_hash is not None:
                require(cotangent_basis_hash == computed_hash, "cotangent_basis_hash does not match cotangents")
            clean_cotangent_hash = computed_hash
        for matrix in matrices.values():
            require(tuple(matrix.shape) == (rows, width) and bool(torch.isfinite(matrix).all()),
                    "Jacobian matrices must be finite and have consistent shape")

        resolved_base_fp = fingerprint if base_fingerprint is None else base_fingerprint
        resolved_scale = None if adapter_id is None else _canonical_scale(adapter_scale)
        resolved_slice = _canonical_rank_slice(adapter_rank_slice)
        expected_fp = composite_lens_fingerprint(
            base_fingerprint=resolved_base_fp, family=family, layer_count=layer_count, width=width,
            adapter_id=adapter_id, adapter_weights_hash=adapter_weights_hash,
            adapter_scale=resolved_scale, adapter_rank_slice=resolved_slice,
            site=site, estimator_mode=estimator_mode, cotangent_basis_hash=clean_cotangent_hash,
        )
        require(fingerprint == expected_fp,
                "JacobianLens fingerprint does not match its declared base/adapter/estimator metadata")
        if prompt_set_hash is not None:
            _validate_hex64(prompt_set_hash, "prompt_set_hash")

        self.matrices = {layer: matrix.to(torch.float32) for layer, matrix in matrices.items()}
        self.fingerprint = fingerprint
        self.base_fingerprint = resolved_base_fp
        self.family, self.layer_count, self.width = family, layer_count, width
        self.cotangent_count = rows if estimator_mode == ESTIMATOR_SELECTED_COTANGENT else None
        self.prompts, self.positions = prompts, positions
        self.skip_first, self.max_tokens = skip_first, max_tokens
        self.origin = str(origin)[:200]
        self.modality_scope = support["modality_scope"]
        self.text_decoder_supported = support["text_decoder_supported"]
        self.visual_tokens_supported = support["visual_tokens_supported"]
        self.decoder_path = support["decoder_path"]
        self.block_prefix = support["block_prefix"]
        self.lens_basis = LENS_BASIS_BASE if adapter_id is None else LENS_BASIS_ADAPTED
        self.adapter_id = adapter_id
        self.adapter_weights_hash = adapter_weights_hash
        self.adapter_scale = resolved_scale
        self.adapter_rank_slice = resolved_slice
        self.site = site
        self.prompt_set_hash = prompt_set_hash
        self.estimator_mode = estimator_mode
        self.cotangents = clean_cotangents
        self.cotangent_basis_hash = clean_cotangent_hash
        self.artifact_fingerprint = artifact_composite_fingerprint(
            state_fingerprint=self.fingerprint, base_fingerprint=self.base_fingerprint,
            family=self.family, layer_count=self.layer_count, width=self.width,
            adapter_id=self.adapter_id, adapter_weights_hash=self.adapter_weights_hash,
            adapter_scale=self.adapter_scale, adapter_rank_slice=self.adapter_rank_slice,
            site=self.site, prompt_set_hash=self.prompt_set_hash,
            estimator_mode=self.estimator_mode, cotangent_basis_hash=self.cotangent_basis_hash,
        )

    def summary(self):
        total_bytes = sum(matrix.numel() * 4 for matrix in self.matrices.values())
        if self.cotangents is not None:
            total_bytes += self.cotangents.numel() * 4
        return {"method": "jacobian", "family": self.family, "prompts": self.prompts,
                "positions": self.positions, "origin": self.origin,
                "layers": self.layer_count - 1, "layer_count": self.layer_count, "width": self.width,
                "skip_first": self.skip_first, "max_tokens": self.max_tokens,
                "bytes": total_bytes,
                "fingerprint": self.fingerprint,
                "base_fingerprint": self.base_fingerprint,
                "artifact_fingerprint": self.artifact_fingerprint,
                "lens_basis": self.lens_basis,
                "adapter_id": self.adapter_id,
                "adapter_weights_hash": self.adapter_weights_hash,
                "adapter_scale": self.adapter_scale,
                "adapter_rank_slice": self.adapter_rank_slice,
                "site": self.site,
                "prompt_set_hash": self.prompt_set_hash,
                "estimator_mode": self.estimator_mode,
                "cotangent_count": self.cotangent_count,
                "cotangent_basis_hash": self.cotangent_basis_hash,
                "modality_scope": self.modality_scope,
                "text_decoder_supported": self.text_decoder_supported,
                "visual_tokens_supported": self.visual_tokens_supported,
                "decoder_path": self.decoder_path}

    def transport(self, hidden, layer):
        """Carry ``[..., width]`` residuals at ``layer`` into the final layer's basis: ``J_l @ h``."""
        require(self.estimator_mode == ESTIMATOR_FULL_EXACT,
                "selected_cotangent lenses cannot perform full-width residual transport; use project_cotangents")
        matrix = self.matrices[layer].to(device=hidden.device, dtype=hidden.dtype)
        return hidden @ matrix.T

    def project_cotangents(self, hidden, layer):
        """Project ``[..., width]`` residuals at ``layer`` onto the fitted cotangent basis: ``(U @ J_l) @ h``."""
        require(self.estimator_mode == ESTIMATOR_SELECTED_COTANGENT,
                "project_cotangents requires a selected_cotangent Jacobian lens")
        matrix = self.matrices[layer].to(device=hidden.device, dtype=hidden.dtype)
        return hidden @ matrix.T

    def save(self, path):
        """Write a safetensors file (no pickle) atomically, with the fit's provenance in its header."""
        from safetensors.torch import save_file
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        metadata = {"format": FORMAT, "fingerprint": self.fingerprint,
                    "base_fingerprint": self.base_fingerprint,
                    "artifact_fingerprint": self.artifact_fingerprint,
                    "family": self.family,
                    "layer_count": str(self.layer_count), "prompts": str(self.prompts),
                    "positions": str(self.positions), "skip_first": str(self.skip_first),
                    "max_tokens": str(self.max_tokens), "origin": self.origin,
                    "modality_scope": self.modality_scope,
                    "text_decoder_supported": "true",
                    "visual_tokens_supported": "false",
                    "decoder_path": self.decoder_path,
                    "lens_basis": self.lens_basis,
                    "adapter_id": "" if self.adapter_id is None else self.adapter_id,
                    "adapter_weights_hash": "" if self.adapter_weights_hash is None else self.adapter_weights_hash,
                    "adapter_scale": "" if self.adapter_scale is None else repr(self.adapter_scale),
                    "adapter_scale_hex": "" if self.adapter_scale is None else _scale_hex(self.adapter_scale),
                    "adapter_rank_slice": "" if self.adapter_rank_slice is None else json.dumps(self.adapter_rank_slice),
                    "site": self.site,
                    "prompt_set_hash": "" if self.prompt_set_hash is None else self.prompt_set_hash,
                    "estimator_mode": self.estimator_mode,
                    "cotangent_basis_hash": "" if self.cotangent_basis_hash is None else self.cotangent_basis_hash,
                    "estimator": "cotangents summed over valid target positions, mean over valid source positions"}
        tensors = {f"layer.{layer}": matrix.contiguous() for layer, matrix in self.matrices.items()}
        if self.cotangents is not None:
            tensors["cotangents"] = self.cotangents.contiguous()
        temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
        try:
            save_file(tensors, str(temporary), metadata=metadata)
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()

    @classmethod
    def load(cls, path, *, max_bytes=8 * 1024**3):
        from safetensors import safe_open
        path = Path(path)
        require(path.is_file() and path.stat().st_size <= max_bytes, "Jacobian lens file is missing or too large")
        with safe_open(str(path), framework="pt", device="cpu") as source:
            metadata = source.metadata() or {}
            require(metadata.get("format") == FORMAT, "not a Model Looking Glass Jacobian lens file")
            family = metadata.get("family")
            support = modality_support(family)
            scope = metadata.get("modality_scope", MODALITY_SCOPE)
            require(scope == MODALITY_SCOPE, "unsupported Jacobian lens modality scope")
            require(metadata.get("text_decoder_supported", "true") == "true"
                    and metadata.get("visual_tokens_supported", "false") == "false",
                    "Jacobian lens file declares unsupported modality flags")
            decoder_path = metadata.get("decoder_path", support["decoder_path"])
            require(decoder_path == support["decoder_path"],
                    "Jacobian lens decoder path does not match its declared family")
            for key in ("fingerprint", "layer_count", "prompts", "positions", "skip_first", "max_tokens"):
                require(key in metadata, f"Jacobian lens metadata is missing {key}")

            lens_basis = metadata.get("lens_basis", LENS_BASIS_BASE)
            require(lens_basis in LENS_BASES, f"unsupported Jacobian lens_basis: {lens_basis}")
            site = metadata.get("site", SITE_BLOCK_OUTPUT)
            estimator_mode = metadata.get("estimator_mode", ESTIMATOR_FULL_EXACT)
            require(estimator_mode in (ESTIMATOR_FULL_EXACT, ESTIMATOR_SELECTED_COTANGENT),
                    f"unsupported Jacobian lens estimator_mode: {estimator_mode}")
            base_fp = metadata.get("base_fingerprint") or metadata["fingerprint"]
            raw_adapter_id = metadata.get("adapter_id", "") or None
            raw_weights_hash = metadata.get("adapter_weights_hash", "") or None
            raw_scale = metadata.get("adapter_scale", "")
            raw_scale_hex = metadata.get("adapter_scale_hex", "")
            raw_slice = metadata.get("adapter_rank_slice", "")
            prompt_set_hash = metadata.get("prompt_set_hash", "") or None
            cotangent_basis_hash = metadata.get("cotangent_basis_hash", "") or None

            if lens_basis == LENS_BASIS_BASE:
                require(raw_adapter_id is None and raw_weights_hash is None
                        and not raw_scale and not raw_scale_hex and not raw_slice,
                        "base_fixed Jacobian lens cannot carry adapter metadata")
                adapter_scale = None
                adapter_rank_slice = None
            else:
                require(raw_adapter_id is not None and raw_weights_hash is not None and bool(raw_scale),
                        "adapted Jacobian lens is missing required adapter metadata")
                require("artifact_fingerprint" in metadata and "base_fingerprint" in metadata,
                        "adapted Jacobian lens is missing composite fingerprint provenance")
                try:
                    adapter_scale = _canonical_scale(float(raw_scale))
                except (TypeError, ValueError) as error:
                    raise ValueError("adapted Jacobian lens has invalid adapter_scale") from error
                if raw_scale_hex:
                    require(raw_scale_hex == _scale_hex(adapter_scale),
                            "adapted Jacobian lens adapter_scale_hex does not match adapter_scale")
                if raw_slice:
                    try:
                        adapter_rank_slice = _canonical_rank_slice(json.loads(raw_slice))
                    except (ValueError, json.JSONDecodeError) as error:
                        raise ValueError("adapted Jacobian lens has invalid adapter_rank_slice") from error
                else:
                    adapter_rank_slice = None

            layer_count = int(metadata["layer_count"])
            keys = set(source.keys())
            matrices = {}
            for layer in range(layer_count - 1):
                key = f"layer.{layer}"
                require(key in keys, f"Jacobian lens file is missing tensor {key}")
                matrices[layer] = source.get_tensor(key)
            cotangents = None
            if estimator_mode == ESTIMATOR_SELECTED_COTANGENT:
                require("cotangents" in keys, "selected_cotangent Jacobian lens is missing cotangents tensor")
                require("artifact_fingerprint" in metadata,
                        "selected_cotangent Jacobian lens is missing artifact_fingerprint")
                cotangents = source.get_tensor("cotangents")
            else:
                require("cotangents" not in keys, "full_exact Jacobian lens has unexpected cotangents tensor")

        lens = cls(
            matrices, fingerprint=metadata["fingerprint"], family=family,
            layer_count=layer_count, prompts=int(metadata["prompts"]), positions=int(metadata["positions"]),
            skip_first=int(metadata["skip_first"]), max_tokens=int(metadata["max_tokens"]),
            origin=metadata.get("origin", "fitted in this app"),
            base_fingerprint=base_fp, adapter_id=raw_adapter_id,
            adapter_weights_hash=raw_weights_hash, adapter_scale=adapter_scale,
            adapter_rank_slice=adapter_rank_slice, site=site, prompt_set_hash=prompt_set_hash,
            estimator_mode=estimator_mode, cotangents=cotangents,
            cotangent_basis_hash=cotangent_basis_hash,
        )
        if "artifact_fingerprint" in metadata:
            require(metadata["artifact_fingerprint"] == lens.artifact_fingerprint,
                    "Jacobian lens artifact_fingerprint does not match its metadata")
        return lens

    @classmethod
    def from_reference_file(cls, path, *, fingerprint, family, layer_count, width, max_bytes=8 * 1024**3):
        """Read a lens saved by Anthropic's ``jlens`` library, such as the published Neuronpedia lenses.

        Those files are ``torch.save`` dictionaries; they are read with
        ``weights_only=True``, which loads tensors and plain values but runs no
        code from the file.  The file does not say which model it belongs to, so
        only its shape can be checked against the loaded model.
        """
        path = Path(path)
        require(path.is_file() and path.stat().st_size <= max_bytes, "lens file is missing or too large")
        try:
            data = torch.load(str(path), map_location="cpu", weights_only=True)
        except Exception as error:
            raise ValueError(f"could not read the lens file as tensors only ({type(error).__name__})") from error
        require(isinstance(data, dict) and isinstance(data.get("J"), dict), "not a jlens file: no 'J' dictionary of matrices")
        provenance = data.get("provenance") if isinstance(data.get("provenance"), dict) else {}
        target = provenance.get("target_layer")
        require(target in (None, layer_count - 1, -1), "this lens maps to a layer other than the model's last")
        require(provenance.get("stream_reduce") in (None, "none"), "this lens reads a combined stream the app does not capture")
        require(sorted(data["J"]) == list(range(layer_count - 1)),
                f"this lens has matrices for layers {sorted(data['J'])[:3]}..., but the loaded model needs 0 to {layer_count - 2}")
        require(data.get("d_model") == width and all(torch.is_tensor(m) and tuple(m.shape) == (width, width)
                                                      for m in data["J"].values()),
                f"this lens is for a model of another width; the loaded model's width is {width}")
        prompts = data.get("n_prompts")
        require(type(prompts) is int and prompts > 0, "lens file has no prompt count")
        return cls({layer: matrix.to(torch.float32) for layer, matrix in data["J"].items()},
                   fingerprint=fingerprint, family=family, layer_count=layer_count, prompts=prompts, positions=0,
                   skip_first=SKIP_FIRST, max_tokens=MAX_TOKENS, origin="imported from " + path.name)


def lens_path(root, fingerprint):
    """Where the lens for one model fingerprint lives under the app's lens folder."""
    require(type(fingerprint) is str and len(fingerprint) == 64 and all(c in "0123456789abcdef" for c in fingerprint),
            "invalid model fingerprint")
    return Path(root) / f"{fingerprint[:32]}.safetensors"


def split_passages(text, tokenizer, *, max_tokens=MAX_TOKENS, skip_first=SKIP_FIRST, limit=1000):
    """Turn plain text into fitting prompts: one per blank-line-separated passage that is long enough.

    A passage longer than ``max_tokens`` is cut into consecutive windows, so a
    single long document also works.  Returns a list of token-ID lists.
    """
    prompts = []
    for passage in text.replace("\r\n", "\n").split("\n\n"):
        passage = " ".join(passage.split())
        if not passage:
            continue
        ids = tokenizer(passage, add_special_tokens=True)["input_ids"]
        for start in range(0, len(ids), max_tokens):
            window = ids[start:start + max_tokens]
            if len(window) > skip_first + 1:
                prompts.append(window)
            if len(prompts) >= limit:
                return prompts
    return prompts


def backward_passes(width, dim_batch=DIM_BATCH):
    return math.ceil(width / dim_batch)
