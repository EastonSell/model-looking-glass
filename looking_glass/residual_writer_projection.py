"""Bounded, supplied-factor LoRA residual-writer orientation diagnostic.

No model access or artifact fitting. See docs/RESIDUAL_WRITER_PROJECTION.md for
the coordinate-only o_proj caveat and the marginal covariance interpretation.
"""
from __future__ import annotations

import copy
import json
import math
import re

import torch

from .app_adapters import low_rank_svd
from .jacobian_lens import require
from .readout_rotation import _provenance

MAX_WIDTH = 16384
MAX_RANK = 64
MAX_ROWS = 256
MAX_ELEMENTS = 4_194_304
MAX_CUTOFFS = 32
_WRITER = re.compile(r"(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?(?:model\.)?"
                     r"layers\.(\d+)\.(self_attn\.o_proj|mlp\.down_proj)")


def _matrix(tensor, name):
    require(torch.is_tensor(tensor) and tensor.layout == torch.strided
            and tensor.device.type == "cpu" and tensor.ndim == 2
            and tensor.is_floating_point() and all(0 < n <= MAX_WIDTH for n in tensor.shape),
            f"{name} must be a bounded real floating CPU matrix")


def _samples(metadata):
    require(type(metadata) is dict and set(metadata) == {
        "sample_ids", "sample_weights", "sample_set_hash", "measurement"}, "declare sample provenance")
    result = copy.deepcopy(metadata)
    for key in ("sample_set_hash", "measurement"):
        require(type(result[key]) is str and bool(result[key].strip()), f"declare {key}")
    ids, weights = result["sample_ids"], result["sample_weights"]
    require(type(ids) is list and 1 <= len(ids) <= MAX_ROWS
            and all(type(i) is str and i.strip() for i in ids) and len(set(ids)) == len(ids),
            "declare unique ordered sample IDs")
    require(type(weights) is list and len(weights) == len(ids)
            and all(type(w) in (int, float) and math.isfinite(w) and w >= 0. for w in weights)
            and any(w > 0. for w in weights), "invalid sample weights")
    w = torch.tensor(weights, dtype=torch.float64)
    w /= w.max()
    result["sample_weights"] = (w / w.sum()).tolist()
    return result


def _measure(coordinates, core, eigenvalues, cutoffs, resolution_bound=0.):
    """Columns are U @ core with orthonormal U; coordinates = V_G @ U."""
    require(bool(torch.isfinite(core).all()), "energy exceeds float64 range")
    scale = float(core.abs().max())
    normalized = core / scale if scale else core
    denominator = float(normalized.square().sum())
    norm2 = scale * scale * denominator
    require(math.isfinite(norm2) and (not scale or norm2 > 0.), "energy exceeds float64 range")
    resolved = denominator > 0. and scale * math.sqrt(denominator) > resolution_bound
    projected = (coordinates @ normalized).square().sum(dim=1)
    sensitivity = float((eigenvalues * projected).sum()) / denominator if resolved else None
    curves = []
    for cutoff in cutoffs:
        active = eigenvalues > cutoff * eigenvalues[0]
        fraction = min(1., max(0., float(projected[active].sum()) / denominator)) if resolved else None
        curves.append({"relative_eigenvalue_cutoff": cutoff, "supported_rank": int(active.sum()),
                       "active_energy_fraction": fraction,
                       "low_sensitivity_energy_fraction": 1. - fraction if fraction is not None else None})
    return {"energy_denominator": norm2, "normalized_sensitivity_energy": sensitivity,
            "norm_resolution_bound": resolution_bound,
            "undefined_reason": "zero_energy" if not denominator else
                "below_numerical_resolution" if not resolved else None, "curves": curves}


@torch.inference_mode()
def project_residual_writer(a, b, sensitivity_factor, *, writer_provenance, sensitivity_provenance,
                            source_layer, multiplier=1., scale=1., rank_slice=None,
                            relative_cutoffs=(1e-8, 1e-4, 1e-2), input_factor=None,
                            captured_dh_factor=None, sample_provenance=None):
    """Project W=scale*multiplier*B@A onto G=F.T@F without forming W/G/C.

    A[r,input], B[residual,r], F[prompt*output,residual]. Optional H[sample,input]
    defines C=H.T@H; optional D[sample,residual] defines measured dh rows. F/H/D
    already include their declared square-root weights. Input C is uncentered.
    """
    require(type(writer_provenance) is dict and set(writer_provenance) == {
        "model_fingerprint", "adapter_fingerprint", "module_path"}, "declare writer provenance")
    wp = copy.deepcopy(writer_provenance)
    require(all(type(v) is str and v.strip() for v in wp.values()), "writer identity must be nonempty")
    path = _WRITER.fullmatch(wp["module_path"])
    require(path is not None, "only self_attn.o_proj and mlp.down_proj residual writers are supported")
    require(type(source_layer) is int and source_layer >= 0 and source_layer == int(path[1]),
            "source layer must match residual writer")
    require(type(sensitivity_provenance) is dict, "declare sensitivity provenance")
    condition = sensitivity_provenance.get("condition")
    kind = condition.get("kind") if type(condition) is dict else None
    require(kind in ("base", "adapter"), "declare sensitivity condition")
    sp = _provenance(sensitivity_provenance, kind)
    require(wp["model_fingerprint"] == sp["model_fingerprint"], "writer/sensitivity base fingerprint mismatch")
    for value in (multiplier, scale):
        require(type(value) in (int, float) and math.isfinite(value), "scale and multiplier must be finite")
    cutoffs = list(relative_cutoffs)
    require(0 < len(cutoffs) <= MAX_CUTOFFS and all(type(c) in (int, float)
            and math.isfinite(c) and 0. <= c < 1. for c in cutoffs)
            and len(set(cutoffs)) == len(cutoffs), "invalid cutoff sweep")
    tensors = [(a, "A"), (b, "B"), (sensitivity_factor, "F")]
    if input_factor is not None:
        tensors.append((input_factor, "H"))
    if captured_dh_factor is not None:
        tensors.append((captured_dh_factor, "D"))
    for tensor, name in tensors:
        _matrix(tensor, name)
    rank, inputs, width = a.shape[0], a.shape[1], b.shape[0]
    require(rank <= min(MAX_RANK, inputs, width) and b.shape[1] == rank, "invalid low-rank A/B shapes")
    rows = len(sp["prompt_ids"]) * len(sp["output_indices"])
    require(rows <= MAX_ROWS and tuple(sensitivity_factor.shape) == (rows, width), "invalid sensitivity factor shape")
    require(max(sp["output_indices"]) < width and (sp["output_scope"] != "full_output"
            or len(sp["output_indices"]) == width), "invalid output scope/coordinates")
    bounds = None
    if rank_slice is not None:
        require(type(rank_slice) in (list, tuple) and len(rank_slice) == 2
                and all(type(i) is int for i in rank_slice) and 0 <= rank_slice[0] < rank_slice[1] <= rank,
                "invalid singular rank_slice")
        bounds = list(rank_slice)
    samples = _samples(sample_provenance) if len(tensors) > 3 else None
    require(samples is not None or sample_provenance is None, "sample provenance requires H or D")
    for tensor, name in tensors[3:]:
        require(tuple(tensor.shape) == (len(samples["sample_ids"]), inputs if name == "H" else width),
                f"invalid {name} sample shape")
    require(sum(t.numel() for t, _ in tensors) <= MAX_ELEMENTS, "input element budget exceeded")
    # All preflight occurs before any decomposition or float64 copies.
    zero_f = torch.tensor([w == 0. or q == 0. for w in sp["prompt_weights"] for q in sp["output_weights"]])
    for tensor, name in tensors:
        require(bool(torch.isfinite(tensor).all()), f"{name} must be finite")
        if name == "F":
            require(not bool(tensor[zero_f].any()), "zero-weight sensitivity rows must be zero")
        if name in ("H", "D"):
            zero = torch.tensor([w == 0. for w in samples["sample_weights"]])
            require(not bool(tensor[zero].any()), "zero-weight sample rows must be zero")
    copied = {name: tensor.detach().to(torch.float64).clone() for tensor, name in tensors}
    combined_scale = multiplier * scale
    require(math.isfinite(combined_scale), "combined scale exceeds float64 range")
    # Normalize the two factors independently before the rank-sized core
    # product. Otherwise reciprocal LoRA factor gauges can overflow internally.
    ascale = float(copied["A"].abs().max()) or 1.
    bscale = float(copied["B"].abs().max()) or 1.
    update_scale = ascale * bscale * abs(combined_scale)
    require(math.isfinite(update_scale) and (not combined_scale or update_scale > 0.),
            "update scale exceeds float64 range")
    aa, bb = copied["A"] / ascale, copied["B"] / bscale
    u, singular, vh = low_rank_svd(aa, bb, -1. if combined_scale < 0. else 1.)
    singular *= update_scale
    require(bool(torch.isfinite(singular).all()), "update exceeds float64 range")
    # Ratios of an update that disappears at QR/core-product precision cannot
    # be interpreted. This relative error floor preserves small well-scaled W.
    resolution = max(inputs, width) * torch.finfo(torch.float64).eps * float(aa.norm()) * float(bb.norm()) * update_scale
    if bounds is not None:
        part = slice(*bounds)
        u, singular, vh = u[:, part], singular[part], vh[part]
    f = copied["F"]
    fscale = float(f.abs().max()) or 1.
    require(math.isfinite(fscale * fscale) and fscale * fscale > 0., "sensitivity exceeds float64 range")
    _, fs, basis = torch.linalg.svd(f / fscale, full_matrices=False)
    eigenvalues = fs.square() * (fscale * fscale)
    require(bool(torch.isfinite(eigenvalues).all()) and not bool(((fs > 0.) & (eigenvalues == 0.)).any()),
            "sensitivity exceeds float64 range")
    coordinates = basis @ u
    isotropic = _measure(coordinates, torch.diag(singular), eigenvalues, cutoffs, resolution)
    weighted = None if input_factor is None else _measure(
        coordinates, singular[:, None] * (vh @ copied["H"].T), eigenvalues, cutoffs,
        resolution * float(copied["H"].norm()))
    # D is already in residual coordinates; its columns need no low-rank basis.
    empirical = None
    if captured_dh_factor is not None:
        dh = copied["D"].T
        # A thin QR makes the same orthonormal-basis metric usable for arbitrary D.
        q, core = torch.linalg.qr(dh, mode="reduced")
        empirical = _measure(basis @ q, core, eigenvalues, cutoffs)
    differences = []
    if empirical is not None:
        for i, point in enumerate(empirical["curves"]):
            row = {"relative_eigenvalue_cutoff": point["relative_eigenvalue_cutoff"]}
            for name, metric in (("isotropic", isotropic), ("input_weighted", weighted)):
                observed = point["low_sensitivity_energy_fraction"]
                predicted = metric["curves"][i]["low_sensitivity_energy_fraction"] if metric else None
                row[f"empirical_minus_{name}_low_sensitivity_fraction"] = (
                    observed - predicted if observed is not None and predicted is not None else None)
            differences.append(row)
    report = {"format": "model-looking-glass-residual-writer-v1", "source_layer": source_layer,
              "writer_provenance": wp, "sensitivity_provenance": sp, "sample_provenance": samples,
              "multiplier": multiplier, "scale": scale, "rank_slice": bounds,
              "relative_cutoffs": cutoffs, "singular_values": singular.tolist(),
              "sensitivity_eigenvalues": eigenvalues.tolist(), "implicit_zero_eigenvalues": width - len(eigenvalues),
              "isotropic": isotropic, "input_weighted": weighted, "empirical_dh": empirical,
              "empirical_comparison": differences, "behavioral_verification": "not_evaluated",
              "projection_scope": "raw_o_proj_coordinates_at_post_block_basis; MLP_transport_omitted"
                  if path[2] == "self_attn.o_proj" else "down_proj_coordinates_at_post_block_basis",
              "scope": "Supplied-factor local orientation only. C and G are marginal second moments, not "
                       "paired prompt-response energy. Captured dh is caller-supplied; no capture/behavioral "
                       "validation is performed. A low-sensitivity fraction does not prove silence or causality."}
    try:
        json.dumps(report, allow_nan=False)
    except ValueError as exc:
        raise ValueError("projection exceeded finite float64 range") from exc
    return report
