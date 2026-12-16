"""Explicit CPU comparison of supplied matched base/adapted sensitivity factors.

No model access, fitting, artifact reuse, or implicit experiments. Factors are
weighted *per-prompt* Jacobian rows, not a prompt-mean Jacobian. See the contract
in docs/READOUT_ROTATION.md before constructing inputs.
"""
from __future__ import annotations

import copy
import json
import math

import torch

from .jacobian_lens import require

MAX_LAYERS = 32
MAX_ROWS = 256
MAX_WIDTH = 16384
MAX_ELEMENTS = 4_194_304  # both conditions, all layers; CPU float64 copies
MAX_CURVE_POINTS = 128

_MEASUREMENT = ("model_fingerprint", "prompt_set_hash", "prompt_ids", "prompt_weights",
                "output_basis", "output_indices", "output_weights", "output_scope",
                "source_site", "position_reduction", "estimator")


def _provenance(value, kind):
    require(type(value) is dict and set(value) == set(_MEASUREMENT) | {"condition"},
            "provenance must declare exactly the measurement fields and condition")
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("provenance must be finite JSON metadata") from exc
    result = copy.deepcopy(value)
    for name in ("model_fingerprint", "prompt_set_hash", "output_basis", "position_reduction"):
        require(type(result[name]) is str and bool(result[name].strip()), f"declare {name}")
    ids = result["prompt_ids"]
    require(type(ids) is list and 1 <= len(ids) <= 128
            and all(type(key) is str and key.strip() for key in ids)
            and len(set(ids)) == len(ids), "declare unique ordered prompt IDs")
    indices = result["output_indices"]
    require(type(indices) is list and 1 <= len(indices) <= MAX_ROWS
            and all(type(i) is int and i >= 0 for i in indices)
            and len(set(indices)) == len(indices), "declare unique output indices")
    for name, count in (("prompt_weights", len(ids)), ("output_weights", len(indices))):
        weights = result[name]
        require(type(weights) is list and len(weights) == count
                and all(type(w) in (int, float) and math.isfinite(w) and w >= 0. for w in weights)
                and any(w > 0. for w in weights), f"invalid {name}")
    # Prompt weights normalize, output metric weights do not.
    weights = torch.tensor(result["prompt_weights"], dtype=torch.float64)
    weights /= weights.max()
    result["prompt_weights"] = (weights / weights.sum()).tolist()
    require(result["output_scope"] in ("full_output", "selected_output_approximation"),
            "declare full or selected output scope")
    require(result["source_site"] == "post_block_residual"
            and result["estimator"] == "prompt_second_moment",
            "requires post-block residual per-prompt second-moment factors")
    condition = result["condition"]
    require(type(condition) is dict and condition.get("kind") == kind, f"expected {kind} condition")
    if kind == "base":
        require(set(condition) == {"kind"}, "base condition has no adapter fields")
    else:
        require(set(condition) == {"kind", "adapter_fingerprint", "scale", "rank_slice"},
                "adapter condition requires fingerprint, scale and rank_slice")
        require(type(condition["adapter_fingerprint"]) is str and condition["adapter_fingerprint"].strip(),
                "declare adapter weights fingerprint")
        require(type(condition["scale"]) in (int, float) and math.isfinite(condition["scale"]),
                "adapter scale must be finite")
        bounds = condition["rank_slice"]
        require(bounds is None or (type(bounds) is list and len(bounds) == 2
                and all(type(i) is int for i in bounds) and 0 <= bounds[0] < bounds[1]),
                "invalid adapter rank_slice")
    return result


def _spectrum(factor):
    # Thin SVD: no null-space completion. The omitted eigenvalues are zero.
    _, singular, vectors = torch.linalg.svd(factor, full_matrices=False)
    eigenvalues = singular.square()
    require(not bool(((singular > 0.) & (eigenvalues == 0.)).any()),
            "operator dynamic range exceeds float64 range")
    return singular, eigenvalues, vectors


def _norm(values):
    # Avoid squaring very small eigenvalues again when computing ||G||_F.
    largest = float(values.abs().max())
    return largest * float((values / largest).norm()) if largest else 0.


def _curve(a, b, ranks, cutoffs, gap_rtol):
    sa, ea, va = a
    sb, eb, vb = b
    points = []
    for cutoff in cutoffs:
        ra = int((ea > cutoff * ea[0]).sum())
        rb = int((eb > cutoff * eb[0]).sum())
        ratios = [float(sb[i] / sa[i]) if i < min(ra, rb) else None for i in range(len(sa))]
        for k in ranks:
            point = {"relative_eigenvalue_cutoff": cutoff, "requested_rank": k,
                     "base_supported_rank": ra, "adapted_supported_rank": rb,
                     "sorted_singular_value_ratios": ratios,
                     "principal_angles_radians": None, "grassmann_overlap": None,
                     "projector_frobenius_distance": None,
                     "base_boundary_relative_gap": None, "adapted_boundary_relative_gap": None}
            if k > min(ra, rb):
                point["undefined_reason"] = "rank_exceeds_supported_subspace"
            else:
                gaps = [float((e[k - 1] - (e[k] if k < len(e) else 0.)) / e[0]) for e in (ea, eb)]
                point["base_boundary_relative_gap"], point["adapted_boundary_relative_gap"] = gaps
                if min(gaps) <= gap_rtol:
                    point["undefined_reason"] = "ambiguous_top_k_boundary"
                else:
                    cosines = torch.linalg.svdvals(va[:k] @ vb[:k].T).clamp(0., 1.)
                    overlap = float(cosines.square().mean())
                    point.update(principal_angles_radians=cosines.acos().tolist(),
                                 grassmann_overlap=overlap,
                                 projector_frobenius_distance=math.sqrt(max(0., 2. * k * (1. - overlap))),
                                 undefined_reason=None)
            points.append(point)
    return points


@torch.inference_mode()
def compare_readout_sensitivity(base_factors, adapted_factors, *, base_provenance, adapted_provenance,
                                ranks=(1, 2, 4, 8), relative_cutoffs=(1e-8, 1e-4, 1e-2),
                                boundary_gap_rtol=1e-5):
    """Compare G=F.T@F per layer, with F[p,o,:]=sqrt(w[p]*q[o])*J[p,o,:].

    Inputs are matching dicts {layer: real CPU tensor[rows,width]}; factor rows
    are prompt-major, then output-major. Caller supplies correctly weighted
    rows and trustworthy provenance. This API cannot reconstruct factors from
    Task #11's directional energy summaries. No artifact is fitted or loaded.
    """
    pa, pb = _provenance(base_provenance, "base"), _provenance(adapted_provenance, "adapter")
    require(all(pa[key] == pb[key] for key in _MEASUREMENT if key != "prompt_weights")
            and len(pa["prompt_weights"]) == len(pb["prompt_weights"])
            and all(math.isclose(a, b, rel_tol=1e-12, abs_tol=0.)
                    for a, b in zip(pa["prompt_weights"], pb["prompt_weights"])),
            "base/adapted measurement provenance mismatch")
    require(type(base_factors) is dict and type(adapted_factors) is dict
            and 1 <= len(base_factors) <= MAX_LAYERS and set(base_factors) == set(adapted_factors)
            and all(type(layer) is int and layer >= 0 for layer in base_factors), "declare matching source layers")
    ranks, cutoffs = list(ranks), list(relative_cutoffs)
    require(ranks and len(ranks) <= MAX_CURVE_POINTS
            and all(type(k) is int and 1 <= k <= MAX_ROWS for k in ranks)
            and len(set(ranks)) == len(ranks), "invalid rank sweep")
    require(cutoffs and len(cutoffs) * len(ranks) <= MAX_CURVE_POINTS
            and all(type(c) in (int, float) and math.isfinite(c) and 0. <= c < 1. for c in cutoffs)
            and len(set(cutoffs)) == len(cutoffs), "invalid relative eigenvalue cutoffs")
    require(type(boundary_gap_rtol) in (int, float) and math.isfinite(boundary_gap_rtol)
            and 0. <= boundary_gap_rtol < 1., "invalid boundary gap tolerance")
    rows = len(pa["prompt_ids"]) * len(pa["output_indices"])
    require(rows <= MAX_ROWS, "factor row count exceeds cap")
    width, elements = None, 0
    # Validate all shapes/bounds before any copies or decompositions.
    for factors in (base_factors, adapted_factors):
        for factor in factors.values():
            require(torch.is_tensor(factor) and factor.layout == torch.strided and factor.device.type == "cpu"
                    and factor.ndim == 2 and factor.shape[0] == rows
                    and 1 <= factor.shape[1] <= MAX_WIDTH
                    and factor.dtype != torch.bool and not factor.is_complex(), "invalid real CPU factor shape/type")
            width = factor.shape[1] if width is None else width
            require(factor.shape[1] == width, "source widths must match across layers/conditions")
            elements += factor.numel()
    require(elements <= MAX_ELEMENTS, "factor element budget exceeded")
    require(max(pa["output_indices"]) < width, "output coordinate outside residual width")
    require(pa["output_scope"] != "full_output" or len(pa["output_indices"]) == width,
            "full output scope requires every residual coordinate")
    # Zero-weight rows must really contribute zero.
    zero_rows = torch.tensor([w == 0. or q == 0. for w in pa["prompt_weights"] for q in pa["output_weights"]])
    for factors in (base_factors, adapted_factors):
        for factor in factors.values():
            require(bool(torch.isfinite(factor).all()), "factor must be finite")
            require(not bool(factor[zero_rows].any()), "zero-weight factor rows must be zero")

    layers = []
    for layer in sorted(base_factors):
        a, b = (factors[layer].detach().to(torch.float64).clone() for factors in (base_factors, adapted_factors))
        scale = max(float(a.abs().max()), float(b.abs().max())) or 1.
        scale2 = scale * scale
        require(math.isfinite(scale2) and scale2 > 0., "operator scale exceeds float64 range")
        a /= scale
        b /= scale
        sa, ea, va = _spectrum(a)
        sb, eb, vb = _spectrum(b)
        na, nb = _norm(ea), _norm(eb)
        # Stable difference in the union row space avoids subtracting two
        # almost-equal squared norms. Ambient width-squared G is not formed.
        # This bounded workspace has side <= min(width, 2*MAX_ROWS).
        if torch.equal(a, b):
            difference = 0.
        else:
            _, r = torch.linalg.qr(torch.cat((a, b)).T, mode="reduced")
            left, right = r[:, :rows], r[:, rows:]
            difference = float((right @ right.T - left @ left.T).norm())
        layers.append({
            "layer": layer, "width": width, "factor_rows": rows,
            "base_singular_values": (sa * scale).tolist(), "adapted_singular_values": (sb * scale).tolist(),
            "base_eigenvalues": (ea * scale2).tolist(), "adapted_eigenvalues": (eb * scale2).tolist(),
            "implicit_zero_eigenvalues": width - len(ea),
            "base_operator_frobenius": na * scale2, "adapted_operator_frobenius": nb * scale2,
            "operator_frobenius_change": difference * scale2,
            "relative_operator_frobenius_change": difference / na if na > 0. else None,
            "relative_sorted_spectrum_change": _norm(eb - ea) / na if na > 0. else None,
            "trace_ratio": float(eb.sum() / ea.sum()) if na > 0. else None,
            "curves": _curve((sa, ea, va), (sb, eb, vb), ranks, cutoffs, boundary_gap_rtol),
        })
    report = {"format": "model-looking-glass-readout-rotation-v1", "base_provenance": pa,
              "adapted_provenance": pb, "ranks": ranks, "relative_cutoffs": cutoffs,
              "boundary_gap_rtol": boundary_gap_rtol, "layers": layers,
              "operator": "G = F^T F = E_prompt[J_p^T diag(output_weights) J_p]; not E[J_p]^T E[J_p]",
              "behavioral_verification": "not_evaluated",
              "scope": "Local sensitivity for declared prompts/outputs. Rotation does not establish behavioral "
                       "transfer, activation drift, semantic change, or readout silence. Sorted spectrum ratios "
                       "compare magnitudes by rank, not matched eigenvector identities. Provenance is caller-declared."}
    try:
        json.dumps(report, allow_nan=False)
    except ValueError as exc:
        raise ValueError("readout comparison exceeded finite float64 range") from exc
    return report
