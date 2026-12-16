"""Bounded CPU diagnostics for supplied vector/covector maps and observations.

Column convention: h_B = W_H h_A, j_B = W_J j_A. See SPECTRUM_DUALITY.md.
No models, capture, whitening, artifact fitting, or behavioral evaluation.
"""
from __future__ import annotations

import copy
import json
import math

import torch

from .jacobian_lens import require

MAX_WIDTH = 512
MAX_ROWS = 1024
MAX_SUPPORT = 128
MAX_ELEMENTS = 2_097_152
MAX_POINTS = 32


def _matrix(value, name):
    require(torch.is_tensor(value) and value.layout == torch.strided
            and value.device.type == "cpu" and value.ndim == 2
            and value.is_floating_point() and all(n > 0 for n in value.shape),
            f"{name} must be a real floating CPU matrix")


def _copy(values):
    require(sum(v.numel() for v in values) <= MAX_ELEMENTS, "element budget exceeded")
    require(all(bool(torch.isfinite(v).all()) for v in values), "inputs must be finite")
    return [v.detach().to(torch.float64).clone() for v in values]


def _strings(value, name, unique=True):
    require(type(value) is list and 0 < len(value) <= MAX_ROWS
            and all(type(v) is str and v.strip() for v in value)
            and (not unique or len(set(value)) == len(value)), f"invalid {name}")


def _metadata(provenance, behavioral_report):
    require(type(provenance) is dict and set(provenance) == {
        "data_kind", "source_model_fingerprint", "target_model_fingerprint",
        "source_coordinates", "target_coordinates", "fit_group_ids", "measurement"},
        "declare map/observation provenance")
    p = copy.deepcopy(provenance)
    require(p["data_kind"] in ("synthetic", "captured"), "declare synthetic or captured data")
    for key in ("source_model_fingerprint", "target_model_fingerprint", "source_coordinates",
                "target_coordinates", "measurement"):
        require(type(p[key]) is str and p[key].strip(), f"declare {key}")
    _strings(p["fit_group_ids"], "fit groups")
    report = copy.deepcopy(behavioral_report)
    if report is None:
        require(p["data_kind"] == "synthetic", "captured data requires held-out transfer/damage report")
    else:
        require(type(report) is dict and set(report) == {
            "protocol", "heldout_group_ids", "transfer", "damage"}, "invalid behavioral report")
        require(type(report["protocol"]) is str and report["protocol"].strip(), "declare behavioral protocol")
        _strings(report["heldout_group_ids"], "behavioral held-out groups")
        require(not set(report["heldout_group_ids"]) & set(p["fit_group_ids"]), "behavioral groups overlap fit")
        for key in ("transfer", "damage"):
            require(type(report[key]) is dict and report[key]
                    and all(type(k) is str and k.strip() and type(v) in (int, float)
                            and math.isfinite(v) for k, v in report[key].items()),
                    f"declare finite held-out {key} metrics")
    return p, report


def _finish(report):
    try:
        json.dumps(report, allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise ValueError("diagnostic exceeded finite float64/JSON range") from exc
    return report


def _tolerance(value, name, positive=False):
    require(type(value) in (int, float) and math.isfinite(value)
            and (0. < value < 1. if positive else 0. <= value < 1.), f"invalid {name}")


def _norm(value):
    largest = float(value.abs().max()) if value.numel() else 0.
    require(math.isfinite(largest), "norm exceeds float64 range")
    return largest * float((value / largest).norm()) if largest else 0.


@torch.inference_mode()
def compare_dual_spectra(w_h, w_j, source_basis, *, provenance, behavioral_report=None,
                         relative_cutoffs=(1e-8, 1e-4, 1e-2), direction_rtol=1e-5,
                         degeneracy_rtol=1e-5):
    """Compare supplied maps [target,source] on orthonormal Q[source,support].

    Paired J singular values require BOTH left/right singular direction checks.
    Tied H modes are explicitly unpaired. Sorted spectra are descriptive only.
    """
    p, behavior = _metadata(provenance, behavioral_report)
    for v, name in ((w_h, "W_H"), (w_j, "W_J"), (source_basis, "Q")):
        _matrix(v, name)
    target, source = w_h.shape
    require(w_j.shape == w_h.shape and max(target, source) <= MAX_WIDTH, "map shape/width mismatch")
    require(source_basis.shape[0] == source and source_basis.shape[1] <= min(source, MAX_SUPPORT),
            "invalid declared source support")
    cutoffs = list(relative_cutoffs)
    require(0 < len(cutoffs) <= MAX_POINTS and len(set(cutoffs)) == len(cutoffs), "invalid cutoff curve")
    for c in cutoffs:
        _tolerance(c, "relative singular cutoff")
    _tolerance(direction_rtol, "direction tolerance", True)
    _tolerance(degeneracy_rtol, "degeneracy tolerance")
    h, j, q = _copy([w_h, w_j, source_basis])
    require(float((q.T @ q - torch.eye(q.shape[1], dtype=q.dtype)).norm()) <= 1e-6,
            "source basis must be orthonormal to 1e-6 Frobenius")
    h, j = h @ q, j @ q
    require(bool(torch.isfinite(h).all()) and bool(torch.isfinite(j).all()), "restricted maps overflow")
    u, sh, vh = torch.linalg.svd(h, full_matrices=False)
    sj = torch.linalg.svdvals(j)
    require(bool(torch.isfinite(sh).all()) and bool(torch.isfinite(sj).all()), "map spectrum overflow")
    hmax, jmax = float(sh[0]), float(sj[0])
    normalized_j = j / jmax if jmax else j
    pairs = []
    for i, sigma in enumerate(sh):
        left, right = u[:, i], vh[i]
        normalized_coefficient = float(left @ normalized_j @ right)
        coefficient = normalized_coefficient * jmax
        residual = max(_norm(normalized_j @ right - normalized_coefficient * left),
                       _norm(normalized_j.T @ left - normalized_coefficient * right))
        # A large unrelated J mode must not hide a weak mode's mismatch.
        relative = residual / abs(normalized_coefficient) if normalized_coefficient else None
        gap = min((abs(float(sigma - other)) / hmax for k, other in enumerate(sh) if k != i),
                  default=1.) if hmax else 0.
        reason = ("zero_activation_mode" if not sigma else
                  "ambiguous_activation_singular_cluster" if gap <= degeneracy_rtol else
                  "zero_covector_map" if not jmax else
                  ("unmatched_singular_directions" if residual else "zero_covector_mode")
                  if not normalized_coefficient else
                  "unmatched_singular_directions" if relative > direction_rtol else None)
        pairs.append({"activation_index": i, "activation_singular_value": float(sigma),
                      "covector_singular_value": abs(coefficient) if reason is None else None,
                      "signed_covector_coefficient": coefficient,
                      "direction_relative_residual": relative, "activation_relative_gap": gap,
                      "undefined_reason": reason})
    curves = []
    for cutoff in cutoffs:
        keep = sh > cutoff * sh[0]
        rank = int(keep.sum())
        # P_S = Q V_keep V_keep.T Q.T, represented by its thin basis.
        # Both maps are restricted to this SAME support before duality testing.
        v = vh[keep].T
        hs, js = h @ v, j @ v
        retained_jmax = float(torch.linalg.svdvals(js)[0]) if rank else 0.
        error = _norm(js.T @ hs - torch.eye(rank, dtype=h.dtype)) if rank else None
        products, signed, points = [], [], []
        for i, pair in enumerate(pairs):
            point = dict(pair)
            reason = pair["undefined_reason"]
            if not keep[i]:
                reason = "activation_below_cutoff"
            elif reason is None and pair["covector_singular_value"] <= cutoff * retained_jmax:
                reason = "covector_below_cutoff"
            product = (pair["activation_singular_value"] * pair["covector_singular_value"]
                       if reason is None else None)
            signed_product = (pair["activation_singular_value"] * pair["signed_covector_coefficient"]
                              if reason is None else None)
            point.update(singular_product=product, signed_product=signed_product, undefined_reason=reason)
            points.append(point)
            if product is not None:
                products.append(product)
                signed.append(signed_product)
        mean = sum(products) / len(products) if products else None
        curves.append({"relative_singular_cutoff": cutoff, "activation_supported_rank": rank,
                       "covector_supported_rank": int((sj > cutoff * sj[0]).sum()),
                       "activation_condition_number": float(sh[0] / sh[keep][-1]) if rank else None,
                       "supported_duality_frobenius": error,
                       "supported_duality_relative_to_projector": error / math.sqrt(rank) if rank else None,
                       "matched_count": len(products), "pairs": points,
                       "mean_singular_product": mean,
                       "relative_product_dispersion": math.sqrt(sum((x / mean - 1.) ** 2 for x in products)
                                                                 / len(products)) if mean else None,
                       "signed_product_error_from_one": max(abs(x - 1.) for x in signed) if signed else None})
    return _finish({"format": "model-looking-glass-spectrum-duality-v1", "provenance": p,
                    "behavioral_report": behavior,
                    "behavioral_verification": "caller_supplied_unverified" if behavior else "not_evaluated",
                    "direction_rtol": direction_rtol, "degeneracy_rtol": degeneracy_rtol,
                    "source_width": source, "target_width": target, "declared_support_rank": q.shape[1],
                    "activation_singular_values": sh.tolist(), "covector_sorted_singular_values": sj.tolist(),
                    "implicit_activation_zero_modes": q.shape[1] - len(sh), "curves": curves,
                    "scope": "Restricted supplied maps. Exact inverse-transpose duality assumes an invertible "
                             "linear map. Rank, ridge bias, distribution shift and nonlinearity can all affect it; "
                             "product constancy alone does not prove duality or behavioral transfer."})


def _observations(meta, rows):
    require(type(meta) is dict and set(meta) == {"row_ids", "group_ids", "position_ids", "weights"},
            "declare row/group/position/weight metadata")
    result = copy.deepcopy(meta)
    for key in ("row_ids", "group_ids", "position_ids"):
        _strings(result[key], key, unique=key == "row_ids")
        require(len(result[key]) == rows, "observation metadata length mismatch")
    weights = result["weights"]
    require(type(weights) is list and len(weights) == rows
            and all(type(w) in (int, float) and math.isfinite(w) and w >= 0. for w in weights)
            and any(w > 0. for w in weights), "invalid observation weights")
    w = torch.tensor(weights, dtype=torch.float64)
    w /= w.max()
    w /= w.sum()
    result["weights"] = w.tolist()
    return result, w


def _polar(a, b, weights, cutoff):
    # Independent positive scaling preserves the polar map and its relative
    # cutoff, while avoiding overflow/underflow in uniformly scaled data.
    an = a / (float(a.abs().max()) or 1.)
    bn = b / (float(b.abs().max()) or 1.)
    cross = (bn * weights[:, None]).T @ an
    require(bool(torch.isfinite(cross).all()), "Procrustes cross moment overflow")
    u, s, vh = torch.linalg.svd(cross, full_matrices=False)
    keep = s > cutoff * s[0]
    # No arbitrary null-space completion in a rank-deficient polar map.
    return u[:, keep] @ vh[keep], int(keep.sum())


def _geometry(a, b, rotation, weights):
    root = weights.sqrt()[:, None]
    residual_norm = _norm((a @ rotation.T - b) * root)
    target_norm = _norm(b * root)
    residual, energy = residual_norm * residual_norm, target_norm * target_norm
    require(math.isfinite(residual) and math.isfinite(energy)
            and (not residual_norm or residual > 0.) and (not target_norm or energy > 0.),
            "geometry energy exceeds float64 range")
    return {"weighted_squared_error": residual, "target_energy": energy,
            "relative_squared_error": residual / energy if energy else None,
            "undefined_reason": None if energy else "zero_target_energy"}


@torch.inference_mode()
def outlier_ablation_curve(fit, heldout, *, fit_metadata, heldout_metadata, provenance,
                           ablations=((0, 0, 1.), (1, 0, 0.), (0, 1, 0.)),
                           relative_cutoff=1e-8, behavioral_report=None):
    """Activation-only ablations vs FIXED J Procrustes; tuples=(dims,positions,weight).

    Each data dict has activation_source/target and covector_source/target rows.
    Multiply selected activation coordinates by weight and selected row weights
    by weight**2. J fit stays fixed. Rankings use fit activations only.
    """
    p, behavior = _metadata(provenance, behavioral_report)
    keys = ("activation_source", "activation_target", "covector_source", "covector_target")
    values = []
    for data in (fit, heldout):
        require(type(data) is dict and set(data) == set(keys), "declare four observation matrices")
        for key in keys:
            _matrix(data[key], key)
            require(data[key].shape[0] <= MAX_ROWS and data[key].shape[1] <= MAX_WIDTH,
                    "observation shape exceeds cap")
            values.append(data[key])
    source, target = fit[keys[0]].shape[1], fit[keys[1]].shape[1]
    for data in (fit, heldout):
        rows = data[keys[0]].shape[0]
        require(all(data[key].shape == (rows, source if key.endswith("source") else target) for key in keys),
                "observation shape mismatch")
    fm, fw = _observations(fit_metadata, fit[keys[0]].shape[0])
    hm, hw = _observations(heldout_metadata, heldout[keys[0]].shape[0])
    require(set(fm["group_ids"]) == set(p["fit_group_ids"]), "fit groups mismatch provenance")
    require(not set(fm["group_ids"]) & set(hm["group_ids"])
            and not set(fm["row_ids"]) & set(hm["row_ids"]), "fit/held-out groups or rows overlap")
    _tolerance(relative_cutoff, "singular cutoff", True)
    plans = list(ablations)
    positions = sorted(set(fm["position_ids"]))
    require(0 < len(plans) <= MAX_POINTS, "invalid ablation curve")
    for plan in plans:
        require(type(plan) in (tuple, list) and len(plan) == 3
                and type(plan[0]) is int and 0 <= plan[0] <= min(source, target)
                and type(plan[1]) is int and 0 <= plan[1] <= len(positions)
                and type(plan[2]) in (int, float) and math.isfinite(plan[2]) and 0. <= plan[2] <= 1.,
                "invalid (dimensions, positions, retained weight) ablation")
    # Include the control in the point budget BEFORE copies/decomposition.
    plans = [(0, 0, 1.)] + [v for v in plans if tuple(v) != (0, 0, 1.)]
    require(len(plans) <= MAX_POINTS, "ablation curve including control exceeds cap")
    copied = _copy(values)
    a, b, ja, jb, ha, hb, hja, hjb = copied
    # Use relative norms for stable ranking; this does not change the fits.
    def dimension_energy(x):
        scale = float(x.abs().max()) or 1.
        return ((x / scale).square() * fw[:, None]).sum(dim=0)
    da, db = dimension_energy(a), dimension_energy(b)
    order_a = torch.argsort(da, descending=True, stable=True).tolist()
    order_b = torch.argsort(db, descending=True, stable=True).tolist()
    row_score = torch.zeros(len(fw), dtype=torch.float64)
    for x in (a, b):
        scale = float(x.abs().max()) or 1.
        energy = (x / scale).square().sum(dim=1) * fw
        if energy.sum() > 0.:
            row_score += energy / energy.sum()
    scores = {pos: float(row_score[torch.tensor([v == pos for v in fm["position_ids"]])].sum())
              for pos in positions}
    position_order = sorted(positions, key=lambda pos: (-scores[pos], pos))
    reference, jrank = _polar(ja, jb, fw, relative_cutoff)
    points = []
    for dims, count, weight in plans:
        ma, mb = torch.ones(source, dtype=a.dtype), torch.ones(target, dtype=a.dtype)
        ma[order_a[:dims]], mb[order_b[:dims]] = weight, weight
        selected = position_order[:count]
        fit_weights = fw * torch.tensor([weight ** 2 if pos in selected else 1.
                                        for pos in fm["position_ids"]], dtype=a.dtype)
        rotation, rank = _polar(a * ma, b * mb, fit_weights, relative_cutoff)
        norm = float(rotation.norm()) * float(reference.norm())
        cosine = min(1., max(-1., float((rotation * reference).sum()) / norm)) if norm else None
        points.append({"dimensions_per_side": dims, "position_count": count, "retained_weight": weight,
                       "source_dimensions": order_a[:dims], "target_dimensions": order_b[:dims],
                       "positions": selected, "activation_polar_rank": rank, "covector_polar_rank": jrank,
                       "polar_frobenius_cosine": cosine,
                       "polar_angle_radians": math.acos(cosine) if cosine is not None else None,
                       "undefined_reason": None if norm else "zero_polar_rank",
                       "heldout_activation_original": _geometry(ha, hb, rotation, hw),
                       "heldout_activation_masked": _geometry(ha * ma, hb * mb, rotation, hw),
                       "heldout_covector_reference": _geometry(hja, hjb, reference, hw)})
    return _finish({"format": "model-looking-glass-outlier-ablation-v1", "provenance": p,
                    "fit_metadata": fm, "heldout_metadata": hm, "relative_cutoff": relative_cutoff,
                    "behavioral_report": behavior,
                    "behavioral_verification": "caller_supplied_unverified" if behavior else "not_evaluated",
                    "source_dimension_order": order_a, "target_dimension_order": order_b,
                    "position_order": position_order, "position_scores": scores, "points": points,
                    "scope": "Activation-only measurement ablation against a fixed J partial-polar reference. "
                             "Angle is a Frobenius map angle, not principal angles. Ranks/support change under "
                             "masking. Positions are caller labels, not verified attention sinks. Held-out errors "
                             "measure geometry, not behavioral gain/damage or a causal explanation."})
