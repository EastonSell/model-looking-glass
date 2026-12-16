"""Bounded CPU analysis of supplied signed patch sweeps; no model execution."""
from __future__ import annotations

import json
import math

import torch

MAX_SCALES = 32
MAX_WIDTH = 65536
MAX_ELEMENTS = 2_097_152


def _vector(value, name):
    if (not torch.is_tensor(value) or value.device.type != "cpu" or value.layout != torch.strided
            or not value.is_floating_point() or value.ndim != 1 or not 1 <= value.numel() <= MAX_WIDTH):
        raise ValueError(f"{name} must be a bounded real floating CPU vector")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must be finite")
    return value.detach().to(torch.float64).clone()


def _norm(value):
    scale = float(value.abs().max())
    return scale * float((value / scale).norm()) if scale else 0.


def analyze_patch_response(delta, j_delta, baseline_output, patched_outputs, *, scales,
                           output_basis, target_output=None):
    """Compare actual f(h+a*dh)-f(h) to a*J_h dh for declared signed scales.

    `j_delta` is a fixed local directional derivative, independent of scale.
    All supplied outputs must use the same baseline, position and readout.
    A target output enables signed progress and Euclidean restoration only.
    Caller owns provenance and the underlying controlled forward/JVP runs.
    """
    scales = list(scales)
    if (not 1 <= len(scales) <= MAX_SCALES
            or any(type(a) not in (int, float) or not math.isfinite(a) for a in scales)
            or len(set(scales)) != len(scales)):
        raise ValueError("declare distinct finite signed scales")
    if not isinstance(output_basis, str) or not output_basis.strip() or len(output_basis) > 512:
        raise ValueError("declare output basis")
    if not isinstance(patched_outputs, (list, tuple)) or len(patched_outputs) != len(scales):
        raise ValueError("one patched output is required per declared scale")
    values = [delta, j_delta, baseline_output, *patched_outputs]
    if target_output is not None:
        values.append(target_output)
    if any(not torch.is_tensor(v) for v in values) or sum(v.numel() for v in values) > MAX_ELEMENTS:
        raise ValueError("patch response tensor element budget exceeded")
    d, jd, y0, *ys = [_vector(v, "patch response input") for v in values]
    target = ys.pop() if target_output is not None else None
    if any(y.shape != y0.shape for y in [jd, *ys, *([target] if target is not None else [])]):
        raise ValueError("output shapes must match")
    dn, jn = _norm(d), _norm(jd)
    desired = target - y0 if target is not None else None
    desired_norm = _norm(desired) if desired is not None else None
    points = []
    for a, y in zip(scales, ys):
        actual, predicted = y - y0, a * jd
        an, pn, error = _norm(actual), _norm(predicted), _norm(actual - predicted)
        edit = abs(a) * dn
        progress = (float((actual / desired_norm) @ (desired / desired_norm))
                    if desired_norm else None)
        points.append(dict(scale=a, edit_l2=edit, actual_shift_l2=an, linear_pred_l2=pn,
                           linearization_error_l2=error,
                           relative_linearization_error=error / an if an else None,
                           error_relative_to_prediction=error / pn if pn else None,
                           finite_directional_gain=an / edit if edit else None,
                           target_progress=progress,
                           target_l2_restoration=(1. - _norm(y - target) / desired_norm
                                                  if desired_norm else None)))
    report = dict(format="model-looking-glass-patch-response-v1", output_basis=output_basis,
                  scales=scales, delta_l2=dn, j_delta_l2=jn,
                  local_directional_gain=jn / dn if dn else None, points=points,
                  scope="One fixed local derivative and supplied finite responses. Compositions of layer "
                        "Jacobians are different operators; no spectral theorem or causal-transfer bound is asserted.")
    try:
        json.dumps(report, allow_nan=False)
    except (ValueError, OverflowError) as exc:
        raise ValueError("patch response arithmetic exceeded finite range") from exc
    return report
