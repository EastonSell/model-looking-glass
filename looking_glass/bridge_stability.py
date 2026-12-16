"""Explicit bounded CPU refits of supplied captures with descriptive intervals.

Uses the existing ridge/rank bridge baseline; never executes a neural model.
"""
from __future__ import annotations

import hashlib
import json
import math
import random

import torch

from .bridge_artifact import digest
from .jacobian_lens import require
from .multimodal_bridge_pilot import fit_cross_modal_bridge
from .transfer_protocol import validate_protocol

MAX_ROWS = 512
MAX_WIDTH = 128
MAX_REFITS = 512
MAX_WORK = 100_000_000


def _matrix(value, name):
    require(torch.is_tensor(value) and value.device.type == "cpu" and value.layout == torch.strided
            and value.is_floating_point() and value.ndim == 2
            and 1 <= value.shape[0] <= MAX_ROWS and 1 <= value.shape[1] <= MAX_WIDTH,
            f"{name} must be a bounded floating CPU matrix")
    require(bool(torch.isfinite(value).all()), f"{name} must be finite")
    return value.detach().to(torch.float64).clone()


def _tensor_hash(value):
    value = value.contiguous()
    return hashlib.sha256(str(tuple(value.shape)).encode() + value.numpy().tobytes()).hexdigest()


def _split(value, name, groups):
    require(type(value) is dict and set(value) == {"source", "target", "row_ids", "group_ids"},
            f"invalid {name} capture fields")
    x, y = (_matrix(value[k], name + " " + k) for k in ("source", "target"))
    ids, labels = value["row_ids"], value["group_ids"]
    require(type(ids) is list and type(labels) is list and len(ids) == len(labels) == len(x) == len(y)
            and all(type(i) is str and i.strip() and len(i) <= 128 for i in ids + labels)
            and len(set(ids)) == len(ids) and set(labels) == set(groups), f"invalid {name} row/group IDs")
    return dict(source=x, target=y, row_ids=list(ids), group_ids=list(labels))


def _weights(labels, groups, counts=None):
    counts = counts or dict.fromkeys(groups, 1)
    total = sum(counts.values())
    return torch.tensor([counts.get(g, 0) / (total * labels.count(g)) for g in labels], dtype=torch.float64)


def _quantile(values, p):
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def refit_bridge_stability(fit, calibration, test, *, protocol, rank, behavioral_evaluator,
                           evaluator_id, ridge=1e-4, rank_rtol=1e-6,
                           absolute_singular_cutoff=0., perturbation_scales=(0.,),
                           source_perturbation=None, target_perturbation=None, interval_alpha=.05):
    """Whole-concept bootstrap, fixed test states and one fixed source support.

    `behavioral_evaluator(mapped_test)` returns per-row floating CPU vectors
    `intended_transfer` and `off_target_damage` in [-1,1], in protocol case order.
    It owns behavioral execution/controls; values are explicitly unverified.
    This report does not register refits as gate candidates or decide transfer.
    Perturbations affect fit captures only; calibration is reserved, never tuned.
    """
    shared = validate_protocol(protocol)
    splits = shared["spec"]["gate_spec"]["splits"]
    data = {name: _split(value, name, splits[name]) for name, value in (
        ("fit", fit), ("calibration", calibration), ("test", test))}
    require(callable(behavioral_evaluator) and type(evaluator_id) is str and evaluator_id.strip()
            and len(evaluator_id) <= 512, "declare behavioral evaluator identity")
    for value, name, lower, upper in ((ridge, "ridge", 0., 1.), (rank_rtol, "rank cutoff", 0., 1.),
            (absolute_singular_cutoff, "absolute cutoff", 0., 1e10), (interval_alpha, "interval alpha", 0., 1.)):
        require(type(value) in (int, float) and math.isfinite(value) and lower <= value < upper,
                f"invalid {name}")
    require(ridge > 0. and interval_alpha > 0., "ridge and interval alpha must be positive")
    scales = list(perturbation_scales)
    require(1 <= len(scales) <= 8 and len(set(scales)) == len(scales)
            and all(type(a) in (int, float) and math.isfinite(a) and abs(a) <= 100. for a in scales),
            "invalid declared perturbation scales")
    x, y = data["fit"]["source"], data["fit"]["target"]
    source_width, target_width = x.shape[1], y.shape[1]
    require(type(rank) is int and 1 <= rank <= min(source_width, target_width), "invalid declared fit rank")
    require(all(s["source"].shape[1] == source_width and s["target"].shape[1] == target_width for s in data.values()),
            "capture widths must match")
    row_ids = [i for s in data.values() for i in s["row_ids"]]
    require(len(row_ids) == len(set(row_ids)), "row identities overlap splits")
    # Exact reused donor states cannot manufacture independent concept groups.
    state_groups = {}
    for s in data.values():
        for row, group in zip(s["source"], s["group_ids"]):
            key = _tensor_hash(row)
            require(key not in state_groups or state_groups[key] == group, "donor state reused across concept groups")
            state_groups[key] = group
    cases = shared["spec"]["gate_spec"]["cases"]
    require(data["test"]["row_ids"] == [c["case_id"] for c in cases]
            and data["test"]["group_ids"] == [c["group_id"] for c in cases], "test case ordering/binding mismatch")
    seed, replicates = (shared["spec"]["bootstrap"][key] for key in ("seed", "replicates"))
    require(replicates <= MAX_REFITS, "refit count exceeds diagnostic cap")
    work = (replicates * len(scales) + 2) * (len(x) * source_width * target_width
            + source_width ** 3 + source_width * target_width * min(source_width, target_width))
    require(work <= MAX_WORK, "refit work budget exceeded")
    dx = torch.zeros_like(x) if source_perturbation is None else _matrix(source_perturbation, "source perturbation")
    dy = torch.zeros_like(y) if target_perturbation is None else _matrix(target_perturbation, "target perturbation")
    require(dx.shape == x.shape and dy.shape == y.shape, "perturbation shape mismatch")
    require(not any(scales) or bool(dx.any() or dy.any()), "nonzero scale requires a declared perturbation")
    labels, groups = data["fit"]["group_ids"], list(splits["fit"])
    weights = _weights(labels, groups)
    def fit_map(a, b, w):
        require(bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all()), "perturbed captures overflow")
        root = w.sqrt()[:, None]
        result = fit_cross_modal_bridge(a * root, b * root, rank=rank, ridge=ridge, rank_rtol=rank_rtol)
        require(bool(torch.isfinite(result["matrix"]).all()), "refit map overflow")
        return result["matrix"]
    reference = fit_map(x, y, weights)
    _, singular, vh = torch.linalg.svd(x * weights.sqrt()[:, None], full_matrices=False)
    cutoff = max(absolute_singular_cutoff, rank_rtol * float(singular[0]))
    q = vh[singular > cutoff].T
    test_x, test_y = data["test"]["source"], data["test"]["target"]
    test_w = _weights(data["test"]["group_ids"], splits["test"])
    def measure(matrix):
        mapped = test_x @ matrix.T
        require(bool(torch.isfinite(mapped).all()), "mapped held-out states overflow")
        scores = behavioral_evaluator(mapped.clone())
        require(type(scores) is dict and set(scores) == {"intended_transfer", "off_target_damage"},
                "evaluator must return separate transfer/damage vectors")
        metrics = dict(supported_map_disagreement=float(((matrix-reference) @ q).norm()) if q.shape[1] else None,
                       heldout_state_mse=float((test_w * (mapped-test_y).square().sum(1)).sum()))
        for key, kind in (("intended_transfer", "target"), ("off_target_damage", "off_target")):
            v = scores[key]
            require(torch.is_tensor(v) and v.device.type == "cpu" and v.is_floating_point()
                    and v.shape == (len(test_x),) and bool(torch.isfinite(v).all())
                    and bool((v.abs() <= 1.).all()), "invalid bounded behavioral score vector")
            group_means = [float(v[[i for i, c in enumerate(cases) if c["group_id"] == g and c["kind"] == kind]].double().mean())
                           for g in splits["test"]]
            metrics[key] = sum(group_means) / len(group_means)
        require(all(v is None or math.isfinite(v) for v in metrics.values()), "diagnostic metric overflow")
        return metrics
    # Preserve target marginals exactly while breaking cross-group correspondence.
    order = sorted(range(len(x)), key=lambda i: (groups.index(labels[i]), i))
    permutation = next(([order[(k + shift) % len(order)] for k in range(len(order))]
                        for shift in range(1, len(order))
                        if all(labels[order[k]] != labels[order[(k+shift) % len(order)]] for k in range(len(order)))), None)
    shuffled = None
    if permutation is not None:
        by_source = dict(zip(order, permutation))
        permutation = [by_source[i] for i in range(len(x))]
        shuffled = measure(fit_map(x, y[permutation], weights))
    rng = random.Random(seed)
    draws = [[rng.choice(groups) for _ in groups] for _ in range(replicates)]
    curves = []
    for scale in scales:
        rows = []
        for draw in draws:
            counts = {g: draw.count(g) for g in groups}
            w = _weights(labels, groups, counts)
            rows.append(measure(fit_map(x + scale*dx, y + scale*dy, w)))
        intervals = {key: (None if rows[0][key] is None else dict(
            mean=sum(r[key] for r in rows)/replicates,
            interval=[_quantile([r[key] for r in rows], interval_alpha/2),
                      _quantile([r[key] for r in rows], 1.-interval_alpha/2)])) for key in rows[0]}
        curves.append(dict(perturbation_scale=scale, refits=rows, summaries=intervals))
    source_energy = float((test_w * test_x.square().sum(1)).sum())
    supported_energy = float((test_w * (test_x @ q).square().sum(1)).sum())
    config = dict(protocol_fingerprint=shared["fingerprint"], evaluator_id=evaluator_id, rank=rank,
                  ridge=ridge, rank_rtol=rank_rtol, absolute_singular_cutoff=absolute_singular_cutoff,
                  perturbation_scales=scales, interval_alpha=interval_alpha, seed=seed, replicates=replicates,
                  captures={name: dict(source=_tensor_hash(s["source"]), target=_tensor_hash(s["target"]),
                                       row_ids=s["row_ids"], group_ids=s["group_ids"]) for name, s in data.items()},
                  source_perturbation=_tensor_hash(dx), target_perturbation=_tensor_hash(dy))
    report = dict(format="model-looking-glass-bridge-stability-v1", configuration=config,
                  configuration_fingerprint=digest(config), reference=measure(reference),
                  source_supported_rank=q.shape[1], effective_singular_cutoff=cutoff,
                  heldout_supported_energy_fraction=supported_energy/source_energy if source_energy else None,
                  shuffled_row_permutation=permutation, shuffled_pair_control=shuffled,
                  shuffled_unavailable_reason=None if shuffled is not None else "no_cross_group_row_derangement",
                  bootstrap_draws=draws, curves=curves, behavioral_verification="caller_supplied_unverified",
                  decision=None, interval_kind="descriptive_percentiles_of_fit_group_refits",
                  scope="Fixed held-out donor states; calibration reserved, never used for tuning. "
                        "Refit variability is not test-sampling uncertainty or a causal-transfer gate. "
                        "The quadratic Brenier/uniform convex-source W2^(1/3) theorem does not guarantee "
                        "stability of empirical ridge/Procrustes maps or activation clouds.")
    json.dumps(report, allow_nan=False)
    return report
