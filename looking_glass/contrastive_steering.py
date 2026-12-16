"""Offline contrastive directions and explicit, bounded next-token interventions.

No dataset/model loading, strength search, application routes or automatic jobs.
See docs/CONTRASTIVE_STEERING.md for the local protocol and metric scope.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math

import torch

from .intervention_plan import ActivationPlan
from .jacobian_lens import reject_visual_tokens, require
from .model_ownership import ModelLease
from .qwen_trace import DECODER_FAMILIES, count_forward_hooks, decoder_layout

FORMAT = "model-looking-glass-steering-v2"
MAX_WIDTH = 4096
MAX_ROWS = 512
MAX_ELEMENTS = 2_097_152
MAX_JSON_BYTES = 1_048_576
MAX_CASES = 32
MAX_TOKENS = 128
MAX_TENSOR_BYTES = 16 * 1024**2
CONDITIONS = ("baseline", "null", "self_swap", "steering", "random", "shuffled", "restoration")


def _json(value):
    try:
        raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("metadata must be finite JSON") from error
    require(len(raw.encode("utf-8")) <= MAX_JSON_BYTES, "JSON exceeds size cap")
    return raw


def _hash(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _hex(value):
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _ids(values, name):
    require(type(values) is list and 1 <= len(values) <= MAX_ROWS
            and all(type(x) is str and x.strip() and len(x) <= 128 for x in values)
            and len(set(values)) == len(values), f"invalid unique {name}")
    return values


def _manifest(value):
    require(type(value) is dict and set(value) == {"family", "model_fingerprint", "dataset_fingerprint",
            "layer", "site", "grouping", "splits"}, "declare exactly the steering manifest fields")
    _json(value)
    require(value["family"] in DECODER_FAMILIES and _hex(value["model_fingerprint"])
            and _hex(value["dataset_fingerprint"]), "invalid family/model/dataset fingerprint")
    require(type(value["layer"]) is int and 0 <= value["layer"] < 256
            and value["site"] in ("block", "attention", "mlp"), "invalid layer/site")
    require(type(value["grouping"]) is str and 0 < len(value["grouping"]) <= 512,
            "declare concept-stem/prompt-family grouping")
    splits = value["splits"]
    require(type(splits) is dict and set(splits) == {"fit", "calibration", "test"}, "declare all three splits")
    groups = []
    for name in ("fit", "calibration", "test"):
        groups.extend(_ids(splits[name], name))
    require(len(groups) == len(set(groups)), "fit/calibration/test concepts must be disjoint")
    return copy.deepcopy(value)


def _matrix(value, name, max_rows=MAX_ROWS):
    require(isinstance(value, torch.Tensor) and value.device.type == "cpu" and value.layout == torch.strided
            and value.is_floating_point() and value.ndim == 2 and 0 < value.shape[0] <= max_rows
            and 0 < value.shape[1] <= MAX_WIDTH and value.numel() <= MAX_ELEMENTS, f"invalid bounded CPU {name}")
    result = value.detach().to(dtype=torch.float64).clone()
    require(bool(torch.isfinite(result).all()), f"nonfinite {name}")
    return result


def _data_hash(tensors, metadata):
    digest = hashlib.sha256(_json(metadata).encode())
    for tensor in tensors:
        digest.update(_json([list(tensor.shape), str(tensor.dtype)]).encode())
        digest.update(tensor.detach().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _mean_rows(value):
    scale = float(value.abs().max())
    return (value / scale).mean(0) * scale if scale else value.mean(0)


def _unit(value):
    scale = float(value.abs().max())
    if not scale:
        return None
    scaled = value / scale
    return scaled / scaled.norm()


def _direction(differences, method):
    # Callers normalize by the largest original activation, before reductions.
    # A cancellation residual must not be amplified into a unit direction.
    mean = _mean_rows(differences)
    if float(mean.abs().max()) <= 64 * torch.finfo(torch.float64).eps:
        return None, "zero_mean_contrast"
    unit_mean = _unit(mean)
    if unit_mean is None:
        return None, "zero_mean_contrast"
    if method == "mean":
        return unit_mean.tolist(), None
    _, s, vh = torch.linalg.svd(differences, full_matrices=False)
    if len(s) > 1 and float(s[0] - s[1]) <= 1e-6 * float(s[0]):
        return None, "tied_top_contrastive_mode"
    vector = vh[0]
    alignment = float(vector @ unit_mean)
    if abs(alignment) <= 1e-8:
        return None, "unoriented_top_contrastive_mode"
    return (vector * (1 if alignment > 0 else -1)).tolist(), None


def _fit_contrasts(contrasts, *, manifest, method, seed, fit_fingerprint):
    require(method in ("mean", "top_pc") and type(seed) is int and 0 <= seed < 2**32, "invalid method/seed")
    direction, reason = _direction(contrasts, method)
    generator = torch.Generator().manual_seed(seed)
    random = _unit(torch.randn(contrasts.shape[1], generator=generator, dtype=torch.float64)).tolist()
    half = len(contrasts) // 2
    if half:
        order = torch.randperm(len(contrasts), generator=generator)
        null_rows = contrasts[order[:half]] - contrasts[order[half:2 * half]]
        shuffled, shuffle_reason = _direction(null_rows, method)
    else:
        shuffled, shuffle_reason = None, "insufficient_fit_concepts"
    cosine = None
    if direction is not None and shuffled is not None:
        cosine = max(-1., min(1., sum(x * y for x, y in zip(direction, shuffled))))
    result = {"format": FORMAT, "manifest": manifest, "split_fingerprint": _hash(manifest["splits"]),
              "fit_fingerprint": fit_fingerprint, "method": method, "seed": seed,
              "width": contrasts.shape[1], "direction": direction, "undefined_reason": reason,
              "random_direction": random, "shuffled_direction": shuffled,
              "shuffled_undefined_reason": shuffle_reason, "steering_shuffled_cosine": cosine}
    result["fingerprint"] = _hash(result)
    return result


@torch.inference_mode()
def fit_directions(positive, negative, *, group_ids, row_ids, manifest, method="mean", seed=0):
    """Equal-concept mean or uncentered top-PC of paired concept contrasts.

    Repeated rows within a concept are averaged first. The shuffled null fits
    differences of disjoint random concept pairs; no null is resampled.
    """
    m = _manifest(manifest)
    require(method in ("mean", "top_pc") and type(seed) is int and 0 <= seed < 2**32, "invalid method/seed")
    require(isinstance(positive, torch.Tensor) and isinstance(negative, torch.Tensor)
            and positive.shape == negative.shape and positive.numel() + negative.numel() <= MAX_ELEMENTS,
            "paired shapes/total element budget mismatch")
    _ids(row_ids, "row IDs")
    require(type(group_ids) is list and len(group_ids) == len(row_ids) == len(positive)
            and all(type(x) is str for x in group_ids) and set(group_ids) == set(m["splits"]["fit"]),
            "observations must cover exactly fit concepts")
    p, n = _matrix(positive, "positive"), _matrix(negative, "negative")
    # Common positive scale protects subtraction and decomposition from overflow.
    scale = max(float(p.abs().max()), float(n.abs().max()))
    d = p / scale - n / scale if scale else p - n
    contrasts = torch.stack([d[[i for i, g in enumerate(group_ids) if g == group]].mean(0)
                             for group in m["splits"]["fit"]])
    return _fit_contrasts(contrasts, manifest=m, method=method, seed=seed,
                          fit_fingerprint=_data_hash([positive, negative], {"row_ids": row_ids, "group_ids": group_ids}))


@torch.inference_mode()
def fit_labeled_directions(activations, labels, *, group_ids, row_ids, manifest, method="mean", seed=0):
    """Reduce binary labeled observations to per-concept class means, then fit."""
    m = _manifest(manifest)
    _ids(row_ids, "row IDs")
    x = _matrix(activations, "activations")
    require(type(labels) is list and len(labels) == len(x) == len(row_ids)
            and all(type(y) is int and y in (0, 1) for y in labels), "labels must be binary integers")
    require(type(group_ids) is list and len(group_ids) == len(x) and all(type(g) is str for g in group_ids)
            and set(group_ids) == set(m["splits"]["fit"]), "labeled rows must cover exactly fit concepts")
    # Preserve the raw-row reference scale through class means and contrasts;
    # normalizing the tiny class means instead would promote rounding noise.
    scale = float(x.abs().max())
    x = x / scale if scale else x
    positive, negative = [], []
    for group in m["splits"]["fit"]:
        sides = [[i for i, (g, y) in enumerate(zip(group_ids, labels)) if g == group and y == label]
                 for label in (1, 0)]
        require(all(sides), "each fit concept needs both labels")
        positive.append(_mean_rows(x[sides[0]]))
        negative.append(_mean_rows(x[sides[1]]))
    return _fit_contrasts(torch.stack(positive) - torch.stack(negative), manifest=m, method=method, seed=seed,
                          fit_fingerprint=_data_hash([activations], {"labels": labels, "row_ids": row_ids,
                                                                    "group_ids": group_ids}))


def validate_artifact(value):
    keys = {"format", "manifest", "split_fingerprint", "fit_fingerprint", "method", "seed", "width",
            "direction", "undefined_reason", "random_direction", "shuffled_direction",
            "shuffled_undefined_reason", "steering_shuffled_cosine", "fingerprint"}
    require(type(value) is dict and set(value) == keys and value["format"] == FORMAT, "invalid steering artifact schema")
    _json(value)
    _manifest(value["manifest"])
    require(value["method"] in ("mean", "top_pc") and type(value["seed"]) is int and 0 <= value["seed"] < 2**32,
            "invalid artifact estimator")
    width = value["width"]
    require(type(width) is int and 0 < width <= MAX_WIDTH, "invalid artifact width")
    reasons = ("zero_mean_contrast", "tied_top_contrastive_mode", "unoriented_top_contrastive_mode")
    for name, reason in (("direction", "undefined_reason"), ("shuffled_direction", "shuffled_undefined_reason"),
                         ("random_direction", None)):
        vector = value[name]
        if vector is None:
            allowed = reasons + (("insufficient_fit_concepts",) if name == "shuffled_direction" else ())
            require(reason is not None and value[reason] in allowed, "null vector needs a reason")
        else:
            require(type(vector) is list and len(vector) == width
                    and all(type(x) in (float, int) and math.isfinite(x) for x in vector), "invalid direction")
            require(abs(math.hypot(*vector) - 1.) < 1e-6, "direction must have unit norm")
            require(reason is None or value[reason] is None, "defined vector has a null reason")
    cosine = value["steering_shuffled_cosine"]
    if value["direction"] is None or value["shuffled_direction"] is None:
        require(cosine is None, "undefined vectors need null cosine")
    else:
        expected = max(-1., min(1., sum(x * y for x, y in zip(value["direction"], value["shuffled_direction"]))))
        require(type(cosine) in (int, float) and math.isfinite(cosine) and abs(cosine - expected) < 1e-12,
                "invalid steering/shuffle cosine")
    require(_hex(value["fit_fingerprint"]) and value["split_fingerprint"] == _hash(value["manifest"]["splits"])
            and value["fingerprint"] == _hash({k: v for k, v in value.items() if k != "fingerprint"}),
            "artifact fingerprint mismatch")
    return copy.deepcopy(value)


def serialize_artifact(artifact):
    return _json(validate_artifact(artifact))


def deserialize_artifact(raw):
    require(type(raw) is str and len(raw.encode("utf-8")) <= MAX_JSON_BYTES, "artifact exceeds JSON cap")
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "duplicate JSON key")
            result[key] = value
        return result
    return validate_artifact(json.loads(raw, object_pairs_hook=unique))


@torch.inference_mode()
def direction_alignment(artifact, *, delta=None, sensitivity_basis=None):
    """Descriptive signed cosine to supplied dh and projection energy onto J basis."""
    a = validate_artifact(artifact)
    v = None if a["direction"] is None else torch.tensor(a["direction"], dtype=torch.float64)
    result = {"cosine_to_delta": None, "sensitivity_subspace_fraction": None,
              "scope": "descriptive alignment; no shared causal mechanism or transfer claim"}
    if delta is not None:
        d = _matrix(delta, "delta")
        require(d.shape == (1, a["width"]), "delta must be [1,width] in the artifact coordinates")
        unit = _unit(d[0])
        if v is not None and unit is not None:
            result["cosine_to_delta"] = max(-1., min(1., float(v @ unit)))
    if sensitivity_basis is not None:
        q = _matrix(sensitivity_basis, "sensitivity basis", max_rows=MAX_WIDTH)
        require(q.shape[0] == a["width"] and q.shape[1] <= min(128, a["width"])
                and float((q.T @ q - torch.eye(q.shape[1])).norm()) <= 1e-6,
                "J eigenspace columns must be orthonormal in the same coordinates")
        if v is not None:
            result["sensitivity_subspace_fraction"] = min(1., float((q.T @ v).square().sum()))
    return result


@torch.inference_mode()
def steering_model_fingerprint(model, family):
    """Hash all text-decoder/head state bytes and config, in <=1MiB CPU chunks.

    This identifies a hook-free base text decoder, including reduced precision
    bytes; it does not identify the visual encoder or external hook effects.
    """
    layout = decoder_layout(model, family)
    digest = hashlib.sha256(_json({"family": family, "config": layout.decoder.config.to_dict(),
                                  "attention_implementation": layout.decoder.config._attn_implementation}).encode())
    for prefix, module in (("decoder", layout.decoder), ("head", layout.lm_head)):
        state = dict(module.state_dict())
        state.update((name, tensor) for name, tensor in module.named_buffers() if name not in state)
        for name, tensor in sorted(state.items()):
            require(tensor.layout == torch.strided and tensor.device.type in ("cpu", "cuda"), "unsupported model state")
            digest.update(_json([prefix, name, list(tensor.shape), str(tensor.dtype)]).encode())
            # Standard supported decoder state tensors are contiguous.
            require(tensor.is_contiguous(), "noncontiguous model state is unsupported")
            flat = tensor.detach().reshape(-1)
            chunk = max(1, 1_048_576 // tensor.element_size())
            for start in range(0, flat.numel(), chunk):
                digest.update(flat[start:start + chunk].cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _protocol(protocol):
    require(type(protocol) is dict and set(protocol) == {"strength", "max_offtarget_kl",
            "max_offtarget_accuracy_drop", "bootstrap_samples", "seed", "selection"}, "declare the local evaluation protocol")
    _json(protocol)
    for name, maximum in (("strength", 100.), ("max_offtarget_kl", 100.), ("max_offtarget_accuracy_drop", 1.)):
        v = protocol[name]
        require(type(v) in (int, float) and math.isfinite(v)
                and (-maximum <= v <= maximum if name == "strength" else 0 <= v <= maximum), f"invalid {name}")
    require(type(protocol["bootstrap_samples"]) is int and 100 <= protocol["bootstrap_samples"] <= 2000
            and type(protocol["seed"]) is int and 0 <= protocol["seed"] < 2**32
            and protocol["selection"] == "predeclared", "require predeclared strength and bounded bootstrap")
    return copy.deepcopy(protocol)


def _paired_summary(rows, field, condition, control, protocol):
    groups = sorted({r["group_id"] for r in rows})
    values = torch.tensor([sum(r["conditions"][condition][field] - r["conditions"][control][field]
                               for r in rows if r["group_id"] == g)
                           / sum(r["group_id"] == g for r in rows) for g in groups], dtype=torch.float64)
    interval = None
    if len(groups) >= 2:
        gen = torch.Generator().manual_seed(protocol["seed"])
        indices = torch.randint(len(groups), (protocol["bootstrap_samples"], len(groups)), generator=gen)
        interval = torch.quantile(values[indices].mean(1), torch.tensor([.025, .975], dtype=torch.float64)).tolist()
    return {"mean": float(values.mean()), "group_count": len(groups), "paired_group_bootstrap_95": interval,
            "interval_scope": "single predeclared contrast; no correction across layers/sites/strengths"}


@torch.inference_mode()
def evaluate_injection(model, artifact, cases, *, protocol, split="test"):
    """Explicit fixed-prefix next-token test on one frozen, hook-free base decoder.

    Each case declares input_ids, injection position, answer_token, group_id,
    row_id and kind (target/off_target). No tokenizer or generation is involved.
    """
    a, p = validate_artifact(artifact), _protocol(protocol)
    require(split in ("calibration", "test"), "evaluation must be calibration or test")
    m = a["manifest"]
    layout = decoder_layout(model, m["family"])
    require(a["width"] == layout.hidden_size and m["layer"] < len(layout.blocks), "artifact model geometry mismatch")
    state = list(model.parameters()) + list(model.buffers())
    device = layout.lm_head.weight.device
    dtype = layout.lm_head.weight.dtype
    require(device.type in ("cpu", "cuda") and all(t.device == device for t in state), "requires one CPU/CUDA device")
    require(not any(mod.training for mod in model.modules()) and not any(t.requires_grad for t in model.parameters()),
            "requires frozen eval model")
    require(count_forward_hooks(model) == 0, "requires hook-free base model; adapter injections are not supported")
    require(sum(t.numel() * t.element_size() for t in state) <= 16 * 1024**3, "model exceeds 16GiB state cap")
    require(type(cases) is list and 2 <= len(cases) <= MAX_CASES, "invalid case count")
    seen, kinds = set(), set()
    for case in cases:
        require(type(case) is dict and set(case) == {"row_id", "group_id", "kind", "input_ids", "position", "answer_token"},
                "invalid evaluation case schema")
        require(type(case["row_id"]) is str and 0 < len(case["row_id"]) <= 128 and case["row_id"] not in seen,
                "declare unique evaluation row IDs")
        seen.add(case["row_id"])
        require(type(case["group_id"]) is str and case["group_id"] in m["splits"][split]
                and case["kind"] in ("target", "off_target"), "case must belong to declared held-out split")
        kinds.add(case["kind"])
        ids = case["input_ids"]
        require(type(ids) is list and 1 <= len(ids) <= min(MAX_TOKENS, layout.max_positions)
                and all(type(i) is int and 0 <= i < layout.vocab_size for i in ids), "invalid bounded token input")
        require(type(case["position"]) is int and 0 <= case["position"] < len(ids)
                and type(case["answer_token"]) is int and 0 <= case["answer_token"] < layout.vocab_size,
                "invalid injection/answer position")
        require(len(ids) * max(layout.hidden_size, layout.vocab_size) * layout.lm_head.weight.element_size()
                <= MAX_TENSOR_BYTES, "activation/logits exceed per-forward output cap")
        reject_visual_tokens(model, m["family"], torch.tensor(ids))
    require(kinds == {"target", "off_target"}, "both intended and off-target cases are required")
    require({c["group_id"] for c in cases} == set(m["splits"][split]), "cases must cover all declared evaluation concepts")
    require(all({c["kind"] for c in cases if c["group_id"] == group} == {"target", "off_target"}
                for group in m["splits"][split]), "each evaluation concept needs target and off-target cases")
    report = {"format": FORMAT + "-evaluation", "artifact_fingerprint": a["fingerprint"], "split": split,
              "protocol": p, "case_fingerprint": _hash(cases), "model_forwards_upper_bound": len(cases) * len(CONDITIONS),
              "scope": "fixed-prefix next-token log probability/accuracy and off-target KL; no general mechanism claim"}
    if a["direction"] is None or a["shuffled_direction"] is None:
        return {**report, "status": "inconclusive", "reason": "undefined steering or shuffled-label control", "model_forwards": 0}
    directions = {"steering": a["direction"], "random": a["random_direction"], "shuffled": a["shuffled_direction"]}
    deltas = {name: torch.tensor(v, device=device, dtype=dtype) * p["strength"] for name, v in directions.items()}
    require(all(bool(torch.isfinite(v).all()) for v in deltas.values()), "unrepresentable injection")
    norms = {k: float(v.double().norm()) for k, v in deltas.items()}
    require(all(abs(n - abs(p["strength"])) <= abs(p["strength"]) * max(.01, 8 * torch.finfo(dtype).eps)
                for n in norms.values()), "injection norm is not representable at model precision")
    rows, forwards = [], 0
    lease = ModelLease(model)
    try:
        lease.acquire()
        require(steering_model_fingerprint(model, m["family"]) == m["model_fingerprint"], "stale model fingerprint")
        for case in cases:
            ids = torch.tensor([case["input_ids"]], dtype=torch.int64, device=device)
            kwargs = dict(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, return_dict=True)
            logits = {}
            for condition in CONDITIONS:
                if condition in ("baseline", "restoration"):
                    try:
                        output = model(**kwargs)
                    finally:
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                else:
                    base = dict(module_path=layout.path(m["layer"], m["site"]), batch_index=0, token_index=case["position"])
                    if condition == "self_swap":
                        steps = [dict(base, name="saved", operation="capture"),
                                 dict(base, name="self_swap", operation="patch", source_capture="saved")]
                    else:
                        steps = [dict(base, name=condition, operation="null" if condition == "null" else "add")]
                        if condition != "null":
                            steps[0]["value"] = deltas[condition]
                    with ActivationPlan(model, steps, max_tensor_bytes=MAX_TENSOR_BYTES,
                                        max_capture_bytes=MAX_TENSOR_BYTES, _parent_lease=lease) as plan:
                        if device.type == "cpu":
                            output = plan.run_synchronous_cpu(**kwargs)
                        else:
                            try:
                                output = model(**kwargs)
                            finally:
                                torch.cuda.synchronize(device)
                forwards += 1
                require(output.logits.shape == (1, len(case["input_ids"]), layout.vocab_size), "unexpected logits shape")
                logits[condition] = output.logits[0, -1].detach().to(device="cpu", dtype=torch.float64).clone()
                require(bool(torch.isfinite(logits[condition]).all()), "nonfinite logits")
                del output
            baseline_logp = logits["baseline"].log_softmax(0)
            metrics = {}
            for name, values in logits.items():
                logp = values.log_softmax(0)
                metrics[name] = {"answer_log_probability": float(logp[case["answer_token"]]),
                                 "accuracy": float(int(values.argmax()) == case["answer_token"]),
                                 "baseline_kl": max(0., float((baseline_logp.exp() * (baseline_logp - logp)).sum()))}
            rows.append({"row_id": case["row_id"], "group_id": case["group_id"], "kind": case["kind"],
                         "conditions": metrics, "controls_bitwise_equal": all(torch.equal(logits["baseline"], logits[c])
                                                       for c in ("null", "self_swap", "restoration"))})
        lease.verify_tree()
    finally:
        lease.release()
    target, off = ([r for r in rows if r["kind"] == kind] for kind in ("target", "off_target"))
    summaries, budgets = {}, {}
    for name in directions:
        summaries[name] = _paired_summary(target, "answer_log_probability", name, "baseline", p)
        kl = max(r["conditions"][name]["baseline_kl"] for r in off)
        drop = -_paired_summary(off, "accuracy", name, "baseline", p)["mean"]
        budgets[name] = {"max_kl": kl, "accuracy_drop": drop,
                         "passed": kl <= p["max_offtarget_kl"] and drop <= p["max_offtarget_accuracy_drop"]}
    summaries["steering_minus_random"] = _paired_summary(target, "answer_log_probability", "steering", "random", p)
    summaries["steering_minus_shuffled"] = _paired_summary(target, "answer_log_probability", "steering", "shuffled", p)
    result = {**report, "status": "complete" if all(r["controls_bitwise_equal"] for r in rows) else "inconclusive",
              "rows": rows, "target_paired_deltas": summaries, "offtarget_budgets": budgets,
              "realized_injection_norms": norms,
              "model_forwards": forwards}
    _json(result)
    return result
