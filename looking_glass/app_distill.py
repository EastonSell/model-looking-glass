"""Latent-distillation read-outs built on the Compare engine.

``run_lens``          layer-by-layer decode of a finished comparison (no forwards)
``run_sweep``         one causal patch per (layer, site), scored against the donor
``run_triad``         drift geometry of several conditions from one anchor
``analyze_adapters``  spectra and alignment of LoRA weight updates (no forwards)

All metrics are float64.  A ratio whose denominator is at most ``RATIO_EPS`` is
null, and no ratio is clipped: a patch may worsen divergence or overshoot.
"""
from __future__ import annotations

import torch

from .app_adapters import _LAYER, low_rank_svd
from .app_compare import (SharedPrompt, _finite, _forward, _index, _session, applied_condition, describe_conditions,
                          distribution_metrics, parse_condition, parse_layers, parse_sites, require, token_rank,
                          vector_stats)
from .app_lens import MAX_PINNED, MAX_TOP_K, _integer, decoder_modules, planned_bytes, resolve_text

RATIO_EPS = 1e-12
MAX_SWEEP_POINTS = 48

DLA_NOTE = ("DLA = (condition B component output - condition A component output) @ condition A's unembedding weight rows. "
            "This raw linear projection skips final_norm, which is nonlinear, so attention + MLP values are not an exact "
            "additive decomposition of the normalized logit shift.")
LENS_NOTE = ("Each row reads one captured block output through its own condition's final norm and unembedding. Rows below "
             "the last layer are an approximation, not the model's reasoning.")
SWEEP_NOTE = ("Each point patches one token position of the target condition with the donor's clean activation, during the "
              "prompt forward only. Restoration = 100 * (1 - patched divergence / baseline divergence); negative means the "
              "patch moved the target further from the donor. A full block patch at the last layer and last position "
              "reaches the donor by construction when both conditions share the same final norm and unembedding.")
ALIGNMENT_NOTE = ("frobenius_cosine is weight-update alignment only. It does not measure behavioral fidelity, and a low value "
                  "does not prove a separate circuit. Compare each subspace overlap with its chance level.")
DRIFT_NOTE = ("orthogonal_drift_frac is the fraction of the student's drift that is orthogonal to the selected teacher-drift "
              "vector. It does not show where that drift comes from.")


def _options(data, allowed, name):
    require(type(data) is dict and not set(data) - allowed, f"Unknown {name} option")


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > RATIO_EPS else None


def _cosine(inner, first, second):
    return max(-1.0, min(1.0, inner / first / second)) if min(first, second) > RATIO_EPS else None


# --- Weight-space adapter X-ray -----------------------------------------------------------------

def _spectrum(entry):
    """{module path: (U, S, Vh, numerical rank)}; U and Vh keep supported directions only."""
    answer = {}
    for path, (a, b, multiplier) in entry.pairs.items():
        u, s, vh = low_rank_svd(a, b, multiplier)
        rank = int((s > max(a.shape[1], b.shape[0]) * torch.finfo(torch.float64).eps * s[0]).sum())
        answer[path] = u[:, :rank], s, vh[:rank], rank
    return answer


def _module_row(path, rank, s, support, top_k):
    layer = _LAYER.search(path)
    energy, norm, share = s.square(), float(s.norm()), s[:support] / s.sum()
    zero = norm <= RATIO_EPS
    return {"path": path, "layer": int(layer["layer"]) if layer else None, "proj": path.rsplit(".", 1)[-1],
            "rank": rank, "numerical_rank": support, "frobenius_norm": norm,
            "effective_rank": None if zero else float((-(share * share.log()).sum()).exp()),
            "top_singular_values": s[:top_k].tolist(),
            "energy_top1": None if zero else float(energy[:1].sum() / energy.sum()),
            "energy_top4": None if zero else float(energy[:4].sum() / energy.sum())}


def _pair_row(row, first, second):
    """(reported metrics, <dW1, dW2>) for one shared module."""
    (u1, s1, v1, r1), (u2, s2, v2, r2) = first, second
    n1, n2 = float(s1.norm()), float(s2.norm())
    left, right = u1.T @ u2, v1 @ v2.T
    inner = float((s1[:r1, None] * left * right * s2[:r2]).sum())
    defined = min(n1, n2) > RATIO_EPS
    answer = {"path": row["path"], "layer": row["layer"], "proj": row["proj"],
              "frobenius_cosine": _cosine(inner, n1, n2), "norm_ratio": _ratio(n2, n1)}
    for name, overlap, width in (("u", left, u1.shape[0]), ("v", right, v1.shape[1])):
        # Mean squared canonical correlation; two random subspaces average max(r1, r2) / width.
        answer[f"subspace_overlap_{name}"] = float(overlap.square().sum() / min(r1, r2)) if defined else None
        answer[f"subspace_overlap_{name}_chance"] = max(r1, r2) / width if defined else None
    return answer, inner


def analyze_adapters(state, data):
    _options(data, {"adapter_id", "compare_adapter_id", "top_k_sv"}, "adapter analysis")
    top_k = _integer(data.get("top_k_sv", 8), "top_k_sv", 1, 32)
    manager, first_id, second_id = state.runtime.adapters, data.get("adapter_id"), data.get("compare_adapter_id")
    entry, other = manager._get(first_id), None if second_id is None else manager._get(second_id)
    spectra = _spectrum(entry)
    rows = [_module_row(path, entry.pairs[path][0].shape[0], s, rank, top_k) for path, (_, s, _, rank) in spectra.items()]
    total, energy = sum(row["frobenius_norm"] ** 2 for row in rows), {}
    for row in rows:
        energy[row["proj"]] = energy.get(row["proj"], 0.0) + row["frobenius_norm"] ** 2
    norm = total ** .5
    ranks = [row["effective_rank"] for row in rows if row["effective_rank"] is not None]
    answer = {"adapter_id": first_id, "compare_adapter_id": second_id, "top_k_sv": top_k, "modules": rows,
              "summary": {"total_frobenius": norm, "mean_effective_rank": sum(ranks) / len(ranks) if ranks else None,
                          "module_energy": {k: v / total if norm > RATIO_EPS else None for k, v in energy.items()}},
              "note": "Updates are measured at adapter scale 1, before any condition scale."}
    if other is not None:
        second = _spectrum(other)
        pairs = [_pair_row(row, spectra[row["path"]], second[row["path"]]) for row in rows if row["path"] in second]
        other_norm = sum(float(s.square().sum()) for _, s, _, _ in second.values()) ** .5
        answer["comparison"] = {
            "modules": [pair for pair, _ in pairs],
            "only_in_first": [path for path in spectra if path not in second],
            "only_in_second": [path for path in second if path not in spectra],
            # A module missing from one adapter is a zero update there.
            "summary": {"frobenius_cosine": _cosine(sum(inner for _, inner in pairs), norm, other_norm),
                        "norm_ratio": _ratio(other_norm, norm), "shared_modules": len(pairs)},
            "note": ALIGNMENT_NOTE}
    return answer


# --- Differential logit lens --------------------------------------------------------------------

def _decode(state, condition, vectors, finish=None):
    """(float64 CPU logits per vector, decoder text, finish(logits, unembedding weight))."""
    with _session(state, condition) as runtime:
        norm, head, decoder = decoder_modules(runtime.model, runtime._info["family"])
        if runtime._device.type == "cuda":
            from .app_runtime import _cuda_admit
            _cuda_admit(runtime._device, planned_bytes(1, head.weight.shape[0]), runtime._active_cuda_limit)
        logits = []
        # The adapter scope matters when a LoRA targets lm_head itself.
        with torch.inference_mode(), applied_condition(runtime, condition):
            for vector in vectors:
                value = vector.to(head.weight.device, head.weight.dtype)[None, None]
                logits.append(head(norm(value))[0, 0].to("cpu", torch.float64))
                require(bool(torch.isfinite(logits[-1]).all()), "Lens read-out produced nonfinite logits")
        result = None if finish is None else finish(logits, head.weight)
        del norm, head  # A temporary checkpoint can then leave the GPU.
        return logits, decoder, result


def _token_row(token, a, b, p_a, p_b, label):
    return {"token_id": token, "text": label(token), "a_logit": float(a[token]), "b_logit": float(b[token]),
            "delta_logit": float(b[token] - a[token]), "a_prob": float(p_a[token]), "b_prob": float(p_b[token]),
            "delta_prob": float(p_b[token] - p_a[token]), "a_rank": token_rank(a, token), "b_rank": token_rank(b, token)}


def run_lens(state, data):
    _options(data, {"compare_id", "position", "top_k", "pinned_token_ids", "resolve_text"}, "comparison lens")
    current, stale = state.comparison, "Comparison is stale; run the comparison again"
    require(current is not None and data.get("compare_id") == current["compare_id"], stale)
    for side, entry in current["adapters"].items():
        if isinstance(entry, dict):
            for adapter_id, expected in entry.items():
                require(state.runtime.adapters._adapters.get(adapter_id) is expected, stale)
        elif entry is not None:
            loaded = state.runtime.adapters._adapters.get(current["conditions"][side].get("adapter_id"))
            require(entry is loaded, stale)
    layers = sorted(layer for layer, site in current["a"] if site == "block")
    require(layers, "Include the block site in the comparison to read it through the lens")
    length, vocabulary = current["a"][(layers[0], "block")].shape[0], current["logits"]["a"].numel()
    position = length - 1 if data.get("position") is None else _index(data["position"], "position")
    require(position < length, f"position must be below {length}")
    top_k = min(vocabulary, _integer(data.get("top_k", 5), "top_k", 1, MAX_TOP_K))
    pinned = data.get("pinned_token_ids") or []
    require(type(pinned) is list and len(pinned) <= MAX_PINNED
            and all(type(t) is int and 0 <= t < vocabulary for t in pinned) and len(set(pinned)) == len(pinned),
            f"pinned_token_ids must be at most {MAX_PINNED} distinct vocabulary token IDs")
    label = current["label"]
    resolved = None if data.get("resolve_text") is None else resolve_text(state.runtime.tokenizer, data["resolve_text"])
    blocks = {side: [current[side][(layer, "block")][position] for layer in layers] for side in "ab"}
    components = [site for site in ("attention", "mlp") if (layers[0], site) in current["a"]]

    def top(logits, probabilities):
        return [{"token_id": t, "text": label(t), "logit": float(logits[t]), "prob": float(probabilities[t]), "rank": n + 1}
                for n, t in enumerate(torch.topk(logits, top_k).indices.tolist())]

    def movers(delta):
        return ([t for t in torch.topk(delta, top_k).indices.tolist() if delta[t] > 0],
                [t for t in torch.topk(-delta, top_k).indices.tolist() if delta[t] < 0])

    logits_b, decoder, _ = _decode(state, current["conditions"]["b"], blocks["b"])

    def summarize(logits_a, weight):
        shifted, rows = [movers(b - a) for a, b in zip(logits_a, logits_b)], []
        for layer, a, b, (promoted, suppressed) in zip(layers, logits_a, logits_b, shifted):
            metrics, log_a, log_b = distribution_metrics(a, b)
            p_a, p_b = log_a.exp(), log_b.exp()

            def tokens(ids):
                return [_token_row(t, a, b, p_a, p_b, label) for t in ids]
            dla = None
            if components:
                # The last row's movers appear at every depth, so one token can be followed through the layers.
                ids = list(dict.fromkeys(pinned + promoted + suppressed + shifted[-1][0] + shifted[-1][1]))
                directions = weight[torch.tensor(ids, dtype=torch.long, device=weight.device)].to("cpu", torch.float64)
                values = {site: (directions @ (current["b"][(layer, site)][position].double()
                                               - current["a"][(layer, site)][position].double())).tolist()
                          for site in components}
                dla = [{"token_id": t, "text": label(t), "attention": None, "mlp": None,
                        **{site: values[site][n] for site in components}} for n, t in enumerate(ids)]
            rows.append({"layer": layer, **metrics, "a_entropy": float(-(p_a * log_a).sum()),
                         "b_entropy": float(-(p_b * log_b).sum()), "a_top": top(a, p_a), "b_top": top(b, p_b),
                         "pinned": tokens(pinned), "delta_top_promoted": tokens(promoted),
                         "delta_top_suppressed": tokens(suppressed), "dla": dla})
        return rows
    # Condition A runs second because DLA reads its unembedding while it is loaded.
    logits_a, _, rows = _decode(state, current["conditions"]["a"], blocks["a"], summarize)

    consistency = None
    if layers[-1] == current["depth"] - 1 and position == length - 1:
        consistency = {f"{side}_max_abs_logit_delta": float((values[-1] - current["logits"][side]).abs().max())
                       for side, values in (("a", logits_a), ("b", logits_b))}
    return {"compare_id": current["compare_id"], "position": position, "top_k": top_k, "decoder": decoder, "layers": rows,
            "pinned": [{"token_id": t, "text": label(t)} for t in pinned], "resolved": resolved,
            "dla_mode": "raw_unembed_projection", "dla_normalization_note": DLA_NOTE,
            # Last-layer read-out against the logits the model really produced; null when not captured.
            "consistency": consistency, "note": LENS_NOTE}


# --- Causal patching sweep ----------------------------------------------------------------------

def run_sweep(state, data):
    _options(data, {"prompt", "condition_a", "condition_b", "target_condition", "sites", "layers", "token_position",
                    "alpha", "cumulative", "max_points"}, "sweep")
    conditions = {side: parse_condition(data.get(f"condition_{side}"), f"condition_{side}") for side in "ab"}
    target = data.get("target_condition")
    require(target in ("a", "b"), "target_condition must be a or b")
    source = "b" if target == "a" else "a"
    sites, layers = parse_sites(data.get("sites"), ("block",)), parse_layers(data.get("layers"))
    position = None if data.get("token_position") is None else _index(data["token_position"], "token_position")
    alpha, cumulative = _finite(data.get("alpha", 1.0), "alpha"), data.get("cumulative", False)
    require(type(cumulative) is bool, "cumulative must be true or false")
    limit = _integer(data.get("max_points", MAX_SWEEP_POINTS), "max_points", 1, MAX_SWEEP_POINTS)
    describe_conditions(state, conditions.values())
    shared = SharedPrompt(data.get("prompt"))

    # The donor runs first: its vectors must exist before the target is patched.
    with shared.condition(state, conditions[source]) as (runtime, ids, mask):
        position, layers = shared.position(position), shared.layers(layers)
        grid = [(layer, site) for layer in layers for site in sites]
        require(len(grid) <= limit, f"This sweep has {len(grid)} points but the limit is {limit}; choose fewer layers or sites")
        needed = [(layer, site) for layer in range(layers[-1] + 1) for site in sites] if cumulative else grid
        donor = _forward(runtime, conditions[source], ids, mask, points=needed, position=position)
        del ids, mask

    points = []
    with shared.condition(state, conditions[target]) as (runtime, ids, mask):
        def run(points=(), where=(), vectors=None, strength=1.0):
            edits = [({"layer": layer, "site": site, "token_position": position, "operation": "patch_from_other",
                       "alpha": strength}, vectors[(layer, site)]) for layer, site in where]
            return _forward(runtime, conditions[target], ids, mask, points=points, position=position, edits=edits)
        clean = run(points=needed)
        null = run(where=needed, vectors=clean["hidden"])
        base, log_before, log_donor = distribution_metrics(clean["logits"], donor["logits"])
        token = int(donor["logits"].argmax())
        before = float(log_before[token].exp())
        for layer, site in grid:
            where = [(k, site) for k in range(layer + 1)] if cumulative else [(layer, site)]
            patched = run(where=where, vectors=donor["hidden"], strength=alpha)
            left, log_after, _ = distribution_metrics(patched["logits"], donor["logits"])
            moved, _, _ = distribution_metrics(clean["logits"], patched["logits"])
            js, tv = (None if base[key] <= RATIO_EPS else 100 * (1 - left[key] / base[key])
                      for key in ("js_divergence", "total_variation"))
            points.append({"layer": layer, "site": site, "edit_l2": patched["edit_l2"],
                           "kl_before_after": moved["kl_a_to_b"], "kl_to_donor": left["kl_a_to_b"],
                           "js_to_donor": left["js_divergence"], "tv_to_donor": left["total_variation"],
                           "js_restoration_pct": js, "tv_restoration_pct": tv,
                           "top_token_delta_prob": float(log_after[token].exp()) - before})
        restored = run()
        del ids, mask

    def largest(other):
        return float((other["logits"] - clean["logits"]).abs().max())
    answer = {"prompt": data["prompt"], "tokens": shared.tokens(), "condition_a": conditions["a"], "condition_b": conditions["b"],
              "target_condition": target, "donor_condition": source, "token_position": position, "alpha": alpha,
              "cumulative": cumulative, "layers": layers, "sites": sites,
              # Directions: KL(target || donor), as in the points, then KL(donor || target).
              "baseline": {"kl_to_donor": base["kl_a_to_b"], "kl_from_donor": base["kl_b_to_a"],
                           "js_divergence": base["js_divergence"], "total_variation": base["total_variation"]},
              # The donor's most likely next token; top_token_delta_prob follows it in the target.
              "top_token": {"token_id": token, "text": shared.label(token), "target_prob": before,
                            "donor_prob": float(log_donor[token].exp())},
              "points": points, "controls": {**shared.controls(), "null_edit_max_abs_logit_delta": largest(null),
                                             "restored_max_abs_logit_delta": largest(restored)}, "note": SWEEP_NOTE}
    if shared.vram is not None:
        answer["vram_bytes"] = shared.vram
    return answer


# --- Triad and scale-sweep geometry -------------------------------------------------------------

def drift_pair(teacher, student):
    """Geometry of one drift vector relative to another; null when either is zero."""
    n_t, n_s = float(teacher.norm()), float(student.norm())
    if min(n_t, n_s) <= RATIO_EPS:
        return {"alignment_cosine": None, "transfer_ratio": None, "orthogonal_drift_frac": None}
    unit = teacher / n_t
    along = float(unit @ student)
    return {"alignment_cosine": max(-1.0, min(1.0, along / n_s)), "transfer_ratio": along / n_t,
            "orthogonal_drift_frac": min(1.0, float((student - along * unit).norm()) / n_s)}


def trajectory(vectors, *, center):
    """First three principal coordinates from an exact SVD; ``vectors`` is [(condition, layer, vector)]."""
    matrix = torch.stack([vector for _, _, vector in vectors])
    if center:
        matrix = matrix - matrix.mean(0)
    u, s, _ = torch.linalg.svd(matrix, full_matrices=False)
    # SVD signs are arbitrary: make each axis's largest coordinate positive.
    signs = torch.sign(u.gather(0, u.abs().argmax(0, keepdim=True)))[0]
    kept, total = min(3, s.numel()), float(s.square().sum())
    values, coordinates = torch.zeros(3, dtype=torch.float64), torch.zeros(len(vectors), 3, dtype=torch.float64)
    values[:kept], coordinates[:, :kept] = s[:kept], (u * signs * s)[:, :kept]
    return {"singular_values": values.tolist(),
            "explained_variance": (values.square() / total).tolist() if total ** .5 > RATIO_EPS else None,
            "points": [{"condition": condition, "layer": layer, "x": x, "y": y, "z": z}
                       for (condition, layer, _), (x, y, z) in zip(vectors, coordinates.tolist())]}


def run_triad(state, data):
    _options(data, {"prompt", "anchor", "conditions", "layers", "sites", "token_position"}, "triad")
    conditions = data.get("conditions")
    require(type(conditions) is list and 2 <= len(conditions) <= 7, "conditions must list 2 to 7 conditions")
    conditions = [parse_condition(value, f"conditions[{n}]") for n, value in enumerate(conditions)]
    anchor = parse_condition(data.get("anchor"), "anchor")
    sites, layers = parse_sites(data.get("sites"), ("block",)), parse_layers(data.get("layers"))
    position = None if data.get("token_position") is None else _index(data["token_position"], "token_position")
    describe_conditions(state, [anchor, *conditions])
    shared, runs = SharedPrompt(data.get("prompt")), []
    for condition in [anchor, *conditions]:
        with shared.condition(state, condition) as (runtime, ids, mask):
            if not runs:
                position, layers = shared.position(position), shared.layers(layers)
                points = [(layer, site) for layer in layers for site in sites]
            run = _forward(runtime, condition, ids, mask, points=points, position=position)
            runs.append({"logits": run["logits"], "hidden": {p: v.double() for p, v in run["hidden"].items()}})
            del ids, mask
    base, others = runs[0], runs[1:]
    drift = [{p: run["hidden"][p] - base["hidden"][p] for p in points} for run in others]

    def output(logits):
        log = torch.log_softmax(logits, -1)
        token = int(logits.argmax())
        return {"entropy": float(-(log.exp() * log).sum()),
                "top_token": {"token_id": token, "text": shared.label(token), "prob": float(log[token].exp())}}
    geometry, outputs = [], []
    for point in points:
        rows = []
        for n, run in enumerate(others):
            stats = vector_stats(base["hidden"][point], run["hidden"][point])
            rows.append({"index": n, "l2_from_anchor": stats["l2_diff"], "cosine_dist_from_anchor": stats["cosine_dist"]})
        geometry.append({"layer": point[0], "site": point[1], "conditions": rows,
                         "pairs": [{"teacher": i, "student": j, **drift_pair(drift[i][point], drift[j][point])}
                                   for i in range(len(drift)) for j in range(len(drift)) if i != j]})
    for n, run in enumerate(others):
        metrics, _, _ = distribution_metrics(base["logits"], run["logits"])
        outputs.append({"index": n, "kl_anchor_to_condition": metrics["kl_a_to_b"],
                        "kl_condition_to_anchor": metrics["kl_b_to_a"], "js_divergence": metrics["js_divergence"],
                        "total_variation": metrics["total_variation"], **output(run["logits"])})
    # Condition null is the anchor. Depth dominates the hidden-state path; the drift path shows the conditions apart.
    hidden_path = [{"site": site, **trajectory([(n - 1 if n else None, layer, run["hidden"][(layer, site)])
                    for n, run in enumerate(runs) for layer in layers], center=True)} for site in sites]
    drift_path = [{"site": site, **trajectory([(n, layer, run[(layer, site)])
                   for n, run in enumerate(drift) for layer in layers], center=False)} for site in sites]
    answer = {"prompt": data["prompt"], "tokens": shared.tokens(), "anchor": anchor, "conditions": conditions,
              "token_position": position, "layers": layers, "sites": sites, "geometry": geometry,
              "anchor_output": output(base["logits"]), "outputs": outputs, "trajectory_3d": hidden_path,
              "drift_trajectory_3d": drift_path, "controls": shared.controls(), "note": DRIFT_NOTE}
    if shared.vram is not None:
        answer["vram_bytes"] = shared.vram
    return answer


def run_superposition(state, data):
    """Multi-adapter algebraic superposition and linear-interference diagnostics."""
    from .adapter_superposition import run_superposition as _run_superposition
    return _run_superposition(state, data)


def run_batch_observatory(state, data):
    """Bounded multi-prompt batch observatory runner (Diff Lens, Triad, Sweep)."""
    from .batch_observatory import run_batch_observatory as _run_batch_observatory
    return _run_batch_observatory(state, data)
