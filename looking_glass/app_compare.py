"""Side-by-side activation and next-token comparison of two model conditions.

Both conditions read the same token IDs through one uncached forward each.  LoRA
and edit hooks are scoped to that forward, and every run reports hook counts and
a weight checksum.  Differences are numerical diagnostics, not explanations.
"""
from __future__ import annotations

from contextlib import contextmanager
import math
from pathlib import Path
import secrets

import torch

from .app_adapters import validate_rank_slice, validate_recipe, validate_scale
from .qwen_trace import (ROLES, boundary_hooks, capture_tensor, count_forward_hooks, decoder_forward,
                         decoder_layout, replace_tensor, text_config)

MAX_PROMPT_TOKENS = 1024
MAX_NEW_TOKENS = 64
TOP_TOKENS = 10
TOP_SHIFTS = 20
TOP_FEATURES = 10
MAX_PAGE = 4096
MAX_VALUE = float(torch.finfo(torch.float32).max)
CHECKSUM_CHUNK = 2**24
OPERATIONS = ("zero", "add", "replace", "patch_from_other")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(value, name):
    require(type(value) in (int, float) and abs(value) <= MAX_VALUE, f"{name} must be a finite float32 number")
    return float(value)


def _index(value, name):
    require(type(value) is int and value >= 0, f"{name} must be a nonnegative integer")
    return value


def _site(value):
    value = "attention" if value == "attn" else value
    require(type(value) is str and value in ROLES, "site must be attention, mlp or block")
    return value


def format_recipe_label(terms):
    """Human-readable algebraic label for a multi-adapter recipe, e.g. '1*A - 1*B'."""
    parts = []
    for index, term in enumerate(terms):
        scale = float(term.get("scale", 1.0))
        name = term.get("label") or term["adapter_id"]
        rslice = term.get("rank_slice")
        suffix = f"[{rslice[0]}:{rslice[1]}]" if rslice is not None else ""
        mag = f"{abs(scale):g}"
        if index == 0:
            sign = "-" if scale < 0 else ""
            parts.append(f"{sign}{mag}*{name}{suffix}")
        else:
            op = " - " if scale < 0 else " + "
            parts.append(f"{op}{mag}*{name}{suffix}")
    return "".join(parts)


def parse_condition(value, name):
    require(type(value) is dict and value.get("kind") in ("base", "adapter", "adapter_recipe", "checkpoint"),
            f"{name} kind must be base, adapter, adapter_recipe or checkpoint")
    allowed = {"base": set(), "adapter": {"adapter_id", "scale", "rank_slice"},
               "adapter_recipe": {"adapters"}, "checkpoint": {"path"}}[value["kind"]]
    require(not {k for k, v in value.items() if v is not None} - allowed - {"kind"}, f"Unknown {name} option")
    if value["kind"] == "adapter":
        require(type(value.get("adapter_id")) is str, f"{name} needs a loaded adapter_id")
        condition = {"kind": "adapter", "adapter_id": value["adapter_id"], "scale": validate_scale(value.get("scale", 1.0))}
        if value.get("rank_slice") is not None:
            condition["rank_slice"] = list(validate_rank_slice(value["rank_slice"]))
        return condition
    if value["kind"] == "adapter_recipe":
        terms = validate_recipe(value.get("adapters"), min_terms=2)
        cleaned = []
        for term in terms:
            item = {"adapter_id": term["adapter_id"], "scale": term["scale"]}
            if term["rank_slice"] is not None:
                item["rank_slice"] = term["rank_slice"]
            cleaned.append(item)
        return {"kind": "adapter_recipe", "adapters": cleaned}
    if value["kind"] == "checkpoint":
        path = value.get("path")
        require(type(path) is str and 0 < len(path.strip()) <= 4096, f"{name} needs a local checkpoint path")
        return {"kind": "checkpoint", "path": str(Path(path).expanduser().resolve(strict=True))}
    return {"kind": "base"}


def parse_sites(value, default=ROLES):
    """Distinct boundary names in the order each block runs them."""
    value = list(default) if value in (None, "auto") else value
    require(type(value) is list and value, "targets must be auto or a nonempty list of sites")
    selected = {_site(site) for site in value}
    return [role for role in ROLES if role in selected]


def parse_layers(value):
    """None for every layer, otherwise sorted distinct indices."""
    if value in (None, "all"):
        return None
    require(type(value) is list and value and all(type(x) is int and x >= 0 for x in value)
            and len(set(value)) == len(value), "layers must be all or distinct layer indices")
    return sorted(value)


def describe_conditions(state, conditions):
    """Add display names and reject missing adapters or bad slices before any forward."""
    for condition in conditions:
        if condition["kind"] == "adapter":
            condition["label"] = state.runtime.adapters.record(condition["adapter_id"])["label"]
            if "rank_slice" in condition:
                state.runtime.adapters.check_slice(condition["adapter_id"], condition["rank_slice"])
        elif condition["kind"] == "adapter_recipe":
            for term in condition["adapters"]:
                term["label"] = state.runtime.adapters.record(term["adapter_id"])["label"]
                if "rank_slice" in term:
                    state.runtime.adapters.check_slice(term["adapter_id"], term["rank_slice"])
            condition["label"] = format_recipe_label(condition["adapters"])
        elif condition["kind"] == "checkpoint":
            condition["name"] = Path(condition["path"]).name


def parse_intervention(value):
    if value is None:
        return None
    allowed = {"target_condition", "layer", "site", "token_position", "operation", "feature_index", "value", "alpha"}
    require(type(value) is dict and not set(value) - allowed, "Unknown intervention option")
    require(value.get("target_condition") in ("a", "b"), "target_condition must be a or b")
    operation = value.get("operation")
    require(operation in OPERATIONS, "operation must be zero, add, replace or patch_from_other")
    edit = {"target_condition": value["target_condition"], "layer": _index(value.get("layer"), "layer"),
            "site": _site(value.get("site")), "token_position": _index(value.get("token_position"), "token_position"),
            "operation": operation}
    feature = value.get("feature_index")
    if feature is not None:
        edit["feature_index"] = _index(feature, "feature_index")
    if operation in ("add", "replace"):
        require(feature is not None, f"{operation} needs a feature_index")
        edit["value"] = _finite(value.get("value"), "value")
    else:
        require(value.get("value") is None, f"{operation} takes no value")
    if operation == "patch_from_other":
        edit["alpha"] = _finite(value.get("alpha", 1.0), "alpha")
    return edit


def weight_checksum(model):
    """Per-parameter sums of raw bits; detects mutation, not a cryptographic hash."""
    views, totals = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}, []
    for parameter in model.parameters():
        bits = parameter.detach().reshape(-1).view(views[parameter.element_size()])
        totals.append(sum(int(part.sum(dtype=torch.int64)) for part in bits.split(CHECKSUM_CHUNK)))
    return tuple(totals)


def apply_edit(vector, edit, donor):
    """Return the edited vector; arithmetic is float32 before the model dtype."""
    changed = vector.to(torch.float32).clone()
    feature = edit.get("feature_index")
    where = slice(None) if feature is None else slice(feature, feature + 1)
    if edit["operation"] == "zero":
        changed[where] = 0
    elif edit["operation"] == "add":
        changed[where] += edit["value"]
    elif edit["operation"] == "replace":
        changed[where] = edit["value"]
    elif edit["alpha"] == 1:
        changed[where] = donor.to(changed)[where]
    else:
        changed[where] += edit["alpha"] * (donor.to(changed) - changed)[where]
    changed = changed.to(vector.dtype)
    require(bool(torch.isfinite(changed).all()), "The intervention produced nonfinite activations")
    return changed


def _recipe_terms(condition):
    return [{"adapter_id": t["adapter_id"], "scale": t.get("scale", 1.0), "rank_slice": t.get("rank_slice")}
            for t in condition["adapters"]]


@contextmanager
def applied_condition(runtime, condition):
    """Scoped adapter hooks for one condition; a no-op for base and checkpoint conditions."""
    if condition["kind"] == "adapter_recipe":
        with runtime.adapters.applied_many(runtime.model, _recipe_terms(condition)):
            yield
        return
    adapter = condition["adapter_id"] if condition["kind"] == "adapter" else None
    with runtime.adapters.applied(runtime.model, adapter, condition.get("scale", 1.0), condition.get("rank_slice")):
        yield


def _forward(runtime, condition, ids, mask, *, points=(), new_tokens=0, edits=(), position=None):
    """One prompt forward (captured/edited), then optional greedy cached decoding.

    ``edits`` is a list of (edit, donor vector) at distinct boundaries.  With
    ``position``, only that token's vectors are copied from each captured point.
    """
    model, family = runtime.model, runtime._info["family"]
    layout, saved, applied = decoder_layout(model, family), {}, {}

    def recorder(point):
        def hook(_module, _inputs, output):
            value = capture_tensor(output)[0][0]
            saved[point] = (value if position is None else value[position]).detach().to("cpu", torch.float32, copy=True)
        return hook

    def editor(index, edit, donor):
        def hook(_module, _inputs, output):
            value = capture_tensor(output)[0].clone()
            original = value[0, edit["token_position"]].clone()
            changed = apply_edit(original, edit, donor)
            value[0, edit["token_position"]] = changed
            applied[index] = float((changed.double() - original.double()).norm())
            return replace_tensor(output, value)
        return hook

    hooks = [(layout.path(edit["layer"], edit["site"]), editor(index, edit, donor))
             for index, (edit, donor) in enumerate(edits)]
    hooks += [(layout.path(*point), recorder(point)) for point in points]
    generated, eos = [], text_config(model.config).eos_token_id
    eos = set(eos) if isinstance(eos, (list, tuple)) else {eos}
    with torch.inference_mode(), applied_condition(runtime, condition):
        # Capture/edit hooks cover the prompt forward only, not cached decoding.
        with boundary_hooks(model, hooks):
            output = decoder_forward(model, ids, mask, last_only=True, use_cache=new_tokens > 1)
        logits = output.logits[0, -1].detach().to("cpu", torch.float64, copy=True)
        while len(generated) < new_tokens:
            generated.append(int(output.logits[0, -1].argmax()))
            if generated[-1] in eos or len(generated) == new_tokens:
                break
            mask = torch.cat((mask, mask.new_ones((1, 1))), dim=1)
            output = decoder_forward(model, ids.new_tensor([[generated[-1]]]), mask, last_only=True,
                                     use_cache=True, past=output.past_key_values)
    require(bool(torch.isfinite(logits).all()) and all(bool(torch.isfinite(v).all()) for v in saved.values()),
            "The model produced nonfinite values; no comparison was published")
    if len(saved) != len(points) or len(applied) != len(edits):
        raise RuntimeError("a selected decoder boundary did not run")
    return {"hidden": saved, "logits": logits, "generated": generated,
            "edit_l2": math.hypot(*applied.values())}


def _admit(runtime, condition, tokens, new_tokens):
    if runtime._device.type != "cuda":
        return
    from .app_runtime import _cuda_admit
    config = text_config(runtime.model.config)
    heads, context = config.num_attention_heads, tokens + new_tokens
    inner = getattr(config, "intermediate_size", None) or getattr(config, "n_inner", None) or 4 * config.hidden_size
    planned = (3 * heads * context * context * 4 + 8 * context * (inner + config.hidden_size) * 4
               + 2 * config.num_hidden_layers * context * config.hidden_size * 4 + 4 * config.vocab_size * 4)
    if "rank_slice" in condition:
        planned += runtime.adapters.slice_bytes(condition["adapter_id"], condition["rank_slice"])
    elif condition["kind"] == "adapter_recipe":
        planned += runtime.adapters.recipe_slice_bytes(_recipe_terms(condition))
    _cuda_admit(runtime._device, planned, runtime._active_cuda_limit)


@contextmanager
def _session(state, condition):
    """The runtime holding this condition's weights, with exclusive access."""
    owner = state.runtime
    info = owner.info()
    if condition["kind"] != "checkpoint" or (info and info.get("path") == condition["path"] and info.get("mode") != "chat"):
        require(info is not None, "Load a base model first")
        with owner.comparison_session():
            yield owner
        return
    from .app_runtime import LocalModelRuntime
    with owner.parked():
        other = LocalModelRuntime(max_model_bytes=owner.max_model_bytes, max_auto_vram_bytes=owner.max_auto_vram_bytes)
        try:
            qwen = info is not None and info["family"].startswith("qwen") and info.get("mode") != "chat"
            other.load(condition["path"], device=info["device"] if info else "auto", mode="capture",
                       dtype=info["dtype"] if qwen else None)
            with other.comparison_session():
                yield other
        finally:
            other.unload()


class SharedPrompt:
    """One prompt read by several conditions: alignment checks and safety totals."""

    def __init__(self, prompt):
        self.prompt, self.geometry, self.ids, self.tokenizer = prompt, None, None, None
        self.hooks_before = self.hooks_after = 0
        self.unchanged, self.vram = True, None

    @contextmanager
    def condition(self, state, condition, new_tokens=1):
        """Yield (runtime, ids, mask) after proving this condition is comparable with earlier ones."""
        with _session(state, condition) as runtime:
            model, info = runtime.model, runtime._info
            layout = decoder_layout(model, info["family"])
            self.hooks_before += count_forward_hooks(model)
            checksum = weight_checksum(model)
            ids, mask = runtime._text_inputs(self.prompt, {"max_input_tokens": MAX_PROMPT_TOKENS})
            current = (info["family"], len(layout.blocks), layout.hidden_size, layout.vocab_size)
            if self.geometry is None:
                self.geometry, self.ids, self.tokenizer = current, ids[0].tolist(), runtime.tokenizer
                require(len(self.ids) + new_tokens <= layout.max_positions, "Prompt and continuation exceed the model context")
            else:
                require(current == self.geometry, "Conditions must share model family, layer count, width and vocabulary size")
                require(ids[0].tolist() == self.ids, "Conditions tokenize this prompt differently, so positions cannot be compared")
                if runtime.tokenizer is not self.tokenizer:
                    # Equal prompt IDs do not prove that every output ID means the same token.
                    require(runtime.tokenizer.get_vocab() == self.tokenizer.get_vocab(),
                            "Conditions have different tokenizer vocabularies, so next-token shifts cannot be compared")
            _admit(runtime, condition, len(self.ids), new_tokens)
            ids, mask = ids.to(runtime._device), mask.to(runtime._device)
            yield runtime, ids, mask
            if runtime._device.type == "cuda":
                self.vram = max(self.vram or 0, int(torch.cuda.max_memory_allocated(runtime._device)))
            self.hooks_after += count_forward_hooks(model)
            self.unchanged = self.unchanged and weight_checksum(model) == checksum
            condition.update(family=info["family"], dtype=info["dtype"], device=info["device"])
            # Release references so a temporary checkpoint can leave the GPU.
            del model, layout, ids, mask

    def layers(self, chosen):
        depth = self.geometry[1]
        require(chosen is None or chosen[-1] < depth, f"layers must be below {depth} for this model")
        return list(range(depth)) if chosen is None else chosen

    def position(self, value):
        length = len(self.ids)
        position = length - 1 if value is None else value
        require(position < length, f"token_position must be below {length} for this prompt")
        return position

    def label(self, token):
        try:
            return str(self.tokenizer.decode([token]))[:64]
        except Exception:
            return f"<{token}>"

    def tokens(self):
        return [{"position": i, "token_id": t, "text": self.label(t)} for i, t in enumerate(self.ids)]

    def controls(self):
        return {"hooks_remaining_before": self.hooks_before, "hooks_remaining_after": self.hooks_after,
                "base_weights_unchanged": self.unchanged, "token_ids_aligned": True}


def distribution_metrics(a, b):
    """Full-vocabulary float64 divergences plus both log-probability vectors."""
    log_a, log_b = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
    p_a, p_b = log_a.exp(), log_b.exp()
    log_m = torch.logaddexp(log_a, log_b) - math.log(2)

    def divergence(p, log_p, log_q):
        return max(0.0, float((p * (log_p - log_q)).sum()))
    return {"kl_a_to_b": divergence(p_a, log_a, log_b), "kl_b_to_a": divergence(p_b, log_b, log_a),
            "js_divergence": (divergence(p_a, log_a, log_m) + divergence(p_b, log_b, log_m)) / 2,
            "total_variation": float((p_b - p_a).abs().sum() / 2)}, log_a, log_b


def token_rank(logits, token):
    return int((logits > logits[token]).sum()) + 1


def logit_shift(a, b, label):
    """Full-vocabulary float64 comparison of two next-token distributions."""
    metrics, log_a, log_b = distribution_metrics(a, b)
    p_a, p_b = log_a.exp(), log_b.exp()

    def top(logits, logs, probabilities):
        ids = torch.topk(logits, min(TOP_TOKENS, logits.numel())).indices.tolist()
        return [{"token_id": i, "text": label(i), "logit": float(logits[i]), "logprob": float(logs[i]),
                 "prob": float(probabilities[i]), "rank": n + 1} for n, i in enumerate(ids)]

    delta = p_b - p_a
    shifts = [{"token_id": i, "text": label(i), "a_logit": float(a[i]), "b_logit": float(b[i]),
               "delta_logit": float(b[i] - a[i]), "a_logprob": float(log_a[i]), "b_logprob": float(log_b[i]),
               "delta_logprob": float(log_b[i] - log_a[i]), "a_prob": float(p_a[i]), "b_prob": float(p_b[i]),
               "delta_prob": float(delta[i]), "a_rank": token_rank(a, i), "b_rank": token_rank(b, i)}
              for i in torch.topk(delta.abs(), min(TOP_SHIFTS, delta.numel())).indices.tolist()]
    return {**metrics, "a_top_tokens": top(a, log_a, p_a),
            "b_top_tokens": top(b, log_b, p_b), "top_shifts": shifts}


def vector_stats(a, b):
    """Float64 difference metrics; undefined ratios are null."""
    a, b = a.double().reshape(-1), b.double().reshape(-1)
    delta, norm_a, norm_b = b - a, float(a.norm()), float(b.norm())
    l2 = float(delta.norm())
    if l2 == 0:
        cosine = 1.0
    else:
        cosine = max(-1.0, min(1.0, float(a @ b) / (norm_a * norm_b))) if norm_a and norm_b else None
    return {"l2_diff": l2, "rel_l2_diff": l2 / norm_a if norm_a else (0.0 if l2 == 0 else None),
            "cosine_sim": cosine, "cosine_dist": None if cosine is None else 1 - cosine,
            "max_abs_diff": float(delta.abs().max()), "mean_abs_diff": float(delta.abs().mean())}


def layer_diff(layer, site, a, b):
    positions = []
    for position in range(a.shape[0]):
        stats = vector_stats(a[position], b[position])
        positions.append({"position": position, **{k: stats[k] for k in ("l2_diff", "cosine_dist", "max_abs_diff")}})
    last_a, last_b = a[-1].double(), b[-1].double()
    delta = last_b - last_a
    top = torch.topk(delta.abs(), min(TOP_FEATURES, delta.numel())).indices.tolist()
    return {"layer": layer, "site": site, **vector_stats(a, b), "per_position": positions,
            "top_features_position": a.shape[0] - 1,
            "top_features": [{"index": i, "a_val": float(last_a[i]), "b_val": float(last_b[i]),
                              "delta": float(delta[i])} for i in top]}


def run_compare(state, data):
    state.comparison = None  # A failed request never leaves an older result posing as the new one.
    allowed = {"prompt", "condition_a", "condition_b", "layers", "targets", "max_new_tokens", "intervention"}
    require(type(data) is dict and not set(data) - allowed, "Unknown comparison option")
    conditions = {"a": parse_condition(data.get("condition_a"), "condition_a"),
                  "b": parse_condition(data.get("condition_b"), "condition_b")}
    edit = parse_intervention(data.get("intervention"))
    new_tokens = data.get("max_new_tokens", 1)
    require(type(new_tokens) is int and 1 <= new_tokens <= MAX_NEW_TOKENS, f"max_new_tokens must be 1 to {MAX_NEW_TOKENS}")
    targets, layers = parse_sites(data.get("targets")), parse_layers(data.get("layers"))
    describe_conditions(state, conditions.values())
    # An unloaded adapter's ID can be reused, so the lens checks identity, not names.
    def _adapter_entries(condition):
        if condition["kind"] == "adapter":
            return {condition["adapter_id"]: state.runtime.adapters._get(condition["adapter_id"])}
        if condition["kind"] == "adapter_recipe":
            return {term["adapter_id"]: state.runtime.adapters._get(term["adapter_id"])
                    for term in condition["adapters"]}
        return {}
    entries = {side: _adapter_entries(c) for side, c in conditions.items()}
    retained = sum((store.summary() or {}).get("total_bytes", 0) for store in (state.store, state.experiment_store))
    budget = state.max_trace_bytes - retained - state.reference.total_bytes

    # The edited condition runs last: its donor vectors must already exist.
    order = ("b", "a") if edit and edit["target_condition"] == "a" else ("a", "b")
    shared, runs, experiment, points, extra = SharedPrompt(data.get("prompt")), {}, None, None, []
    for side in order:
        condition = conditions[side]
        with shared.condition(state, condition, new_tokens) as (runtime, ids, mask):
            if points is None:
                _, depth, width, _ = shared.geometry
                points = [(layer, role) for layer in shared.layers(layers) for role in targets]
                if edit:
                    require(edit["layer"] < depth, f"intervention layer must be below {depth}")
                    shared.position(edit["token_position"])
                    require(edit.get("feature_index", 0) < width, f"feature_index must be below {width}")
                    extra = [p for p in [(edit["layer"], edit["site"])] if p not in points]
                needed = 2 * (len(points) + len(extra)) * len(shared.ids) * width * 4
                require(needed <= budget, f"Comparison needs {needed} activation bytes but {max(0, budget)} remain; "
                        "choose fewer layers or sites, shorten the prompt, or clear retained captures")
            runs[side] = _forward(runtime, condition, ids, mask, points=points + extra, new_tokens=new_tokens)
            if edit and side == edit["target_condition"]:
                key, position = (edit["layer"], edit["site"]), edit["token_position"]
                donor = runs["b" if side == "a" else "a"]["hidden"][key][position]
                own = runs[side]["hidden"][key][position]
                null = {**edit, "operation": "patch_from_other", "alpha": 1.0}
                null.pop("feature_index", None)
                null_run = _forward(runtime, condition, ids, mask, edits=[(null, own)])
                experiment = _forward(runtime, condition, ids, mask, new_tokens=new_tokens, edits=[(edit, donor)])
                restored = _forward(runtime, condition, ids, mask)
                experiment["controls"] = {
                    "null_edit_max_abs_logit_delta": float((null_run["logits"] - runs[side]["logits"]).abs().max()),
                    "restored_max_abs_logit_delta": float((restored["logits"] - runs[side]["logits"]).abs().max())}
            del ids, mask

    tokenizer, label = shared.tokenizer, shared.label
    for side, run in runs.items():
        conditions[side]["generated_text"] = tokenizer.decode(run["generated"], skip_special_tokens=True)
        conditions[side]["generated_token_ids"] = run["generated"]
    a, b = runs["a"], runs["b"]
    answer = {"compare_id": secrets.token_hex(16), "prompt": data["prompt"],
              "tokens": shared.tokens(),
              "condition_a": conditions["a"], "condition_b": conditions["b"],
              "layers": sorted({p[0] for p in points}), "sites": targets,
              "layer_diffs": [layer_diff(*point, a["hidden"][point], b["hidden"][point]) for point in points],
              "logit_shift": logit_shift(a["logits"], b["logits"], label),
              "controls": shared.controls()}
    if shared.vram is not None:
        answer["vram_bytes"] = shared.vram
    if experiment is not None:
        side = edit["target_condition"]
        other = logit_shift(experiment["logits"], runs["b" if side == "a" else "a"]["logits"], label)
        answer["intervention_result"] = {**edit, "edit_l2": experiment["edit_l2"],
            "logit_shift": logit_shift(runs[side]["logits"], experiment["logits"], label),
            "shift_to_other_condition": {k: v for k, v in other.items() if type(v) is float},
            "generated_text": tokenizer.decode(experiment["generated"], skip_special_tokens=True),
            "generated_token_ids": experiment["generated"], "controls": experiment["controls"],
            "note": "a = the target condition before the edit, b = after it. One token position is edited, during the prompt forward only."}
    state.comparison = {"compare_id": answer["compare_id"], "a": {p: a["hidden"][p] for p in points},
                        "b": {p: b["hidden"][p] for p in points},
                        "logits": {side: run["logits"] for side, run in runs.items()},
                        "conditions": conditions, "adapters": entries,
                        "depth": shared.geometry[1], "label": label}
    return answer


def compare_detail(state, compare_id, layer, site, position=None, offset=0, limit=256):
    """One page of exact feature values in feature order."""
    current = state.comparison
    require(current is not None and type(compare_id) is str and compare_id == current["compare_id"],
            "Comparison is stale; run the comparison again")
    key = (_index(layer, "layer"), _site(site))
    require(key in current["a"], "That layer and site were not part of this comparison")
    a, b = current["a"][key], current["b"][key]
    position = a.shape[0] - 1 if position is None else _index(position, "position")
    require(position < a.shape[0], f"position must be below {a.shape[0]}")
    require(_index(offset, "offset") <= a.shape[1] and type(limit) is int and 1 <= limit <= MAX_PAGE,
            f"offset must be within the vector and limit 1 to {MAX_PAGE}")
    a, b = a[position].double(), b[position].double()
    rows = zip(range(offset, a.numel()), a[offset:offset + limit].tolist(), b[offset:offset + limit].tolist())
    return {"compare_id": compare_id, "layer": key[0], "site": key[1], "position": position, "total": a.numel(),
            "offset": offset, "limit": limit, "stats": vector_stats(a, b),
            "features": [{"index": i, "a_val": x, "b_val": y, "delta": y - x, "abs_delta": abs(y - x)} for i, x, y in rows]}
