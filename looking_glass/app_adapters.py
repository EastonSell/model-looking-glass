"""LoRA adapters as scoped forward hooks: base weights are never modified.

Only ``adapter_config.json`` and ``adapter_model.safetensors`` are read; pickle
weights and adapter code are never loaded.  Hooks exist only inside
``AdapterManager.applied``.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import weakref

import torch

from .qwen_trace import count_forward_hooks, decoder_layout

MAX_ADAPTERS = 8
MAX_RECIPE_TERMS = MAX_ADAPTERS
MAX_ADAPTER_BYTES = 2 * 1024**3
MAX_RANK = 1024
_KEY = re.compile(r"^(?P<module>.+)\.lora_(?P<side>[AB])(?:\.[A-Za-z0-9_-]+)?\.weight$")
_LAYER = re.compile(r"(?:^|\.)(?:layers|h)\.(?P<layer>\d+)\.(?P<rest>(?:self_attn|attn|mlp)\..+)$")
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def validate_scale(scale):
    if type(scale) not in (int, float) or not math.isfinite(scale) or abs(scale) > 100:
        raise ValueError("adapter scale must be a finite number between -100 and 100")
    return float(scale)


def validate_rank_slice(value):
    if (type(value) not in (list, tuple) or len(value) != 2 or any(type(x) is not int for x in value)
            or not 0 <= value[0] < value[1]):
        raise ValueError("rank_slice must be [start, end] with 0 <= start < end")
    return tuple(value)


def validate_recipe(terms, *, min_terms=1):
    """Validate and normalize a multi-adapter recipe ``[(adapter_id, scale[, rank_slice]), ...]`` or list of dicts."""
    if type(terms) not in (list, tuple) or not (min_terms <= len(terms) <= MAX_RECIPE_TERMS):
        raise ValueError(f"adapter recipe must contain {min_terms} to {MAX_RECIPE_TERMS} terms")
    normalized = []
    for item in terms:
        if type(item) is dict:
            if set(item) - {"adapter_id", "scale", "rank_slice"}:
                raise ValueError("unknown option in adapter recipe term")
            adapter_id = item.get("adapter_id")
            scale = validate_scale(item.get("scale", 1.0))
            raw_slice = item.get("rank_slice")
        elif type(item) in (list, tuple) and len(item) in (2, 3):
            adapter_id = item[0]
            scale = validate_scale(item[1])
            raw_slice = item[2] if len(item) == 3 else None
        else:
            raise ValueError("each recipe term must be (adapter_id, scale[, rank_slice]) or {adapter_id, scale, ...}")
        if type(adapter_id) is not str or not adapter_id:
            raise ValueError("each recipe term needs a nonempty adapter_id string")
        scale = 0.0 if scale == 0.0 else scale
        rslice = None if raw_slice is None else list(validate_rank_slice(raw_slice))
        normalized.append({"adapter_id": adapter_id, "scale": scale, "rank_slice": rslice})
    return normalized


def low_rank_svd(a, b, multiplier):
    """Float64 SVD (U, S, Vh) of multiplier * B @ A without forming that matrix.

    QR of both factors leaves an r x r core, so the cost is O(r^2 d).
    """
    q_b, r_b = torch.linalg.qr(b.to("cpu", torch.float64))
    q_a, r_a = torch.linalg.qr(a.to("cpu", torch.float64).T)
    u, s, vh = torch.linalg.svd(multiplier * (r_b @ r_a.T), full_matrices=False)
    return q_b @ u, s, vh @ q_a.T


def _hash_pairs(pairs):
    """Deterministic SHA-256 over sorted LoRA target paths, shapes, multipliers and float32 A/B tensors."""
    digest = hashlib.sha256(b"model-looking-glass-lora-weights-v1")
    for path in sorted(pairs):
        a, b, multiplier = pairs[path]
        digest.update(json.dumps([path, list(a.shape), list(b.shape)]).encode("utf-8"))
        digest.update(struct.pack("!d", float(multiplier)))
        digest.update(a.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes())
        digest.update(b.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes())
    return digest.hexdigest()


def read_adapter_config(path):
    from .app_runtime import _json
    config = _json(Path(path) / "adapter_config.json")
    if config.get("peft_type") != "LORA":
        raise ValueError("only PEFT LoRA adapters are supported")
    if config.get("use_dora") or config.get("bias", "none") != "none":
        raise ValueError("DoRA and bias-training adapters are unsupported")
    for key in ("modules_to_save", "layer_replication", "trainable_token_indices", "auto_mapping"):
        # PEFT writes auto_mapping metadata for custom wrappers; only weight-bearing extras matter.
        if key != "auto_mapping" and config.get(key):
            raise ValueError(f"adapters using {key} are unsupported")
    if type(config.get("r")) is not int or not 1 <= config["r"] <= MAX_RANK:
        raise ValueError("adapter rank r must be a positive bounded integer")
    if type(config.get("lora_alpha")) not in (int, float) or not math.isfinite(config["lora_alpha"]):
        raise ValueError("adapter lora_alpha must be finite")
    return config


def _pattern(patterns, module, default):
    """PEFT semantics: a pattern matches the whole module path or a dotted suffix."""
    for key, value in (patterns or {}).items():
        try:
            if re.match(rf"(.*\.)?({key})$", module):
                return value
        except re.error as error:
            raise ValueError("invalid adapter rank/alpha pattern") from error
    return default


def _module_shape(module):
    """(in_features, out_features) for Linear and GPT-2's transposed Conv1D."""
    weight = getattr(module, "weight", None)
    if type(module) is torch.nn.Linear:
        return module.in_features, module.out_features
    if type(module).__name__ == "Conv1D" and type(weight) is torch.nn.Parameter and weight.ndim == 2:
        return weight.shape[0], weight.shape[1]
    raise ValueError("LoRA targets must be standard linear modules")


def resolve_target(names, layout, raw):
    """Map v4/v5 and PEFT-prefixed paths to the module path in this model."""
    stripped = raw.removeprefix("base_model.model.").removeprefix("base_model.")
    for candidate in (stripped, "model." + stripped):
        if candidate in names:
            return candidate
    match = _LAYER.search(stripped)
    if match and "visual" not in stripped:
        candidate = f"{layout.prefix}.{int(match['layer'])}.{match['rest']}"
        if candidate in names:
            return candidate
    raise ValueError(f"adapter target {stripped[:160]} does not exist in the loaded base model")


@dataclass
class _Adapter:
    record: dict
    pairs: dict = field(repr=False)     # module path -> (A, B, multiplier)
    model: object = field(repr=False)   # weakref to the base it was validated against
    sliced: tuple = field(default=None, repr=False)  # latest (rank_slice, CPU factors)


class AdapterManager:
    """Adapters for one loaded base model.  The owner serializes all calls."""

    def __init__(self):
        self._adapters = {}
        self.active_id = None
        self.active_scale = 1.0
        self.active_rank_slice = None

    def __len__(self):
        return len(self._adapters)

    def _get(self, adapter_id):
        if type(adapter_id) is not str or adapter_id not in self._adapters:
            raise ValueError("unknown adapter_id; load the adapter first")
        return self._adapters[adapter_id]

    def load(self, model, family, path, *, device, adapter_id=None, label=None, scale=1.0,
             repo_id=None, subfolder=None):
        from safetensors.torch import load_file
        from .app_runtime import _weight_header
        scale = validate_scale(scale)
        if len(self._adapters) >= MAX_ADAPTERS:
            raise ValueError(f"at most {MAX_ADAPTERS} adapters can stay loaded; unload one first")
        root = Path(path).expanduser().resolve(strict=True)
        config = read_adapter_config(root)
        weights = root / "adapter_model.safetensors"
        if not weights.is_file():
            raise ValueError("adapter_model.safetensors is missing; pickle adapter weights are not loaded")
        if weights.stat().st_size > MAX_ADAPTER_BYTES:
            raise ValueError("adapter weights exceed the adapter byte limit")
        _weight_header(weights)
        if adapter_id is None:
            stem = re.sub(r"[^A-Za-z0-9._-]+", "-", subfolder or (repo_id or root.name).split("/")[-1]).strip("-._")[:56] or "adapter"
            adapter_id, number = stem, 2
            while adapter_id in self._adapters:
                adapter_id, number = f"{stem}-{number}", number + 1
        if type(adapter_id) is not str or not _ID.match(adapter_id):
            raise ValueError("adapter_id must be 1 to 64 letters, digits, dots, dashes or underscores")
        if adapter_id in self._adapters:
            raise ValueError("adapter_id is already loaded; unload it first or choose another")
        layout = decoder_layout(model, family)
        names = dict(model.named_modules())
        halves = {}
        tensors = load_file(str(weights), device="cpu")
        for key, value in tensors.items():
            match = _KEY.match(key)
            if match is None:
                raise ValueError(f"unsupported adapter tensor {key[:160]}; only linear LoRA A/B weights are loaded")
            if not value.is_floating_point() or value.ndim != 2 or not bool(torch.isfinite(value).all()):
                raise ValueError("adapter tensors must be finite floating-point matrices")
            target = resolve_target(names, layout, match["module"])
            slot = halves.setdefault(target, {})
            if match["side"] in slot:
                raise ValueError("adapter maps two tensors to the same module")
            slot[match["side"]] = value
        if not halves:
            raise ValueError("adapter contains no LoRA tensors")
        pairs, total, ranks = {}, 0, set()
        for target, slot in halves.items():
            if set(slot) != {"A", "B"}:
                raise ValueError(f"adapter target {target} is missing its A or B matrix")
            a, b = slot["A"], slot["B"]
            inputs, outputs = _module_shape(names[target])
            rank = a.shape[0]
            if tuple(a.shape) != (rank, inputs) or tuple(b.shape) != (outputs, rank):
                raise ValueError(f"adapter shape does not match base module {target}; check the base model")
            expected = _pattern(config.get("rank_pattern"), target, config["r"])
            if rank != expected:
                raise ValueError("adapter tensor rank differs from adapter_config.json")
            alpha = _pattern(config.get("alpha_pattern"), target, config["lora_alpha"])
            if type(alpha) not in (int, float) or not math.isfinite(alpha):
                raise ValueError("adapter alpha must be finite")
            multiplier = alpha / (math.sqrt(rank) if config.get("use_rslora") else rank)
            pairs[target] = (a.to(device, torch.float32), b.to(device, torch.float32), multiplier)
            total += (a.numel() + b.numel()) * 4
            ranks.add(rank)
        weights_hash = _hash_pairs(pairs)
        record = {"adapter_id": adapter_id, "label": (label or adapter_id)[:160], "path": str(root),
                  "repo_id": repo_id, "subfolder": subfolder, "rank": max(ranks), "alpha": config["lora_alpha"],
                  "target_modules": sorted({name.rsplit(".", 1)[-1] for name in pairs}),
                  "target_count": len(pairs), "base_model_name_or_path": config.get("base_model_name_or_path"),
                  "scale": scale, "param_bytes": total,
                  "weights_hash": weights_hash,
                  "vram_bytes": total if torch.device(device).type == "cuda" else 0}
        self._adapters[adapter_id] = _Adapter(record, pairs, weakref.ref(model))
        return self.record(adapter_id)

    def weights_hash(self, adapter_id):
        """Stable SHA-256 of the loaded adapter's target paths, multipliers and A/B tensors."""
        return self._get(adapter_id).record["weights_hash"]

    def live_weights_hash(self, adapter_id):
        """Recompute the SHA-256 directly from live A/B tensors to detect in-place mutation."""
        return _hash_pairs(self._get(adapter_id).pairs)

    def check_frozen(self, adapter_id):
        """Ensure loaded LoRA A/B tensors do not require gradients."""
        for path, (a, b, _multiplier) in self._get(adapter_id).pairs.items():
            if a.requires_grad or b.requires_grad:
                raise ValueError(f"adapter tensors for {path} must not require gradients")

    def check_recipe(self, model, terms, *, min_terms=1):
        """Validate a multi-adapter recipe against loaded adapters on ``model``."""
        normalized = validate_recipe(terms, min_terms=min_terms)
        for term in normalized:
            entry = self._get(term["adapter_id"])
            if model is not None and entry.model() is not model:
                raise ValueError("adapter belongs to another loaded base model")
            self.check_frozen(term["adapter_id"])
            if term["rank_slice"] is not None:
                self.check_slice(term["adapter_id"], term["rank_slice"])
        return normalized

    def recipe_weights_hash(self, terms, *, min_terms=1):
        """Order-invariant SHA-256 binding a multi-adapter recipe's IDs, weights hashes, scales, and rank slices."""
        normalized = validate_recipe(terms, min_terms=min_terms)
        digest = hashlib.sha256(b"model-looking-glass-lora-recipe-v1")
        payload = []
        for term in normalized:
            w_hash = self.weights_hash(term["adapter_id"])
            scale_hex = struct.pack("!d", term["scale"]).hex()
            payload.append([term["adapter_id"], w_hash, scale_hex, term["rank_slice"]])
        payload.sort(key=lambda item: (item[1], item[0], item[3] or [], item[2]))
        digest.update(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        return digest.hexdigest()

    def recipe_slice_bytes(self, terms):
        """Total device bytes added while rank slices in ``terms`` are installed."""
        normalized = validate_recipe(terms, min_terms=1)
        return sum(self.slice_bytes(term["adapter_id"], tuple(term["rank_slice"]))
                   for term in normalized if term["rank_slice"] is not None)

    def record(self, adapter_id):
        return {**self._get(adapter_id).record, "active": adapter_id == self.active_id}

    def activate(self, adapter_id, scale=1.0, rank_slice=None):
        if adapter_id is None:
            if rank_slice is not None:
                raise ValueError("rank_slice requires an active adapter_id")
            self.active_id, self.active_scale, self.active_rank_slice = None, 1.0, None
            return self.state()
        entry, scale = self._get(adapter_id), validate_scale(scale)
        checked_slice = None if rank_slice is None else self.check_slice(adapter_id, rank_slice)
        entry.record["scale"] = scale
        self.active_id, self.active_scale, self.active_rank_slice = adapter_id, scale, checked_slice
        return self.state()

    def unload(self, adapter_id):
        entry = self._get(adapter_id)
        cuda = entry.record["vram_bytes"] > 0
        del self._adapters[adapter_id]
        if self.active_id == adapter_id:
            self.active_id, self.active_scale, self.active_rank_slice = None, 1.0, None
        entry.pairs.clear()
        entry.sliced = None
        if cuda:
            torch.cuda.empty_cache()

    def clear(self):
        for adapter_id in list(self._adapters):
            self.unload(adapter_id)

    def state(self):
        return {"active_adapter_id": self.active_id, "active_scale": self.active_scale,
                "active_rank_slice": None if self.active_rank_slice is None else list(self.active_rank_slice),
                "adapters": [self.record(name) for name in self._adapters]}

    def move(self, device):
        """Follow the base model when it is parked on or restored from the CPU."""
        for entry in self._adapters.values():
            entry.pairs = {k: (a.to(device), b.to(device), m) for k, (a, b, m) in entry.pairs.items()}
            entry.record["vram_bytes"] = entry.record["param_bytes"] if torch.device(device).type == "cuda" else 0

    def check_slice(self, adapter_id, rank_slice):
        """Validated bounds, limited by the adapter's largest module rank."""
        rank_slice = validate_rank_slice(rank_slice)
        rank = max(min(a.shape[0], a.shape[1], b.shape[0]) for a, b, _ in self._get(adapter_id).pairs.values())
        if rank_slice[1] > rank:
            raise ValueError(f"rank_slice end must be at most {rank} for this adapter")
        return rank_slice

    def slice_bytes(self, adapter_id, rank_slice):
        """Device bytes that ``applied`` adds while a rank slice is installed."""
        return sum((rank_slice[1] - rank_slice[0]) * (a.shape[1] + b.shape[0]) * 4
                   for a, b, _ in self._get(adapter_id).pairs.values())

    def _sliced_pairs(self, entry, rank_slice):
        """Float32 CPU factors of singular directions [start, end) of every module.

        Tied singular values leave the choice of direction inside the tie arbitrary.
        """
        if entry.sliced is None or entry.sliced[0] != rank_slice:
            part, pairs = slice(*rank_slice), {}
            for path, pair in entry.pairs.items():
                u, s, vh = low_rank_svd(*pair)
                pairs[path] = (vh[part].float(), (u[:, part] * s[part]).float(), 1.0)
            entry.sliced = (rank_slice, pairs)
        return entry.sliced[1]

    @contextmanager
    def applied_many(self, model, terms):
        """Compose one or more loaded adapters simultaneously on ``model`` without mutating weights.

        Terms sharing the same ``(weights_hash, rank_slice)`` (including duplicate
        ``(adapter_id, rank_slice)`` entries and identical-weight twins) are merged via
        ``math.fsum`` before installing hooks, treating net scales with
        ``|sum(scales)| <= 1e-15 * sum(|scales|)`` as exact zero so cancelling recipes
        such as ``A + B - A - B`` or ``0.1*A + 0.2*A - 0.3*A`` leave 0 residual.
        Remaining updates targeting the same linear module are summed in float32 inside
        one hook per module before casting once to the module's output dtype.
        All hooks are always removed on normal or error exit.
        """
        normalized = self.check_recipe(model, terms, min_terms=1)
        merged_groups = {}
        for term in normalized:
            scale = term["scale"]
            if not scale:
                continue
            entry = self._get(term["adapter_id"])
            rslice = None if term["rank_slice"] is None else tuple(term["rank_slice"])
            key = (entry.record["weights_hash"], rslice)
            group = merged_groups.get(key)
            if group is None:
                merged_groups[key] = [entry, rslice, [scale]]
            else:
                group[2].append(scale)

        by_module = {}
        for key in sorted(merged_groups, key=lambda k: (k[0], k[1] or ())):
            entry, rslice, scales = merged_groups[key]
            net_scale = math.fsum(scales)
            abs_sum = math.fsum(abs(s) for s in scales)
            if abs(net_scale) <= 1e-15 * abs_sum or net_scale == 0.0:
                continue
            pairs = entry.pairs if rslice is None else self._sliced_pairs(entry, rslice)
            for path, (a, b, multiplier) in pairs.items():
                device = entry.pairs[path][0].device
                with torch.inference_mode(False):
                    a_dev = a.detach().to(device)
                    b_dev = b.detach().to(device)
                    if a_dev.is_inference():
                        a_dev = a_dev.clone()
                    if b_dev.is_inference():
                        b_dev = b_dev.clone()
                by_module.setdefault(path, []).append((a_dev, b_dev, multiplier * net_scale))

        before, handles = count_forward_hooks(model), []

        def combined_hook(module_terms):
            def add_delta(_module, inputs, output):
                x = inputs[0].to(torch.float32)
                total = None
                for a, b, multiplier in module_terms:
                    delta = ((x @ a.T) @ b.T) * multiplier
                    total = delta if total is None else total + delta
                return output + total.to(output.dtype)
            return add_delta

        try:
            for path in sorted(by_module):
                handles.append(model.get_submodule(path).register_forward_hook(combined_hook(by_module[path])))
            yield
        finally:
            for handle in reversed(handles):
                handle.remove()
            if count_forward_hooks(model) != before:
                raise RuntimeError("adapter hook cleanup failed; restart the local app")

    @contextmanager
    def applied(self, model, adapter_id, scale=1.0, rank_slice=None):
        """Install one adapter (or a multi-adapter recipe) for the body; always remove hooks.

        ``adapter_id`` may be ``None`` (no-op), a single loaded adapter ID string, or a
        sequence of ``(adapter_id, scale[, rank_slice])`` / ``{adapter_id, scale, rank_slice}``
        terms to compose simultaneously on ``model``.
        """
        if adapter_id is None:
            yield
            return
        if isinstance(adapter_id, (list, tuple)):
            if scale != 1.0 or rank_slice is not None:
                raise ValueError("pass per-adapter scale and rank_slice inside the recipe terms")
            with self.applied_many(model, adapter_id):
                yield
            return
        if type(adapter_id) is not str:
            raise ValueError("unknown adapter_id; load the adapter first")
        with self.applied_many(model, [{"adapter_id": adapter_id, "scale": scale, "rank_slice": rank_slice}]):
            yield
