"""Local-only CPU/CUDA inference through the existing trace adapters.

No downloads, executable checkpoint code, pickle weights, training, weight edits,
or hidden capture thinning. The app owns one model exclusively while it runs.
"""
from dataclasses import dataclass
from contextlib import contextmanager
from pathlib import Path
import copy
import io
import json
import math
import struct
import threading
import uuid

import torch

from .qwen_trace import QWEN_FAMILIES, QWEN_VL_FAMILIES, text_config


TOKEN_LABEL_CHARACTERS = 512
TOKEN_LABEL_BYTES = 256 * 1024


def _token_labels(tokenizer, steps):
    """Snapshot display labels only; coordinates and tensors remain authoritative."""
    identifiers = sorted({token for step in steps
        for key in ("input_token_ids", "decoder_token_ids") for token in (step.get(key) or [])})
    labels, unavailable, truncated, omitted = {}, 0, 0, 0
    used = 2  # UTF-8 JSON object braces; compact separators below.
    for identifier in identifiers:
        if tokenizer is None:
            unavailable += 1
            continue
        try:
            piece = tokenizer.convert_ids_to_tokens(identifier)
            text = tokenizer.decode([identifier], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            if type(piece) is not str or type(text) is not str:
                raise ValueError("tokenizer label must be text")
            clipped = len(piece) > TOKEN_LABEL_CHARACTERS or len(text) > TOKEN_LABEL_CHARACTERS
            item = {"piece": piece[:TOKEN_LABEL_CHARACTERS], "text": text[:TOKEN_LABEL_CHARACTERS], "truncated": clipped}
            key = str(identifier)
            encoded = json.dumps(key, ensure_ascii=False).encode("utf-8") + b":" + json.dumps(
                item, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        except Exception as error:
            # Display lookup failures are recoverable, resource exhaustion is not.
            if isinstance(error, (MemoryError, torch.OutOfMemoryError)) or (
                    isinstance(error, RuntimeError) and "out of memory" in str(error).lower()):
                raise
            unavailable += 1
            continue
        size = len(encoded) + bool(labels)
        if used + size > TOKEN_LABEL_BYTES:
            omitted += 1
            continue
        labels[key] = item
        used += size
        truncated += int(clipped)
    return labels, {"unique_input_ids": len(identifiers), "labeled_ids": len(labels),
        "omitted_ids": omitted, "unavailable_ids": unavailable, "truncated_ids": truncated,
        "max_label_characters": TOKEN_LABEL_CHARACTERS, "max_serialized_bytes": TOKEN_LABEL_BYTES,
        "serialized_bytes": used, "serialization": "UTF-8 JSON mapping, ensure_ascii=False, compact separators",
        "scope": "Display labels for exact retained input/decoder IDs only, not selected output tokens unless subsequently input. Individual decoded pieces may not concatenate into decoded text.",
        "reason": "Display-only character/UTF-8 byte caps or unavailable tokenizer labels; exact IDs and tensors are unchanged."}


FAMILIES = {
    "llama": {"architecture": "LlamaForCausalLM", "config": "LlamaConfig", "task": "text-generation", "targets": ("attention", "mlp", "block")},
    "gpt2": {"architecture": "GPT2LMHeadModel", "config": "GPT2Config", "task": "text-generation", "targets": ("attn", "mlp", "block")},
    "distilbert": {"architecture": "DistilBertForMaskedLM", "config": "DistilBertConfig", "task": "fill-mask", "targets": ("attention", "ffn", "block")},
    "t5": {"architecture": "T5ForConditionalGeneration", "config": "T5Config", "task": "text-to-text", "targets": ("self_attention", "feed_forward", "block")},
    "qwen2": {"architecture": "Qwen2ForCausalLM", "config": "Qwen2Config", "task": "text-generation", "targets": ("attention", "mlp", "block")},
    "qwen3": {"architecture": "Qwen3ForCausalLM", "config": "Qwen3Config", "task": "text-generation", "targets": ("attention", "mlp", "block")},
    "qwen2_5_vl": {"architecture": "Qwen2_5_VLForConditionalGeneration", "config": "Qwen2_5_VLConfig", "task": "text-generation", "targets": ("attention", "mlp", "block")},
    "qwen3_vl": {"architecture": "Qwen3VLForConditionalGeneration", "config": "Qwen3VLConfig", "task": "text-generation", "targets": ("attention", "mlp", "block")},
    "vit": {"architecture": "ViTForImageClassification", "config": "ViTConfig", "task": "image-classification", "targets": ("attention", "intermediate", "block")},
}
DEFAULTS = {"targets": "auto", "layers": None, "max_new_tokens": 8,
            "max_input_tokens": 256, "max_events": 100_000,
            "max_trace_bytes": 128 * 1024 * 1024,
            "max_tensor_bytes": 64 * 1024 * 1024,
            "max_logits_bytes": 128 * 1024 * 1024}


CAUSAL_FAMILIES = ("gpt2", "llama") + QWEN_FAMILIES
CUDA_FAMILIES = ("gpt2", "t5", "distilbert", "vit", "llama") + QWEN_FAMILIES
CAPTURE_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
DEFAULT_VRAM_BYTES = 2 * 1024**3


def _load_dtype(device, mode, family=None, requested=None):
    if requested not in (None, "auto"):
        if type(requested) is not str or requested not in CAPTURE_DTYPES:
            raise ValueError("dtype must be auto, float32, bfloat16 or float16")
        if mode == "capture" and family not in QWEN_FAMILIES and requested != "float32":
            raise ValueError("reduced-precision capture is available for Qwen models only")
        return CAPTURE_DTYPES[requested]
    # Qwen research checkpoints are 1.7B-3B; native half precision fits 16 GB GPUs.
    if device.type != "cuda" or (mode != "chat" and family not in QWEN_FAMILIES):
        return torch.float32
    # Check native support on the selected device, excluding slow BF16 emulation.
    with torch.cuda.device(device):
        native_bf16 = torch.cuda.get_device_capability(device)[0] >= 8
        if native_bf16:
            try:
                native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
            except TypeError:  # older PyTorch lacking the keyword
                native_bf16 = torch.cuda.is_bf16_supported()
    return torch.bfloat16 if native_bf16 else torch.float16


def _automatic_vram_allowance(device, ceiling):
    snapshot = _cuda_snapshot(device)
    reserve = max(256 * 1024**2, math.ceil(snapshot["total_bytes"] * 0.10))
    allowance = min(ceiling, snapshot["free_bytes"] + snapshot["reserved_bytes"] - reserve)
    if allowance <= 0:
        raise ValueError("CUDA has insufficient free memory after safety headroom")
    return allowance


class CudaStateError(RuntimeError):
    """CUDA state/cleanup cannot be represented as a ready owner."""


def _cuda_snapshot(device):
    try:
        free, total = torch.cuda.mem_get_info(device)
        allocated = torch.cuda.memory_allocated(device)
        reserved = torch.cuda.memory_reserved(device)
    except Exception as error:
        raise CudaStateError("CUDA memory telemetry failed; restart the local app") from error
    if (any(type(x) is not int or x < 0 for x in (free, total, allocated, reserved))
            or total <= 0 or free > total or allocated > reserved or reserved > total):
        raise CudaStateError("CUDA memory telemetry is inconsistent; restart the local app")
    return {"free_bytes": free, "total_bytes": total,
            "allocated_bytes": allocated, "reserved_bytes": reserved}


def _cuda_admit(device, incremental_bytes, limit_bytes):
    snapshot = _cuda_snapshot(device)
    reserve = max(256 * 1024**2, math.ceil(snapshot["total_bytes"] * 0.10))
    reusable_cache = snapshot["reserved_bytes"] - snapshot["allocated_bytes"]
    if (snapshot["allocated_bytes"] + incremental_bytes > limit_bytes
            or snapshot["free_bytes"] + reusable_cache < incremental_bytes + reserve):
        raise ValueError("CUDA workload estimate exceeds the configured allocator allowance or available VRAM/headroom; reduce model/input/output/capture size or explicitly raise the allowance")
    return {**snapshot, "estimated_incremental_bytes": incremental_bytes,
            "headroom_bytes": reserve, "potentially_reusable_allocator_cache_bytes": reusable_cache,
            "note": "Sequential telemetry and visible-tensor estimates; cached blocks may be reusable but fragmentation can still cause OOM. Not a bound on all kernel/driver/library allocations."}


@contextmanager
def _cuda_operation(device, limit_bytes):
    """Scoped caching-allocator ceiling for the app's exclusive CUDA owner.

    Restores the previous ceiling, never loosens a stricter previous setting.
    Other same-process CUDA work must not run concurrently with this app owner.
    """
    getter = getattr(torch.cuda, "get_per_process_memory_fraction", None)
    setter = getattr(torch.cuda, "set_per_process_memory_fraction", None)
    if not callable(getter) or not callable(setter):
        raise ValueError("this CUDA app requires PyTorch allocator fraction get/set APIs")
    before = _cuda_snapshot(device)
    try:
        previous = getter(device)
        allocator_total = torch.cuda.get_device_properties(device).total_memory
    except Exception as error:
        raise CudaStateError("cannot read CUDA allocator policy; restart the local app") from error
    if type(previous) not in (int, float) or not math.isfinite(previous) or not 0 <= previous <= 1:
        raise CudaStateError("invalid CUDA allocator policy; restart the local app")
    if type(allocator_total) is not int or allocator_total <= 0:
        raise CudaStateError("invalid CUDA allocator device capacity; restart the local app")
    effective = min(previous, limit_bytes / allocator_total)
    effective_bytes = min(limit_bytes, int(effective * allocator_total))
    if before["reserved_bytes"] > effective_bytes:
        raise ValueError("existing CUDA reservation exceeds the requested or previously stricter allocator ceiling")
    report = {"device": str(device), "requested_limit_bytes": limit_bytes,
              "previous_allocator_fraction": previous, "effective_allocator_fraction": effective,
              "effective_limit_bytes": effective_bytes, "allocator_total_bytes": allocator_total, "before": before,
              "scope": "PyTorch caching allocator only; excludes driver/library allocations and other processes. Peaks include resident model and existing allocator memory."}
    attempted = False
    primary = None
    try:
        attempted = True
        try:
            setter(effective, device)
            torch.cuda.reset_peak_memory_stats(device)
        except BaseException as error:
            raise CudaStateError("CUDA allocator setup failed; restart the local app") from error
        yield report
        try:
            torch.cuda.synchronize(device)
            report["after"] = _cuda_snapshot(device)
            report["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(device))
            report["peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved(device))
        except BaseException as error:
            raise CudaStateError("CUDA completion or peak telemetry failed; restart the local app") from error
        if (report["after"]["reserved_bytes"] > effective_bytes
                or report["peak_reserved_bytes"] > effective_bytes):
            raise CudaStateError("observed CUDA allocator reservation exceeded its allowance; restart the local app")
        report["synchronized"] = True
    except BaseException as error:
        primary = error
        raise
    finally:
        if attempted:
            try:
                setter(previous, device)
            except BaseException as error:
                failure = CudaStateError("CUDA allocator policy restoration failed; restart the local app")
                if primary is not None and hasattr(failure, "add_note"):
                    failure.add_note(f"Original failure: {type(primary).__name__}")
                raise failure from error


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _json(path, limit=1024 * 1024):
    if not path.is_file() or path.stat().st_size > limit:
        raise ValueError(f"missing or oversized local {path.name}")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"oversized local {path.name}")
    value = json.loads(data, object_pairs_hook=_unique)
    if type(value) is not dict:
        raise ValueError(f"{path.name} must contain an object")
    return value


def _positive(value, name, maximum=None):
    if type(value) is not int or value <= 0 or (maximum is not None and value > maximum):
        raise ValueError(f"{name} must be a positive integer" + (f" <= {maximum}" if maximum else ""))
    return value


def _safe_weight_name(name):
    if (type(name) is not str or not name.endswith(".safetensors")
            or Path(name).name != name or "/" in name or "\\" in name or ":" in name):
        raise ValueError("weight shards must be local safetensors filenames, without traversal")
    return name


def _weight_header(path):
    """Bounded, non-executing shape inspection; safetensors validates again on load."""
    sizes = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8,
             "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
    size = path.stat().st_size
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError("invalid safetensors header")
        length = struct.unpack("<Q", prefix)[0]
        if not 2 <= length <= 16 * 1024 * 1024 or length + 8 > size:
            raise ValueError("invalid or oversized safetensors header")
        header = json.loads(stream.read(length), object_pairs_hook=_unique)
    if type(header) is not dict:
        raise ValueError("invalid safetensors metadata")
    estimate, names = 0, set()
    for name, item in header.items():
        if name == "__metadata__":
            continue
        if type(item) is not dict or set(item) != {"dtype", "shape", "data_offsets"}:
            raise ValueError("invalid safetensors tensor metadata")
        shape, offsets, dtype = item["shape"], item["data_offsets"], item["dtype"]
        if (type(dtype) is not str or dtype not in sizes or type(shape) is not list or len(shape) > 16
                or any(type(d) is not int or d < 0 for d in shape)
                or type(offsets) is not list or len(offsets) != 2
                or any(type(x) is not int or x < 0 for x in offsets)):
            raise ValueError("unsupported safetensors dtype, shape or offset")
        count = math.prod(shape)
        if offsets[1] - offsets[0] != count * sizes[dtype] or offsets[1] > size - length - 8:
            raise ValueError("safetensors tensor size does not match file")
        estimate += count * max(4, sizes[dtype])
        names.add(name)
    if not names:
        raise ValueError("checkpoint contains no tensors")
    return estimate, names


@dataclass(frozen=True)
class AppCapture:
    """A complete adapter tensor and its original schema plus app coordinates."""
    value: torch.Tensor
    _metadata: dict

    def metadata(self):
        return copy.deepcopy(self._metadata)


def _capture(record, forward, sequence):
    if hasattr(record, "metadata"):
        metadata = record.metadata()
    else:
        metadata = record.event.to_dict()
    metadata = dict(metadata)
    metadata["app_forward_index"] = forward
    metadata["app_sequence"] = sequence
    if hasattr(record, "token_kind"):
        metadata["image_coordinate"] = {name: getattr(record, name) for name in
            ("token_kind", "patch_row", "patch_column", "processed_pixel_box_xyxy")}
    value = record.value
    if value.device.type != "cpu":
        metadata["app_offloaded_from_device"] = str(value.device)
        value = value.to(device="cpu", non_blocking=False)
        metadata["saved_device"] = "cpu"
        metadata["saved_dtype"] = str(value.dtype)
        metadata["saved_shape"] = list(value.shape)
    return AppCapture(value, metadata)


class LocalModelRuntime:
    """Exclusive CPU/CUDA owner; float32 capture and cached chat never overlap."""

    def __init__(self, *, max_model_bytes=None, max_auto_vram_bytes=64 * 1024**3):
        from .app_memory import automatic_model_limit
        self.max_model_bytes = _positive(automatic_model_limit() if max_model_bytes is None else max_model_bytes, "max_model_bytes")
        self.max_auto_vram_bytes = _positive(max_auto_vram_bytes, "max_auto_vram_bytes", 64 * 1024**3)
        self.model = self.tokenizer = self.processor = None
        self._info = None
        self._lock = threading.Lock()
        self._quarantined = False
        self._capture_binding = None
        self._device = torch.device("cpu")
        self._vram_limit = None
        self._active_cuda_limit = None
        from .app_adapters import AdapterManager
        self.adapters = AdapterManager()

    @staticmethod
    def _inspect_files(path):
        if type(path) is not str or not path.strip():
            raise ValueError("select an explicit local checkpoint directory")
        root = Path(path).expanduser().resolve(strict=True)
        if not root.is_dir():
            raise ValueError("checkpoint must be a local directory")
        config = _json(root / "config.json")
        family = config.get("model_type")
        if type(family) is not str or family not in FAMILIES:
            raise ValueError("unsupported architecture; this version supports GPT-2, DistilBERT masked LM, T5, ViT classifier, standard default/static-Llama3 RoPE Llama, Qwen2, Qwen3, Qwen2.5-VL (text) and Qwen3-VL (text) only")
        spec = FAMILIES[family]
        if family == "llama":
            from .llama_trace import validate_llama_config
            validate_llama_config(config)
        if family in QWEN_FAMILIES:
            from .qwen_trace import validate_qwen_config
            validate_qwen_config(config)
        if config.get("auto_map") or config.get("quantization_config"):
            raise ValueError("custom remote code and quantized checkpoints are unsupported")
        architectures = config.get("architectures")
        if architectures is not None and architectures != [spec["architecture"]]:
            raise ValueError(f"checkpoint must declare {spec['architecture']}, not another head")
        # Bound configuration-driven construction before invoking Transformers.
        for name in ("n_layer", "num_hidden_layers", "num_layers", "num_decoder_layers", "n_layers"):
            if name in config:
                _positive(config[name], name, 256)
        for name in ("n_embd", "hidden_size", "d_model", "dim", "intermediate_size", "hidden_dim", "d_ff"):
            if name in config:
                _positive(config[name], name, 262144)
        if "vocab_size" in config:
            _positive(config["vocab_size"], "vocab_size", 2_000_000)
        index = root / "model.safetensors.index.json"
        if index.exists():
            weight_map = _json(index, 16 * 1024 * 1024).get("weight_map")
            if type(weight_map) is not dict or not weight_map:
                raise ValueError("invalid safetensors shard index")
            filenames = sorted({_safe_weight_name(x) for x in weight_map.values()})
        else:
            weight_map = None
            filenames = ["model.safetensors"]
        total, file_bytes, all_names = 0, 0, set()
        for name in filenames:
            file = root / name
            if not file.is_file():
                raise ValueError(f"missing local safetensors weights: {name}; pickle .bin weights are not loaded")
            estimate, names = _weight_header(file)
            if all_names.intersection(names):
                raise ValueError("duplicate tensors across checkpoint shards")
            if weight_map is not None and any(weight_map.get(key) != name for key in names):
                raise ValueError("shard index does not match tensor headers")
            all_names.update(names)
            total += estimate
            file_bytes += file.stat().st_size
        if weight_map is not None and set(weight_map) != all_names:
            raise ValueError("shard index has missing tensors")
        for filename in ("tokenizer_config.json", "preprocessor_config.json"):
            candidate = root / filename
            if candidate.exists() and _json(candidate).get("auto_map"):
                raise ValueError("custom tokenizer or processor code is unsupported")
        return {"path": str(root), "family": family, "architecture": spec["architecture"],
                "task": spec["task"], "targets": list(spec["targets"]),
                "supported_devices": ["cpu", "cuda"] if family in CUDA_FAMILIES else ["cpu"],
                "weight_files": filenames, "checkpoint_file_bytes": file_bytes,
                "estimated_float32_weight_bytes": total,
                "memory_note": "Weight storage estimate only, not peak RAM; activations, logits, loading copies and Python overhead are additional.",
                "config": config}

    @staticmethod
    def _prepare_inputs(inspected):
        """Bound and load local tokenizer/processor once, without model weights."""
        import transformers
        root, family = Path(inspected["path"]), inspected["family"]
        known = {"tokenizer_config.json", "tokenizer.json", "special_tokens_map.json", "added_tokens.json",
                 "vocab.json", "merges.txt", "vocab.txt", "spiece.model", "tokenizer.model",
                 "sentencepiece.bpe.model", "preprocessor_config.json", "chat_template.jinja"}
        tokenizer_config = _json(root / "tokenizer_config.json") if (root / "tokenizer_config.json").exists() else {}
        allowed_classes = {"llama": {"LlamaTokenizer", "LlamaTokenizerFast", "GPT2Tokenizer", "GPT2TokenizerFast"}, "gpt2": {"GPT2Tokenizer", "GPT2TokenizerFast"},
            "distilbert": {"DistilBertTokenizer", "DistilBertTokenizerFast", "BertTokenizer", "BertTokenizerFast"},
            "t5": {"T5Tokenizer", "T5TokenizerFast"}, "vit": set(),
            **{name: {"Qwen2Tokenizer", "Qwen2TokenizerFast"} for name in QWEN_FAMILIES}}
        for metadata in (tokenizer_config, inspected["config"]):
            named_class = metadata.get("tokenizer_class")
            if named_class is not None and (type(named_class) is not str or named_class not in allowed_classes[family] | {"PreTrainedTokenizerFast", "TokenizersBackend"}):
                raise ValueError("input assets name an unsupported tokenizer class for this model family")
        for key, value in tokenizer_config.items():
            if (key.endswith(("_file", "_files")) and value is not None
                    and key not in ("tokenizer_file", "vocab_file", "merges_file", "fast_tokenizer_files")):
                raise ValueError("unsupported tokenizer input file override")
        checked_paths = {}
        for key in ("tokenizer_file", "vocab_file", "merges_file"):
            value = tokenizer_config.get(key)
            if value is not None:
                if type(value) is not str or Path(value).name != value or "/" in value or "\\" in value:
                    raise ValueError("input assets must use bounded files in the selected checkpoint folder")
                known.add(value)
                checked_paths[key] = str(root / value)
        for key, inline_type in (("vocab", dict), ("merges", list)):
            value = tokenizer_config.get(key)
            if value is None:
                continue
            if type(value) is str:
                if Path(value).name != value or "/" in value or "\\" in value:
                    raise ValueError("input assets must use bounded files in the selected checkpoint folder")
                if not (root / value).is_file():
                    raise ValueError("selected tokenizer input asset is missing")
                known.add(value)
                checked_paths[key] = str(root / value)
            elif type(value) is not inline_type:
                raise ValueError("invalid inline tokenizer vocabulary or merges")
        alternatives = tokenizer_config.get("fast_tokenizer_files", [])
        if type(alternatives) is not list or len(alternatives) > 32:
            raise ValueError("invalid bounded fast tokenizer file list")
        for name in alternatives:
            if type(name) is not str or Path(name).name != name or "/" in name or "\\" in name:
                raise ValueError("fast tokenizer files must be local filenames")
            known.add(name)
        files = [root / name for name in known if (root / name).exists()]
        # v5 can construct an empty default tokenizer when assets are missing.
        # A loadable class is not evidence of the checkpoint's vocabulary.
        named_class = tokenizer_config.get("tokenizer_class") or inspected["config"].get("tokenizer_class")
        from transformers.tokenization_utils_base import get_fast_tokenizer_file
        try:
            selected_fast = (Path(checked_paths["tokenizer_file"]) if "tokenizer_file" in checked_paths
                             else root / get_fast_tokenizer_file(alternatives))
        except (ValueError, TypeError) as exc:
            raise ValueError("invalid tokenizer asset version selection") from exc
        has_fast = selected_fast.is_file()
        if "tokenizer_file" in checked_paths and not has_fast:
            raise ValueError("selected tokenizer input asset is missing")
        vocab = Path(checked_paths.get("vocab", checked_paths.get("vocab_file"))) if ("vocab" in checked_paths or "vocab_file" in checked_paths) else None
        inline_vocab = type(tokenizer_config.get("vocab")) is dict and bool(tokenizer_config["vocab"])
        inline_merges = type(tokenizer_config.get("merges")) is list
        merges = Path(checked_paths.get("merges", checked_paths.get("merges_file", root / "merges.txt")))
        if named_class in ("PreTrainedTokenizerFast", "TokenizersBackend"):
            has_legacy = False
        elif (named_class in ("GPT2Tokenizer", "GPT2TokenizerFast", "Qwen2Tokenizer", "Qwen2TokenizerFast")
                or (named_class is None and family in ("gpt2",) + QWEN_FAMILIES)):
            has_legacy = (inline_vocab or (vocab or root / "vocab.json").is_file()) and (inline_merges or merges.is_file())
        elif named_class in ("BertTokenizer", "BertTokenizerFast", "DistilBertTokenizer", "DistilBertTokenizerFast") or (named_class is None and family == "distilbert"):
            has_legacy = inline_vocab or (vocab or root / "vocab.txt").is_file()
        elif family == "t5":
            has_legacy = (vocab or root / "spiece.model").is_file()
        elif family == "llama":
            has_legacy = (vocab or root / "tokenizer.model").is_file()
        else:
            has_legacy = False
        if family != "vit" and not (has_fast or has_legacy):
            raise ValueError("matching local tokenizer input assets are required")
        template_dir = root / "chat_templates"
        if template_dir.exists():
            if not template_dir.is_dir():
                raise ValueError("tokenizer chat_templates must be a directory")
            entries = []
            for entry in template_dir.iterdir():
                entries.append(entry)
                if len(entries) > 64:
                    raise ValueError("too many tokenizer template assets")
            files.extend(entries)
        total = 0
        for file in files:
            if not file.is_file(): raise ValueError("input assets must be ordinary local files")
            size = file.stat().st_size
            limit = 64 * 1024**2 if file.suffix not in (".jinja",) and file.name not in ("tokenizer_config.json", "preprocessor_config.json", "special_tokens_map.json", "added_tokens.json") else 1024**2
            if size > limit: raise ValueError(f"input asset {file.name} exceeds its byte limit")
            total += size
        if total > 128 * 1024**2:
            raise ValueError("aggregate tokenizer/processor input assets exceed 128 MiB")
        config = getattr(transformers, FAMILIES[family]["config"]).from_dict(inspected["config"])
        config = text_config(config)
        try:
            if family == "vit":
                processor = transformers.ViTImageProcessor.from_pretrained(str(root), local_files_only=True)
                size = config.image_size
                dimensions = (size, size) if type(size) is int else tuple(size)
                if (len(dimensions) != 2 or any(type(x) is not int or x <= 0 for x in dimensions)
                        or config.num_channels != 3 or type(processor.do_resize) is not bool
                        or processor.size != {"height": dimensions[0], "width": dimensions[1]}
                        or any(x > 4096 for x in dimensions) or 3 * dimensions[0] * dimensions[1] * 4 > 16 * 1024**2):
                    raise ValueError("ViT requires matching bounded RGB model/processor dimensions (processed input <=16 MiB)")
                return None, processor, {"kind": "image_processor", "class": type(processor).__name__,
                    "image_size": list(dimensions), "asset_bytes": total}
            # AutoTokenizer overrides a declared generic class for qwen2 and then
            # tokenizes with the wrong backend; honor the declaration instead.
            loader = (transformers.PreTrainedTokenizerFast if family in QWEN_FAMILIES
                      and named_class in ("PreTrainedTokenizerFast", "TokenizersBackend") else transformers.AutoTokenizer)
            tokenizer = loader.from_pretrained(str(root), local_files_only=True,
                trust_remote_code=False, use_fast=True, **checked_paths)
            if not tokenizer.is_fast:
                raise ValueError("matching fast tokenizer required")
            vocabulary = tokenizer.get_vocab()
            if (type(vocabulary) is not dict or not vocabulary or len(vocabulary) > 2_000_000
                    or any(type(i) is not int or not 0 <= i < config.vocab_size for i in vocabulary.values())):
                raise ValueError("tokenizer IDs must lie within the model vocabulary; matching size alone is insufficient")
            if any(type(i) is not int or not 0 <= i < config.vocab_size for i in tokenizer.all_special_ids):
                raise ValueError("tokenizer special IDs exceed model vocabulary")
            if family == "distilbert" and (type(tokenizer.mask_token_id) is not int
                    or tokenizer.mask_token_id not in vocabulary.values()):
                raise ValueError("DistilBERT masked LM requires a valid mask token ID")
            if family == "t5" and (type(config.decoder_start_token_id) is not int
                    or not 0 <= config.decoder_start_token_id < config.vocab_size):
                raise ValueError("T5 requires a valid decoder start token ID")
            processor = None
            input_extra = {}
            if family == "qwen2_5_vl" and (root / "preprocessor_config.json").is_file():
                image_processor = transformers.Qwen2VLImageProcessor.from_pretrained(str(root), local_files_only=True)
                processor = image_processor
                input_extra = {"image_processor": type(image_processor).__name__, "image_input_supported": True}
            return tokenizer, processor, {"kind": "fast_tokenizer", "class": type(tokenizer).__name__,
                "vocabulary_entries": len(vocabulary), "maximum_token_id": max(vocabulary.values()),
                "model_vocabulary_size": config.vocab_size, "asset_bytes": total, **input_extra}
        except Exception as error:
            if isinstance(error, (MemoryError, torch.OutOfMemoryError)) or (isinstance(error, RuntimeError) and "out of memory" in str(error).lower()) or (isinstance(error, OSError) and error.errno == 12):
                raise
            if family == "vit":
                raise ValueError("Local image input assets are not loadable: provide matching bounded RGB preprocessor_config.json in the checkpoint folder. " + (str(error) if type(error) is ValueError else "Processor parsing failed.")) from error
            raise ValueError("Local tokenizer input assets are not loadable: provide matching fast tokenizer assets in the same folder (tokenizer.json or a supported vocabulary/merges layout). Model token IDs, mask/start tokens must match. Conversion dependencies are not installed automatically.") from error

    @staticmethod
    def _inspection_result(inspected, summary):
        inspected["input_summary"] = summary
        inspected["inspection"] = {"metadata_checked": True, "weight_headers_checked": True,
            "input_assets_loadable": True, "weights_loaded": False, "inference_tested": False,
            "input_asset_limits_note": "Input file byte limits are not parsed-tokenizer RAM or peak-memory guarantees.",
            "note": "Local metadata, bounded weight headers and input assets checked; full weights, model construction, inference correctness and tokenizer semantic correspondence are not attested."}
        return inspected

    @staticmethod
    def inspect(path):
        inspected = LocalModelRuntime._inspect_files(path)
        _, _, summary = LocalModelRuntime._prepare_inputs(inspected)
        return LocalModelRuntime._inspection_result(inspected, summary)

    @staticmethod
    def capabilities():
        devices = [{"id": "cpu", "name": "CPU", "available": True}]
        available = False
        reason = "Installed PyTorch has no CUDA support; install a CUDA build for GPU execution."
        if torch.version.cuda is not None:
            reason = "CUDA PyTorch is installed, but no available CUDA device/driver was detected."
            try:
                if torch.cuda.is_available():
                    for index in range(torch.cuda.device_count()):
                        ident = f"cuda:{index}"
                        snapshot = _cuda_snapshot(torch.device(ident))
                        props = torch.cuda.get_device_properties(index)
                        devices.append({"id": ident, "name": str(props.name), "available": True,
                                        "total_bytes": snapshot["total_bytes"], "free_bytes": snapshot["free_bytes"]})
                    available = len(devices) > 1
                    if available:
                        reason = "CUDA available; supported model adapters use GPU execution, with CPU capture offload in Capture mode."
            except Exception:
                devices = devices[:1]
                reason = "CUDA initialization or telemetry failed; check the installed driver/build before selecting CUDA."
        return {"devices": devices, "cuda": {"available": available, "reason": reason},
                "supported_cuda_families": list(CUDA_FAMILIES)}

    @staticmethod
    def _select_device(requested, family):
        if type(requested) is not str:
            raise ValueError("device must be auto, cpu, or cuda:N")
        if requested == "cpu":
            return torch.device("cpu"), "CPU explicitly selected."
        if requested == "auto" and family not in CUDA_FAMILIES:
            return torch.device("cpu"), "Auto selected CPU because this model adapter is CPU-only."
        capabilities = LocalModelRuntime.capabilities()
        if requested == "auto":
            if capabilities["cuda"]["available"]:
                chosen = max((item for item in capabilities["devices"] if item["id"].startswith("cuda:") and item["available"]), key=lambda item: item.get("free_bytes", 0))
                return torch.device(chosen["id"]), "Auto selected the available CUDA device with the most free memory."
            return torch.device("cpu"), "Auto selected CPU: " + capabilities["cuda"]["reason"]
        if requested == "cuda":
            requested = "cuda:0"
        parts = requested.split(":")
        if len(parts) != 2 or parts[0] != "cuda" or not parts[1].isdigit():
            raise ValueError("device must be auto, cpu, or cuda:N")
        if family not in CUDA_FAMILIES:
            raise ValueError("this adapter is CPU-only; select CPU explicitly or choose a supported CUDA adapter for CUDA")
        normalized = f"cuda:{int(parts[1])}"
        if not any(item["id"] == normalized and item["available"] for item in capabilities["devices"]):
            raise ValueError("requested CUDA device is unavailable; no silent CPU fallback. " + capabilities["cuda"]["reason"])
        return torch.device(normalized), "CUDA explicitly selected; no fallback after a CUDA failure."

    @staticmethod
    def _numerics(dtype="float32"):
        return {"dtype": dtype, "torch_version": str(torch.__version__),
                "cuda_runtime": torch.version.cuda,
                "float32_matmul_precision": torch.get_float32_matmul_precision(),
                "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
                "note": "Existing backend numerical settings are observed, not changed. CPU/CUDA outputs need not match bitwise; captured values are direct clones/offloads, not rounding gates."}

    def info(self):
        return None if self._info is None else copy.deepcopy(self._info)

    def _quarantine(self):
        self._capture_binding = None
        self._quarantined = True
        if self._info is not None:
            self._info["state"] = "quarantined"

    def _retire_current(self):
        self._capture_binding = None
        self.adapters.clear()
        if self._quarantined:
            raise RuntimeError("model owner is quarantined; restart the local app")
        if self.model is not None and self._device.type == "cuda":
            try:
                torch.cuda.synchronize(self._device)
            except BaseException:
                self._quarantine()
                raise
        if self._info is not None:
            self._info["state"] = "unloading"
        self.model = self.tokenizer = self.processor = None
        if self._device.type == "cuda":
            try:
                # Only unused allocator cache is released; live storage is not freed.
                with torch.cuda.device(self._device):
                    torch.cuda.empty_cache()
            except BaseException:
                self._quarantine()
                raise
        self._info = None
        self._device = torch.device("cpu")
        self._vram_limit = None

    def unload(self):
        with self._lock:
            self._retire_current()

    def load_demo(self):
        """Create an explicitly untrained CPU model/tokenizer entirely in RAM."""
        from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers
        with self._lock:
            if self._quarantined:
                raise RuntimeError("model owner is quarantined; restart the local app")
            seed = 123
            config = GPT2Config(vocab_size=259, n_positions=128, n_ctx=128, n_embd=16,
                               n_layer=2, n_head=2, bos_token_id=1, eos_token_id=None,
                               pad_token_id=0, resid_pdrop=0., embd_pdrop=0., attn_pdrop=0.)
            config._attn_implementation = "eager"
            # Meta allocation and real initialization both preserve the caller's
            # CPU RNG. Do not seed or initialize CUDA generators for this demo.
            with torch.random.fork_rng(devices=[]), torch.device("meta"):
                shell = GPT2LMHeadModel(config)
            estimated = sum(p.numel() * 4 for p in shell.parameters())
            buffer_bytes = sum(b.numel() * (4 if b.is_floating_point() else b.element_size()) for b in shell.buffers())
            del shell
            if estimated + buffer_bytes > self.max_model_bytes:
                raise ValueError("synthetic demo model and buffers exceed model byte limit")
            self._retire_current()
            warning = "Synthetic untrained random weights: useful for learning capture/intervention controls, not learned-language quality or meaningful semantic explanations."
            self._info = {"family": "gpt2", "architecture": "GPT2LMHeadModel", "path": None,
                "task": "text-generation", "device": "cpu", "requested_device": "cpu", "dtype": "float32",
                "state": "loading", "targets": list(FAMILIES["gpt2"]["targets"]), "supported_devices": ["cpu"],
                "device_selection_reason": "Synthetic onboarding demo always runs on CPU.",
                "capture_device": "cpu", "max_vram_bytes": None, "gpu_memory": None,
                "execution_numerics": self._numerics(), "stack_layers": {"transformer": 2}, "layers": [0, 1],
                "config_summary": {"model_type": "gpt2", "vocab_size": 259, "n_positions": 128,
                                   "n_embd": 16, "n_layer": 2, "n_head": 2},
                "estimated_float32_weight_bytes": estimated, "parameter_bytes": estimated,
                "registered_buffer_bytes": buffer_bytes, "warning": warning,
                "provenance": {"kind": "synthetic_untrained_demo", "seed": seed,
                    "config": config.to_dict(),
                    "tokenizer": "In-memory byte-level BPE: 256 UTF-8 byte symbols plus PAD/BOS/UNK, no merges. Arbitrary Unicode input uses multiple byte tokens; individual decoded bytes may display replacement characters. 128-position model context."},
                "identity_note": "Synthetic seeded model, not a downloaded checkpoint or cryptographic execution attestation. Reproducibility is scoped to the same software/numerical environment.",
                "capture_scope": "All supported adapter boundaries, not every operation/neuron or proof of complete interpretability."}
            try:
                with torch.random.fork_rng(devices=[]), torch.device("cpu"):
                    torch.random.default_generator.manual_seed(seed)
                    self.model = GPT2LMHeadModel(config).to(dtype=torch.float32).eval()
                self.model.requires_grad_(False)
                vocab = {"[PAD]": 0, "[BOS]": 1, "[UNK]": 2}
                vocab.update({symbol: index + 3 for index, symbol in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))})
                backend = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="[UNK]"))
                backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
                backend.decoder = decoders.ByteLevel()
                self.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]",
                    bos_token="[BOS]", unk_token="[UNK]", model_max_length=128,
                    clean_up_tokenization_spaces=False)
                self.processor = None
                self._info["state"] = "ready"
                self._capture_binding = object()
                return self.info()
            except BaseException:
                self._quarantine()
                raise

    def load(self, path, device="auto", max_vram_bytes=None, mode="capture", dtype=None):
        import transformers
        with self._lock:
            if self._quarantined:
                raise RuntimeError("model owner is quarantined; restart the local app")
            inspected = self._inspect_files(path)
            selected, reason = self._select_device(device, inspected["family"])
            if mode not in ("auto", "chat", "capture"):
                raise ValueError("mode must be auto, chat or capture")
            resolved_mode = ("chat" if inspected["family"] in CAUSAL_FAMILIES else "capture") if mode == "auto" else mode
            if resolved_mode == "chat" and inspected["family"] not in CAUSAL_FAMILIES:
                raise ValueError("Chat mode supports GPT-2, Llama and Qwen causal models only")
            dtype = _load_dtype(selected, resolved_mode, inspected["family"], dtype)
            dtype_name = str(dtype).removeprefix("torch.")
            dtype_bytes = torch.empty((), dtype=dtype).element_size()
            weight_estimate = inspected["estimated_float32_weight_bytes"] * dtype_bytes // 4
            if max_vram_bytes is None and selected.type == "cuda":
                max_vram_bytes = _automatic_vram_allowance(selected, self.max_auto_vram_bytes)
            if max_vram_bytes is not None:
                _positive(max_vram_bytes, "max_vram_bytes", 64 * 1024**3)
            if weight_estimate > self.max_model_bytes:
                raise ValueError(f"checkpoint {dtype_name} weight estimate exceeds model byte limit")
            tokenizer, processor, input_summary = self._prepare_inputs(inspected)
            self._inspection_result(inspected, input_summary)
            spec = FAMILIES[inspected["family"]]
            config = getattr(transformers, spec["config"]).from_dict(inspected["config"])
            attention = "sdpa" if resolved_mode == "chat" else "eager"
            config._attn_implementation = attention
            model_class = getattr(transformers, spec["architecture"])
            with torch.device("meta"):
                shell = model_class(config)
            estimated = sum(x.numel() * dtype_bytes for x in shell.parameters())
            del shell
            if estimated > self.max_model_bytes:
                raise ValueError("configuration parameter storage exceeds model byte limit")
            self._retire_current()
            load_admission = None
            if selected.type == "cuda":
                load_admission = _cuda_admit(selected, max(estimated, weight_estimate), max_vram_bytes)
            model, report = model_class.from_pretrained(
                inspected["path"], config=config, local_files_only=True,
                use_safetensors=True, trust_remote_code=False,
                torch_dtype=dtype, attn_implementation=attention,
                output_loading_info=True)
            if any(report.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
                raise ValueError("checkpoint tensors do not exactly match the supported architecture/head")
            if inspected["family"] == "t5":
                from .t5_compat import validate_t5_checkpoint_contract
                validate_t5_checkpoint_contract(model, inspected["config"])
            # Weights already have this dtype. Casting the whole module again would
            # also round Qwen's float32 rotary frequency buffers.
            placement = {} if inspected["family"] in QWEN_FAMILIES else {"dtype": dtype}
            model = model.to(device="cpu", **placement).eval()
            model.requires_grad_(False)
            self.model, self.tokenizer, self.processor = model, tokenizer, processor
            self._device = selected
            self._vram_limit = max_vram_bytes if selected.type == "cuda" else None
            family = inspected["family"]
            if family == "gpt2": depths = {"transformer": len(model.transformer.h)}
            elif family in QWEN_FAMILIES: depths = {"decoder": text_config(model.config).num_hidden_layers}
            elif family == "llama": depths = {"decoder": len(model.model.layers)}
            elif family == "distilbert": depths = {"encoder": len(model.distilbert.transformer.layer)}
            elif family == "t5": depths = {"encoder": len(model.encoder.block), "decoder": len(model.decoder.block)}
            else: depths = {"encoder": len(model.vit.layers)}
            self._info = {key: value for key, value in inspected.items() if key != "config"}
            self._info.update(device=str(selected), requested_device=device,
                              device_selection_reason=reason, dtype=dtype_name, mode=resolved_mode, state="loading", stack_layers=depths,
                              capture_device="cpu" if resolved_mode == "capture" else None, max_vram_bytes=self._vram_limit, execution_numerics=self._numerics(dtype_name),
                              identity_note="Local directory and configuration labels, not a cryptographic checkpoint fingerprint or execution attestation.",
                              config_summary={key: value for key, value in {**model.config.to_dict(), **(text_config(model.config).to_dict() if family in QWEN_VL_FAMILIES else {})}.items() if key in ("model_type", "architectures", "vocab_size", "n_positions", "n_embd", "n_layer", "n_head", "dim", "hidden_dim", "n_layers", "n_heads", "max_position_embeddings", "d_model", "d_ff", "num_layers", "num_decoder_layers", "num_heads", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim", "rope_theta", "rope_scaling", "image_size", "patch_size", "num_channels", "num_labels")},
                              layers=list(range(max(depths.values()))),
                              parameter_bytes=sum(p.numel() * p.element_size() for p in model.parameters()),
                              registered_buffer_bytes=sum(b.numel() * b.element_size() for b in model.buffers()),
                              capture_scope="All supported adapter boundaries, not every operation/neuron or proof of complete interpretability.")
            if family == "llama":
                from .llama_trace import llama_rope_summary
                self._info["config_summary"].update(llama_rope_summary(model.config))
            if selected.type == "cuda":
                try:
                    with _cuda_operation(selected, max_vram_bytes) as telemetry:
                        load_admission = _cuda_admit(selected,
                            max(estimated, weight_estimate, self._info["parameter_bytes"])
                            + self._info["registered_buffer_bytes"], telemetry["effective_limit_bytes"])
                        model.to(device=selected, **placement)
                    self._info["gpu_memory"] = {**telemetry, "admission": load_admission, "operation": "model load"}
                except BaseException:
                    self._quarantine()
                    raise
            else:
                self._info["gpu_memory"] = None
            self._info["state"] = "ready"
            self._capture_binding = object() if resolved_mode == "capture" else None
            if resolved_mode == "chat":
                from .app_chat import default_context, context_limit
                self._info["chat_context_tokens"] = default_context(model, selected)
                self._info["max_chat_context_tokens"] = context_limit(model)
                self._info["capture_scope"] = "Chat uses KV-cached generation without activation capture."
            return self.info()

    def chat(self, messages, settings=None):
        from .app_chat import prepare_chat, generate_chat, estimated_chat_bytes
        with self._lock:
            if self._quarantined:
                raise RuntimeError("model owner is quarantined; restart the local app")
            if self.model is None or self._info.get("mode") != "chat":
                raise ValueError("Load a causal model in Chat mode first")
            settings = {} if settings is None else settings
            prepared = prepare_chat(self.model, self.tokenizer, messages, settings, self._device)
            if self._device.type != "cuda":
                try:
                    with self._active_adapter():
                        return generate_chat(self.model, self.tokenizer, prepared, self._device)
                except BaseException:
                    self._quarantine()
                    raise
            try:
                with _cuda_operation(self._device, self._vram_limit) as telemetry:
                    while True:
                        try:
                            admission = _cuda_admit(self._device, estimated_chat_bytes(self.model, prepared), telemetry["effective_limit_bytes"])
                            break
                        except ValueError:
                            if "context_tokens" in settings or prepared["context_tokens"] <= 1024:
                                raise
                            # Auto context fits current free memory. Re-tokenization drops
                            # only old complete turns and reports the effective window.
                            shorter = {**settings, "context_tokens": prepared["context_tokens"] // 2}
                            prepared = prepare_chat(self.model, self.tokenizer, messages, shorter, self._device)
                    try:
                        with self._active_adapter():
                            result = generate_chat(self.model, self.tokenizer, prepared, self._device)
                    except BaseException:
                        self._quarantine()
                        raise
                self._info["gpu_memory"] = {**telemetry, "operation": "cached chat", "admission": admission}
                result["gpu_memory"] = copy.deepcopy(self._info["gpu_memory"])
                return result
            except CudaStateError:
                self._quarantine()
                raise

    def _image_geometry(self):
        size = self.model.config.image_size
        dimensions = (size, size) if type(size) is int else tuple(size)
        if (len(dimensions) != 2 or any(type(x) is not int or x <= 0 for x in dimensions)
                or self.model.config.num_channels != 3):
            raise ValueError("image app supports positive RGB model dimensions only")
        expected = {"height": dimensions[0], "width": dimensions[1]}
        if self.processor.size != expected:
            raise ValueError("processor resize dimensions must match the model image dimensions")
        if type(self.processor.do_resize) is not bool:
            raise ValueError("processor resize flag must be boolean")
        if 3 * dimensions[0] * dimensions[1] * 4 > 16 * 1024 * 1024:
            raise ValueError("processed RGB image exceeds the 16 MiB input tensor cap")
        return dimensions

    def _settings(self, settings):
        if type(settings) is not dict or any(type(key) is not str for key in settings):
            raise ValueError("settings must be an object with string keys")
        unknown = set(settings) - set(DEFAULTS) - {"vision_layers", "capture_vision_merger"}
        if unknown:
            raise ValueError("unknown runtime settings: " + ", ".join(sorted(unknown)))
        opts = {**DEFAULTS, **settings}
        vision_layers = opts.pop("vision_layers", ())
        capture_vision_merger = opts.pop("capture_vision_merger", False)
        for key in DEFAULTS:
            if key not in ("targets", "layers"):
                _positive(opts[key], key)
        _positive(opts["max_new_tokens"], "max_new_tokens", 128)
        _positive(opts["max_input_tokens"], "max_input_tokens", 4096)
        _positive(opts["max_events"], "max_events", 100_000)
        _positive(opts["max_trace_bytes"], "max_trace_bytes", 512 * 1024**2)
        _positive(opts["max_tensor_bytes"], "max_tensor_bytes", 512 * 1024**2)
        _positive(opts["max_logits_bytes"], "max_logits_bytes", 512 * 1024**2)
        family = self._info["family"]
        roles = FAMILIES[family]["targets"]
        targets = opts["targets"]
        if targets == "auto": targets = list(roles)
        if (type(targets) not in (list, tuple) or not targets
                or any(type(t) is not str or t not in roles for t in targets)
                or len(set(targets)) != len(targets)):
            raise ValueError("targets must be auto or a nonempty selection of the model's supported roles")
        opts["targets"] = tuple(t for t in roles if t in targets)
        layers = opts["layers"]
        maximum = max(self._info["stack_layers"].values())
        if layers is None or layers == "all": layers = list(range(maximum))
        if (type(layers) not in (list, tuple) or not layers or any(type(x) is not int or not 0 <= x < maximum for x in layers)
                or len(set(layers)) != len(layers)):
            raise ValueError("layers must be all or distinct valid layer indices")
        opts["layers"] = tuple(sorted(layers))
        if vision_layers is None:
            vision_layers = ()
        if type(vision_layers) not in (list, tuple):
            raise ValueError("vision_layers must be a list or tuple of vision block indices")
        if type(capture_vision_merger) is not bool:
            raise ValueError("capture_vision_merger must be a boolean")
        if (vision_layers or capture_vision_merger) and family != "qwen2_5_vl":
            raise ValueError("vision_layers and capture_vision_merger are supported for qwen2_5_vl only")
        if family == "qwen2_5_vl" and vision_layers:
            v_depth = len(self.model.model.visual.blocks)
            if any(type(x) is not int or not 0 <= x < v_depth for x in vision_layers) or len(set(vision_layers)) != len(vision_layers):
                raise ValueError("vision_layers must be distinct valid vision-block indices")
        opts["vision_layers"] = tuple(sorted(vision_layers))
        opts["capture_vision_merger"] = capture_vision_merger
        return opts

    def _text_inputs(self, prompt, opts):
        if type(prompt) is not str or not prompt.strip() or len(prompt) > 65536:
            raise ValueError("enter a nonempty prompt of at most 65,536 characters")
        encoded = self.tokenizer(prompt, return_tensors="pt", truncation=False,
                                 add_special_tokens=True, return_attention_mask=True)
        ids = encoded["input_ids"]
        if ids.ndim != 2 or ids.shape[0] != 1 or not ids.numel():
            raise ValueError("tokenizer must produce one nonempty input sequence")
        if ids.shape[1] > opts["max_input_tokens"]:
            raise ValueError("prompt exceeds max_input_tokens; no truncation was performed")
        if bool((ids < 0).any()) or bool((ids >= text_config(self.model.config).vocab_size).any()):
            raise ValueError("tokenizer IDs exceed checkpoint vocabulary")
        return ids.to(torch.int64), encoded.get("attention_mask", torch.ones_like(ids)).to(torch.int64)

    def _estimate(self, opts, length, steps, image_tokens=0, *, vision_patches=0, vision_merged_tokens=0):
        family, config = self._info["family"], text_config(self.model.config)
        layers, roles = opts["layers"], opts["targets"]
        vision_workspace = 0
        vision_capture_transient = 0
        if family == "gpt2":
            events = len(layers) * len(roles) * steps
            values = len(layers) * len(roles) * sum(length + i for i in range(steps)) * config.n_embd
            boundary = (length + steps - 1) * config.n_embd * 4
            gpu_capture = boundary
            context = length + steps - 1
            workspace = 3 * config.n_head * context * context * 4 + 4 * context * (config.n_inner or 4 * config.n_embd) * 4
        elif family == "llama" or family in QWEN_FAMILIES:
            head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
            events = len(layers) * len(roles) * steps
            values = len(layers) * len(roles) * sum(length+i for i in range(steps)) * config.hidden_size
            context = length + steps - 1
            boundary = context * config.hidden_size * 4
            gpu_capture = len(layers) * len(roles) * boundary
            workspace = (3 * config.num_attention_heads * context * context * 4
                + 6 * context * config.intermediate_size * 4
                + 4 * context * ((config.num_attention_heads + 2 * config.num_key_value_heads) * head_dim + config.hidden_size) * 4)
            if family == "qwen2_5_vl" and vision_patches > 0:
                v_cfg = self.model.config.vision_config
                v_hidden = int(v_cfg.hidden_size)
                v_inter = int(v_cfg.intermediate_size)
                v_heads = int(v_cfg.num_heads)
                v_out_hidden = int(getattr(v_cfg, "out_hidden_size", config.hidden_size))
                v_layers = opts.get("vision_layers", ())
                v_merger = bool(opts.get("capture_vision_merger", False))
                v_events_per_step = len(v_layers) + int(v_merger)
                v_values_per_step = (
                    len(v_layers) * vision_patches * v_hidden
                    + int(v_merger) * vision_merged_tokens * v_out_hidden
                )
                events += v_events_per_step * steps
                values += v_values_per_step * steps
                if v_layers:
                    boundary = max(boundary, vision_patches * v_hidden * 4)
                if v_merger:
                    boundary = max(boundary, vision_merged_tokens * v_out_hidden * 4)
                vision_capture_transient = v_values_per_step * 4
                vision_workspace = (
                    3 * v_heads * vision_patches * vision_patches * 4
                    + 6 * vision_patches * v_inter * 4
                    + 4 * vision_patches * v_hidden * 4
                    + vision_merged_tokens * v_out_hidden * 4
                )
                gpu_capture += vision_capture_transient
                workspace += vision_workspace
        elif family == "distilbert":
            events = len(layers) * len(roles) * length
            values = events * config.dim
            boundary = length * config.dim * 4
            gpu_capture = values * 4
            workspace = 3 * config.n_heads * length * length * 4 + 4 * length * config.hidden_dim * 4
        elif family == "t5":
            enc = sum(x < len(self.model.encoder.block) for x in layers)
            dec = sum(x < len(self.model.decoder.block) for x in layers)
            events = len(roles) * (enc * length * steps + dec * steps * (steps + 1) // 2)
            values = events * config.d_model
            boundary = max(length, steps) * config.d_model * 4
            gpu_capture = len(roles) * (enc * length + dec * steps) * config.d_model * 4
            workspace = 3 * config.num_heads * (length * length + steps * steps + length * steps) * 4 + 4 * max(length, steps) * config.d_ff * 4
        else:
            events = len(layers) * len(roles) * image_tokens
            values = len(layers) * image_tokens * sum(config.intermediate_size if r == "intermediate" else config.hidden_size for r in roles)
            boundary = image_tokens * max(config.hidden_size, config.intermediate_size) * 4
            gpu_capture = values * 4
            workspace = 3 * config.num_attention_heads * image_tokens * image_tokens * 4 + 4 * image_tokens * config.intermediate_size * 4
        estimate = {"capture_events_upper_bound": events, "capture_bytes_upper_bound": values * 4,
                    "largest_selected_boundary_bytes": boundary,
                    "estimated_gpu_capture_transient_bytes": gpu_capture,
                    "estimated_visible_workspace_bytes": workspace,
                    "note": "Capture event/byte totals cover requested full-length forwards; EOS may stop earlier. GPU workspace/transient numbers are planning estimates, not exact peaks or guaranteed bounds. Model/logits, temporary copies, Python metadata and external allocations are additional."}
        if vision_patches > 0:
            estimate["estimated_vision_workspace_bytes"] = vision_workspace
            estimate["estimated_vision_capture_transient_bytes"] = vision_capture_transient
        if events > opts["max_events"] or values * 4 > opts["max_trace_bytes"]:
            raise ValueError(f"full requested capture exceeds budget: up to {events} events / {values * 4} bytes; select fewer hooks, shorter input/output, or explicitly raise limits")
        if boundary > opts["max_tensor_bytes"]:
            raise ValueError("selected boundary tensor exceeds max_tensor_bytes")
        return estimate

    def _active_adapter(self):
        """Scoped hooks for the active adapter; a no-op when the base is active."""
        return self.adapters.applied(
            self.model, self.adapters.active_id, self.adapters.active_scale,
            rank_slice=self.adapters.active_rank_slice,
        )

    def _require_adapter_base(self):
        if self._quarantined:
            raise RuntimeError("model owner is quarantined; restart the local app")
        if self.model is None:
            raise ValueError("load a base model first")
        if self._info["family"] not in CAUSAL_FAMILIES:
            raise ValueError("LoRA adapters support GPT-2, Llama, Qwen2, Qwen3 and Qwen2.5-VL models only")

    def adapter_state(self):
        with self._lock:
            info = self._info or {}
            return {"base_loaded": self.model is not None, "base_family": info.get("family"),
                    "base_path": info.get("path"), **self.adapters.state()}

    def load_adapter(self, path, **options):
        with self._lock:
            self._require_adapter_base()
            before = set(self.adapters._adapters)

            def load():
                return self.adapters.load(self.model, self._info["family"], path, device=self._device, **options)
            if self._device.type != "cuda":
                return load()
            size = Path(path, "adapter_model.safetensors")
            planned = _weight_header(size)[0] if size.is_file() else 1
            try:
                with _cuda_operation(self._device, self._vram_limit) as telemetry:
                    _cuda_admit(self._device, planned, telemetry["effective_limit_bytes"])
                    return load()
            except BaseException as error:
                for name in set(self.adapters._adapters) - before:
                    self.adapters.unload(name)
                if isinstance(error, CudaStateError):
                    self._quarantine()
                raise

    def _adapter_changed(self, previous):
        # Captures describe the model as it ran; a different active adapter ends
        # their live binding so replays and lenses cannot mix the two.
        current = (self.adapters.active_id, self.adapters.active_scale, self.adapters.active_rank_slice)
        if current != previous and self._capture_binding is not None:
            self._capture_binding = object()

    def activate_adapter(self, adapter_id, scale=1.0, rank_slice=None):
        with self._lock:
            self._require_adapter_base()
            previous = (self.adapters.active_id, self.adapters.active_scale, self.adapters.active_rank_slice)
            self.adapters.activate(adapter_id, scale, rank_slice=rank_slice)
            self._adapter_changed(previous)

    def unload_adapter(self, adapter_id):
        from .qwen_trace import count_forward_hooks
        with self._lock:
            self._require_adapter_base()
            previous = (self.adapters.active_id, self.adapters.active_scale, self.adapters.active_rank_slice)
            self.adapters.unload(adapter_id)
            self._adapter_changed(previous)
            return count_forward_hooks(self.model)

    @contextmanager
    def comparison_session(self):
        """Exclusive capture-mode access for one comparison condition."""
        from .qwen_trace import count_forward_hooks
        with self._lock:
            self._require_adapter_base()
            if self._info.get("mode") == "chat":
                raise ValueError("Reload the model in Capture mode for activation comparison")
            try:
                if self._device.type == "cuda":
                    with _cuda_operation(self._device, self._vram_limit) as telemetry:
                        self._active_cuda_limit = telemetry["effective_limit_bytes"]
                        yield self
                else:
                    yield self
            except torch.OutOfMemoryError as error:
                raise ValueError("Comparison ran out of GPU memory; use a shorter prompt or fewer layers") from error
            except CudaStateError:
                self._quarantine()
                raise
            finally:
                self._active_cuda_limit = None
                if count_forward_hooks(self.model):
                    self._quarantine()

    @contextmanager
    def parked(self):
        """Hold this model in CPU RAM while another checkpoint uses the GPU."""
        with self._lock:
            if self._quarantined:
                raise RuntimeError("model owner is quarantined; restart the local app")
            if self.model is None or self._device.type != "cuda":
                yield
                return

            def move(device):
                self.model.to(device)
                self.adapters.move(device)
                torch.cuda.empty_cache()
            try:
                move("cpu")
                try:
                    yield
                finally:
                    move(self._device)
            except BaseException:
                if next(self.model.parameters()).device != self._device:
                    self._quarantine()
                raise

    def capture_binding(self):
        """Opaque live-owner capability; never serialized into a saved trace."""
        with self._lock:
            return self._capture_binding

    def _jacobian_identity_unlocked(self):
        from .jacobian_lens import (
            ESTIMATOR_FULL_EXACT,
            SITE_BLOCK_OUTPUT,
            adapter_binding,
            composite_lens_fingerprint,
            decoder_stack,
            modality_support,
            model_fingerprint,
        )
        if self._quarantined or self.model is None:
            raise ValueError("load a supported local model first")
        family = self._info["family"]
        cached = getattr(self, "_jacobian_identity", None)
        if cached is None or cached[0] is not self.model:
            _, blocks = decoder_stack(self.model, family)
            support = modality_support(family)
            base_fp = model_fingerprint(self.model, family)
            base_identity = {
                "base_fingerprint": base_fp,
                "family": family,
                "layer_count": len(blocks),
                "width": int(self.model.lm_head.weight.shape[1]),
                "modality_scope": support["modality_scope"],
                "text_decoder_supported": support["text_decoder_supported"],
                "visual_tokens_supported": support["visual_tokens_supported"],
                "decoder_path": support["decoder_path"],
            }
            self._jacobian_identity = cached = (self.model, base_identity)
        base = cached[1]
        binding = adapter_binding(
            self.adapters, self.adapters.active_id, scale=self.adapters.active_scale,
            rank_slice=self.adapters.active_rank_slice, model=self.model,
        )
        fp = composite_lens_fingerprint(
            base_fingerprint=base["base_fingerprint"],
            family=base["family"],
            layer_count=base["layer_count"],
            width=base["width"],
            adapter_id=binding["adapter_id"],
            adapter_weights_hash=binding["adapter_weights_hash"],
            adapter_scale=binding["adapter_scale"],
            adapter_rank_slice=binding["adapter_rank_slice"],
            site=SITE_BLOCK_OUTPUT,
            estimator_mode=ESTIMATOR_FULL_EXACT,
        )
        return {
            **base,
            **binding,
            "fingerprint": fp,
            "site": SITE_BLOCK_OUTPUT,
            "estimator_mode": ESTIMATOR_FULL_EXACT,
            "device": self._device.type,
        }

    def jacobian_identity(self):
        """Composite fingerprint and shape of the loaded model and any active LoRA adapter."""
        with self._lock:
            return self._jacobian_identity_unlocked()

    def jacobian_prompts(self, text, limit):
        """Tokenise fitting text into prompts the model's context can hold."""
        from .jacobian_lens import MAX_TOKENS, split_passages
        with self._lock:
            if self._quarantined or self.model is None:
                raise ValueError("load a supported local model first")
            cfg = text_config(self.model.config)
            context = getattr(cfg, "n_positions", getattr(cfg, "max_position_embeddings", MAX_TOKENS))
            return split_passages(text, self.tokenizer, max_tokens=min(MAX_TOKENS, int(context)), limit=limit)

    def jacobian_fit_prompt(self, token_ids, dim_batch, *, expected_fingerprint=None):
        """One prompt's Jacobian estimate on the loaded model (and active adapter, if any). Weights are unchanged."""
        from .jacobian_lens import prompt_jacobians
        with self._lock:
            if self._quarantined:
                raise RuntimeError("model owner is quarantined; restart the local app")
            if self.model is None:
                raise ValueError("load a supported local model first")
            identity = self._jacobian_identity_unlocked()
            if expected_fingerprint is not None and identity["fingerprint"] != expected_fingerprint:
                raise ValueError("model or active LoRA adapter changed during Jacobian lens fitting")
            family = self._info["family"]
            vocabulary = int(text_config(self.model.config).vocab_size)
            if (type(token_ids) is not list or not token_ids
                    or any(type(token) is not int or not 0 <= token < vocabulary for token in token_ids)):
                raise ValueError("fitting prompt must be a nonempty list of vocabulary token IDs")
            ids = torch.tensor([token_ids], dtype=torch.int64, device=self._device)
            adapter_kwargs = {
                "adapter_manager": self.adapters if self.adapters.active_id is not None else None,
                "adapter_id": self.adapters.active_id,
                "adapter_scale": self.adapters.active_scale,
                "adapter_rank_slice": self.adapters.active_rank_slice,
            }
            if self._device.type != "cuda":
                return prompt_jacobians(self.model, family, ids, dim_batch=dim_batch, **adapter_kwargs)
            width, layers = int(self.model.lm_head.weight.shape[1]), self._info["layers"]
            # Activations retained for the backward passes; a planning estimate, not a peak bound.
            planned = dim_batch * len(token_ids) * width * 4 * len(layers) * 24
            if self.adapters.active_id is not None and self.adapters.active_rank_slice is not None:
                planned += self.adapters.slice_bytes(self.adapters.active_id, self.adapters.active_rank_slice)
            try:
                with _cuda_operation(self._device, self._vram_limit) as telemetry:
                    _cuda_admit(self._device, planned, telemetry["effective_limit_bytes"])
                    return prompt_jacobians(self.model, family, ids, dim_batch=dim_batch, **adapter_kwargs)
            except CudaStateError:
                self._quarantine()
                raise

    def lens_readout(self, binding, sources, *, top_k, pinned_ids, input_token_ids,
                     position_offset=0, recorded_next_token_id=None, resolve=None, transport=None):
        """Read-only logit-lens decode of captured vectors on the live model's device.

        No hooks are installed and no model state changes, so an ordinary
        validation error does not quarantine the owner; a CUDA state error does.
        """
        from .app_lens import planned_bytes, project, resolve_text
        with self._lock:
            if self._quarantined:
                raise RuntimeError("model owner is quarantined; restart the local app")
            if binding is None or binding is not self._capture_binding or self.model is None:
                raise ValueError("lens read-out requires the original live model binding")
            family = self._info["family"]
            options = {"top_k": top_k, "pinned_ids": pinned_ids, "input_token_ids": input_token_ids,
                       "position_offset": position_offset, "recorded_next_token_id": recorded_next_token_id,
                       "transport": transport}
            if self._device.type == "cuda":
                try:
                    with _cuda_operation(self._device, self._vram_limit) as telemetry:
                        _cuda_admit(self._device, planned_bytes(len(input_token_ids), text_config(self.model.config).vocab_size),
                                    telemetry["effective_limit_bytes"])
                        result = project(self.model, self.tokenizer, family, sources, **options)
                    result["gpu_memory"] = copy.deepcopy(telemetry)
                except CudaStateError:
                    self._quarantine()
                    raise
            else:
                result = project(self.model, self.tokenizer, family, sources, **options)
            result["resolved"] = None if resolve is None else resolve_text(self.tokenizer, resolve)
            result["numerics"] = self._numerics()
            return result

    def intervene_fixed_forward(self, binding, source, operation, feature_index=None,
                                value=None, max_pair_bytes=128 * 1024**2, *, _include_baseline_digest=False):
        from .app_interventions import validate_request, execute
        with self._lock:
            if self._quarantined:
                raise RuntimeError("model owner is quarantined; restart the local app")
            if binding is None or binding is not self._capture_binding or self.model is None:
                raise ValueError("intervention requires the original live model binding")
            if type(_include_baseline_digest) is not bool:
                raise ValueError("internal baseline digest flag must be boolean")
            request = validate_request(self, source, operation, feature_index, value, max_pair_bytes)
            if _include_baseline_digest:
                request["_include_baseline_digest"] = True
            try:
                if self._device.type == "cuda":
                    with _cuda_operation(self._device, self._vram_limit) as telemetry:
                        _cuda_admit(self._device, request["planned_bytes"], telemetry["effective_limit_bytes"])
                        result = execute(self, request)
                    result["gpu_memory"] = copy.deepcopy(telemetry)
                else:
                    result = execute(self, request)
                return result
            except BaseException:
                self._quarantine()
                raise

    def intervene_cross_prompt(self, binding, donor_source, receiver_source, max_pair_bytes=128 * 1024**2):
        """Patch a validated donor vector into one receiver prefix on the same owner."""
        from .app_interventions import validate_request, execute, require
        with self._lock:
            if self._quarantined:
                raise RuntimeError("model owner is quarantined; restart the local app")
            if binding is None or binding is not self._capture_binding or self.model is None:
                raise ValueError("cross-prompt patch requires the original live model binding")
            donor = validate_request(self, donor_source, "zero", None, None, max_pair_bytes)
            receiver = validate_request(self, receiver_source, "zero", None, None, max_pair_bytes)
            require(donor["path"] == receiver["path"] and donor["layer"] == receiver["layer"]
                    and donor["width"] == receiver["width"] and donor["numerics"] == receiver["numerics"],
                    "donor and receiver must have matching model boundary, width and numerics")
            require(donor["planned_bytes"] + receiver["planned_bytes"] <= max_pair_bytes,
                    "cross-prompt experiment exceeds logical memory allowance")
            donor.update(operation="transfer", transfer_value=donor["reference"].clone())
            receiver.update(operation="transfer", transfer_value=donor["reference"].clone())
            def run_pair():
                clean = execute(self, donor)
                require(clean["experiment"]["full_logits"]["bitwise_equal"]
                        and not clean["experiment"]["activation_changed"],
                        "donor same-vector control changed the clean baseline")
                receiver["watched_token_ids"] = [clean["experiment"]["comparison"]["baseline_next_token_id"]]
                return clean, execute(self, receiver)
            try:
                if self._device.type == "cuda":
                    with _cuda_operation(self._device, self._vram_limit) as telemetry:
                        _cuda_admit(self._device, donor["planned_bytes"] + receiver["planned_bytes"], telemetry["effective_limit_bytes"])
                        clean, patched = run_pair()
                else:
                    clean, patched = run_pair()
                require(patched["experiment"]["activation_changed"]
                        or patched["experiment"]["full_logits"]["bitwise_equal"],
                        "unchanged donor patch altered receiver logits")
                return clean, patched
            except BaseException:
                self._quarantine()
                raise

    def run(self, prompt, settings, image_bytes=None, *, image_path=None, allowed_image_root=None):
        with self._lock:
            if self._quarantined:
                raise RuntimeError("model owner is quarantined after a failed forward; restart the local app")
            if self.model is None:
                raise ValueError("load a supported local model first")
            if self._info.get("mode") == "chat":
                raise ValueError("Reload the model in Capture mode for activation tracing")
            if image_bytes is not None and image_path is not None:
                raise ValueError("provide either image_bytes or image_path, not both")
            opts = self._settings(settings)
            self._info["execution_numerics"] = self._numerics(self._info["dtype"])
            if self._device.type != "cuda":
                return self._run(prompt, opts, image_bytes, image_path=image_path, allowed_image_root=allowed_image_root)
            try:
                with _cuda_operation(self._device, self._vram_limit) as telemetry:
                    self._active_cuda_limit = telemetry["effective_limit_bytes"]
                    result = self._run(prompt, opts, image_bytes, image_path=image_path, allowed_image_root=allowed_image_root)
                telemetry["operation"] = "query and complete CPU capture offload"
                self._info["gpu_memory"] = telemetry
                result["gpu_memory"] = copy.deepcopy(telemetry)
                result["model"] = self.info()
                return result
            except CudaStateError:
                self._quarantine()
                raise
            finally:
                self._active_cuda_limit = None

    def _run(self, prompt, opts, image_bytes, *, image_path=None, allowed_image_root=None):
        from .transformer_trace import GPT2TraceSession
        from .trace_schema import GenerationContext
        from .distilbert_trace import trace_distilbert_masked_lm
        from .flan_t5_trace import T5TracePoint, trace_t5_forward
        from .vit_trace import ViTTracePoint, trace_vit_classifier
        from .llama_trace import trace_llama_causal_lm
        from .qwen_trace import build_mm_token_type_ids, read_bounded_image_bytes, trace_decoder_causal_lm
        family, model = self._info["family"], self.model
        text = text_config(model.config)
        adapter = self.adapters.active_id
        scoped = family in QWEN_FAMILIES or adapter is not None
        run_id = uuid.uuid4().hex
        captures, steps, used_bytes = [], [], 0
        masks, ids, pixels, image_grid_thw, mm_token_type_ids, image_meta, token_spans = None, None, None, None, None, None, None
        raw_patches, n_visual = 0, 0
        generated, tokens = [], []
        has_image = image_bytes is not None or image_path is not None
        if has_image and family not in ("vit", "qwen2_5_vl"):
            raise ValueError(f"image inputs are not supported for {family} captures")
        if family == "vit":
            from PIL import Image
            if image_path is not None:
                image_bytes, _ = read_bounded_image_bytes(image_path, allowed_root=allowed_image_root)
            if type(image_bytes) is not bytes or not image_bytes or len(image_bytes) > 10 * 1024 * 1024:
                raise ValueError("choose an image file no larger than 10 MiB")
            dimensions = self._image_geometry()
            with Image.open(io.BytesIO(image_bytes)) as image:
                if image.width * image.height > 16_000_000:
                    raise ValueError("image exceeds 16 million pixels")
                if not self.processor.do_resize and (image.height, image.width) != dimensions:
                    raise ValueError("unresized image dimensions must match the model before preprocessing")
                image.load()
                pixels = self.processor(images=image.convert("RGB"), return_tensors="pt")["pixel_values"].to(torch.float32)
            size = model.config.image_size
            size = (size, size) if type(size) is int else tuple(size)
            patch = model.config.patch_size
            patch = (patch, patch) if type(patch) is int else tuple(patch)
            count = 1 + (size[0] // patch[0]) * (size[1] // patch[1])
            estimate = self._estimate(opts, 0, 1, count)
            total_steps = 1
            if model.config.num_labels * 4 > opts["max_logits_bytes"]:
                raise ValueError("requested classifier logits exceed max_logits_bytes")
        else:
            ids, masks = self._text_inputs(prompt, opts)
            if family == "qwen2_5_vl" and has_image:
                from PIL import Image
                if self.processor is None:
                    raise ValueError("Qwen2.5-VL image tracing requires a local preprocessor_config.json image processor")
                raw_img, img_meta = read_bounded_image_bytes(
                    image_bytes if image_bytes is not None else image_path,
                    allowed_root=allowed_image_root,
                )
                with Image.open(io.BytesIO(raw_img)) as image:
                    image.load()
                    processed = self.processor(images=image.convert("RGB"), return_tensors="pt")
                pixels = processed["pixel_values"].to(dtype=next(model.model.visual.parameters()).dtype)
                image_grid_thw = processed["image_grid_thw"].to(dtype=torch.int64)
                merge_size = int(getattr(model.config.vision_config, "spatial_merge_size", 2))
                raw_patches = int(image_grid_thw.prod(dim=1).sum().item())
                n_visual = raw_patches // (merge_size * merge_size)
                image_token_id = int(model.config.image_token_id)
                existing_vis = int((ids == image_token_id).sum().item())
                if existing_vis == 0:
                    prefix_ids = []
                    if type(getattr(model.config, "vision_start_token_id", None)) is int:
                        prefix_ids.append(int(model.config.vision_start_token_id))
                    prefix_ids.extend([image_token_id] * n_visual)
                    if type(getattr(model.config, "vision_end_token_id", None)) is int:
                        prefix_ids.append(int(model.config.vision_end_token_id))
                    prefix = torch.tensor([prefix_ids], dtype=torch.int64)
                    ids = torch.cat((prefix, ids), dim=1)
                    masks = torch.cat((torch.ones_like(prefix), masks), dim=1)
                elif existing_vis != n_visual:
                    raise ValueError(
                        f"prompt contains {existing_vis} image tokens, but processed image requires {n_visual}"
                    )
                if ids.shape[1] > opts["max_input_tokens"]:
                    raise ValueError("image+text prompt exceeds max_input_tokens; no truncation was performed")
                mm_token_type_ids = build_mm_token_type_ids(ids, model.config)
                image_meta = {
                    **img_meta,
                    "image_grid_thw": image_grid_thw.tolist(),
                    "raw_patch_count": raw_patches,
                    "visual_token_count": n_visual,
                    "vision_layers": list(opts["vision_layers"]),
                    "capture_vision_merger": bool(opts["capture_vision_merger"]),
                }
            elif family == "qwen2_5_vl" and (opts["vision_layers"] or opts["capture_vision_merger"]):
                raise ValueError("vision_layers and capture_vision_merger require an image input")
            tokens = self.tokenizer.convert_ids_to_tokens(ids[0].tolist())
            total_steps = opts["max_new_tokens"] if family in CAUSAL_FAMILIES + ("t5",) else 1
            limit = getattr(text, "n_positions", getattr(text, "max_position_embeddings", None))
            required = ids.shape[1] + (total_steps - 1 if family in CAUSAL_FAMILIES else 0)
            if limit is not None and required > limit:
                raise ValueError("requested prompt/generation exceeds model position limit; no truncation was performed")
            if family == "distilbert":
                mask_id = self.tokenizer.mask_token_id
                if mask_id is None or not bool((ids == mask_id).any()):
                    raise ValueError(f"this masked-LM requires a mask token, for example {self.tokenizer.mask_token or '[MASK]'}")
            estimate = self._estimate(
                opts, ids.shape[1], total_steps,
                vision_patches=raw_patches, vision_merged_tokens=n_visual,
            )
            vocab = text.vocab_size
            logits_tokens = (ids.shape[1] + total_steps - 1 if family in CAUSAL_FAMILIES else total_steps if family == "t5" else ids.shape[1])
            if logits_tokens * vocab * 4 > opts["max_logits_bytes"]:
                raise ValueError("requested logits exceed max_logits_bytes")
        start = getattr(model.config, "decoder_start_token_id", None)
        if family == "t5" and (type(start) is not int or not 0 <= start < model.config.vocab_size):
            raise ValueError("T5 checkpoint needs a valid decoder_start_token_id")
        decoder = torch.tensor([[start]], dtype=torch.int64) if family == "t5" else None
        stop_reason, answer = "length", ""
        if self._device.type == "cuda":
            if family == "vit":
                logits_bytes = model.config.num_labels * 4
                input_bytes = pixels.numel() * pixels.element_size() * 2  # Upload + adapter private raw-bit clone.
            else:
                logits_bytes = logits_tokens * text.vocab_size * 4
                input_bytes = ((ids.numel() + total_steps) * 48 if family == "llama" else
                    (ids.numel() + total_steps) * 16 + (ids.numel() * 16 if family == "distilbert" else 0))
                if pixels is not None:
                    input_bytes += pixels.numel() * pixels.element_size() * 2 + (ids.numel() + total_steps) * 8
            incremental = (estimate["estimated_gpu_capture_transient_bytes"] + estimate["estimated_visible_workspace_bytes"]
                           + 4 * estimate["largest_selected_boundary_bytes"] + logits_bytes + input_bytes)
            estimate["cuda_logits_bytes"] = logits_bytes
            estimate["cuda_admission"] = _cuda_admit(self._device, incremental, self._active_cuda_limit)
        try:
            if self._device.type == "cuda":
                if pixels is not None:
                    pixels = pixels.to(self._device)
                if image_grid_thw is not None:
                    image_grid_thw = image_grid_thw.to(self._device)
                if mm_token_type_ids is not None:
                    mm_token_type_ids = mm_token_type_ids.to(self._device)
                if ids is not None:
                    ids = ids.to(self._device)
                    masks = masks.to(self._device)
                if decoder is not None:
                    decoder = decoder.to(self._device)
            for forward in range(total_steps):
                budget = {"max_events": opts["max_events"] - len(captures),
                          "max_trace_bytes": opts["max_trace_bytes"] - used_bytes}
                ident = f"{run_id}-{forward}"
                if scoped:
                    with self._active_adapter():
                        result = trace_decoder_causal_lm(model, family, ids, masks, run_id=ident,
                            layers=opts["layers"], modules=opts["targets"], **budget,
                            max_tensor_bytes=opts["max_tensor_bytes"], max_logits_bytes=opts["max_logits_bytes"],
                            pixel_values=pixels, image_grid_thw=image_grid_thw,
                            mm_token_type_ids=mm_token_type_ids,
                            vision_layers=opts["vision_layers"] if pixels is not None else (),
                            capture_vision_merger=opts["capture_vision_merger"] if pixels is not None else False)
                    output, records = result.output, result.events
                    if forward == 0 and result.token_spans is not None:
                        token_spans = result.token_spans
                elif family == "llama":
                    result = trace_llama_causal_lm(model, ids, masks, run_id=ident,
                        layers=opts["layers"], modules=opts["targets"], **budget,
                        max_tensor_bytes=opts["max_tensor_bytes"], max_logits_bytes=opts["max_logits_bytes"],
                        synchronous_cpu=self._device.type == "cpu")
                    output, records = result.output, result.events
                elif family == "gpt2":
                    with torch.inference_mode(), GPT2TraceSession(model, run_id=ident,
                            targets=opts["targets"], layers=opts["layers"], samples=None, tokens=None,
                            mode="direct", capture_device="cpu", **budget,
                            forward_context=GenerationContext(stage="forward", use_cache=False)) as trace:
                        output = model(input_ids=ids, attention_mask=masks, use_cache=False,
                                       output_attentions=False, output_hidden_states=False, return_dict=True)
                    records = trace.events
                elif family == "distilbert":
                    result = trace_distilbert_masked_lm(model, ids, masks, run_id=ident,
                        layers=opts["layers"], modules=opts["targets"], samples=(0,),
                        tokens=tuple(range(ids.shape[1])), **budget,
                        max_tensor_bytes=opts["max_tensor_bytes"], synchronous_cpu=self._device.type == "cpu")
                    output, records = result.output, result.events
                elif family == "t5":
                    points = [T5TracePoint(stack, layer, role, 0, token)
                        for stack, length in (("encoder", ids.shape[1]), ("decoder", decoder.shape[1]))
                        for layer in opts["layers"] if layer < len(getattr(model, stack).block)
                        for role in opts["targets"] for token in range(length)]
                    output, records = trace_t5_forward(model, input_ids=ids, attention_mask=masks,
                        decoder_input_ids=decoder, decoder_attention_mask=torch.ones_like(decoder),
                        points=points, run_id=ident, **budget,
                        max_tensor_bytes=opts["max_tensor_bytes"], max_input_tokens=opts["max_input_tokens"] + opts["max_new_tokens"],
                        max_logits_bytes=opts["max_logits_bytes"], synchronous_cpu=self._device.type == "cpu")
                else:
                    points = [ViTTracePoint(layer, role, 0, token) for layer in opts["layers"]
                              for role in opts["targets"] for token in range(count)]
                    result = trace_vit_classifier(model, pixels, points=points, run_id=ident, **budget,
                        max_tensor_bytes=opts["max_tensor_bytes"], max_logits_bytes=opts["max_logits_bytes"],
                        synchronous_cpu=self._device.type == "cpu")
                    output, records, image_meta = result.output, result.records, result.image_metadata
                if not bool(torch.isfinite(output.logits).all()):
                    raise ValueError("model produced nonfinite logits; no completed trace published")
                for record in records:
                    item = _capture(record, forward, len(captures))
                    used_bytes += item.value.numel() * item.value.element_size()
                    captures.append(item)
                if len(captures) > opts["max_events"] or used_bytes > opts["max_trace_bytes"]:
                    raise RuntimeError("adapter exceeded cumulative capture budget")
                step = {"app_forward_index": forward, "run_id": ident, "use_cache": False,
                        "execution": "one full uncached forward", "event_end": len(captures),
                        "input_token_ids": None if ids is None else ids[0].tolist(),
                        "input_attention_mask": None if masks is None else masks[0].tolist(),
                        "decoder_token_ids": None if decoder is None else decoder[0].tolist()}
                if mm_token_type_ids is not None:
                    step["mm_token_type_ids"] = mm_token_type_ids[0].tolist()
                if family in CAUSAL_FAMILIES + ("t5",):
                    logits = output.logits[0, -1]
                    next_id = int(logits.argmax())
                    scores, choices = torch.topk(logits, min(5, logits.numel()))
                    step["top_next_tokens"] = [{"token_id": int(i), "text": self.tokenizer.decode([int(i)]), "logit": float(s)} for i, s in zip(choices, scores)]
                    step["selected_token_id"] = next_id
                    del logits  # A last-row view otherwise retains the previous full logits allocation.
                    generated.append(next_id)
                    if family in CAUSAL_FAMILIES:
                        ids = torch.cat((ids, torch.tensor([[next_id]], dtype=torch.int64, device=self._device)), dim=1)
                        masks = (torch.cat((masks, torch.ones((1, 1), dtype=torch.int64, device=self._device)), dim=1)
                                 if family != "gpt2" else torch.ones_like(ids))
                        if mm_token_type_ids is not None:
                            mm_token_type_ids = torch.cat(
                                (mm_token_type_ids, torch.zeros((1, 1), dtype=torch.int64, device=self._device)), dim=1
                            )
                    else:
                        decoder = torch.cat((decoder, torch.tensor([[next_id]], dtype=torch.int64, device=self._device)), dim=1)
                    steps.append(step)
                    eos = text.eos_token_id
                    if next_id in (eos if isinstance(eos, list) else [eos]):
                        stop_reason = "eos"
                        break
                elif family == "distilbert":
                    filled = ids.clone()
                    predictions = []
                    for position in (ids[0] == self.tokenizer.mask_token_id).nonzero().flatten().tolist():
                        token = int(output.logits[0, position].argmax())
                        filled[0, position] = token
                        predictions.append({"position": position, "token_id": token, "text": self.tokenizer.decode([token])})
                    step["mask_predictions"] = predictions
                    answer = self.tokenizer.decode(filled[0].tolist(), skip_special_tokens=True)
                    stop_reason = "single masked-LM forward; masks predicted simultaneously"
                    steps.append(step)
                else:
                    probabilities = output.logits[0].softmax(dim=-1)
                    scores, labels = torch.topk(probabilities, min(5, probabilities.numel()))
                    step["classes"] = [{"class_id": int(i), "label": str(model.config.id2label.get(int(i), i)), "probability": float(s)} for i, s in zip(labels, scores)]
                    answer = step["classes"][0]["label"]
                    stop_reason = "single image-classification forward"
                    steps.append(step)
                del output, records, record
                if scoped or family in ("distilbert", "vit", "llama"):
                    del result
            if family in CAUSAL_FAMILIES + ("t5",):
                answer = self.tokenizer.decode(generated, skip_special_tokens=True)
            token_labels, token_labels_note = _token_labels(self.tokenizer, steps)
            input_modality = (
                "image_only" if family == "vit" else
                "image_text" if (family == "qwen2_5_vl" and pixels is not None) else
                "text_only"
            )
            return {"answer": answer, "task": self._info["task"], "events": captures,
                    "warning": self._info.get("warning"),
                    "adapter": None if adapter is None else self.adapters.record(adapter),
                    "token_labels": token_labels, "token_labels_note": token_labels_note,
                    "model": self.info(), "settings": {**opts, "targets": list(opts["targets"]), "layers": list(opts["layers"]), "vision_layers": list(opts["vision_layers"])},
                    "prompt": prompt if family != "vit" else None,
                    "input_modality": input_modality,
                    "visual_tracing": input_modality == "image_text",
                    "token_spans": token_spans,
                    "prompt_note": ("Image+text multimodal capture (visual patch tokens and text tokens tagged distinctly)" if input_modality == "image_text" else
                        "Plain text completion; no automatic chat template is applied" if family == "llama" or family in QWEN_FAMILIES else
                        "Text input used as supplied" if family != "vit" else "Text prompt is unused for image classification"),
                    "steps": steps, "tokens": tokens, "generated_token_ids": generated,
                    "stop_reason": stop_reason, "estimates": estimate, "image_metadata": image_meta,
                    "coverage": {"complete": True, "auto_all_supported": opts["targets"] == FAMILIES[family]["targets"] and opts["layers"] == tuple(self._info["layers"]),
                        "targets": list(opts["targets"]), "layers": list(opts["layers"]),
                        "selected_stack_layers": {stack: [layer for layer in opts["layers"] if layer < depth] for stack, depth in self._info["stack_layers"].items()},
                        "full_feature_vectors": True, "all_executed_token_positions": True,
                        "forward_count": len(steps), "captured_events": len(captures), "captured_bytes": used_bytes,
                        "scope": "Selected adapter boundary outputs only; not every graph node, attention matrix, or complete causal explanation. No capture reduction/truncation."}}
        except BaseException:
            captures.clear()
            # Do not assert that an adapter exception proved cleanup. Retain the
            # owner and refuse reuse/replacement until the app process restarts.
            self._quarantine()
            raise
