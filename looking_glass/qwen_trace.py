"""Decoder-only capture engine shared by Qwen2/Qwen3/Qwen2.5-VL/Qwen3-VL text and adapter comparisons.

Every hook this module installs lives inside one ``try/finally`` context.  The
strict GPT-2/Llama tracers keep refusing pre-existing hooks; this engine is used
where scoped LoRA hooks, reduced precision or the Qwen layouts need support.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
import stat

import torch

from .trace_schema import GenerationContext, RunIdentity, TraceEvent
from .transformer_localization import TensorObservation

QWEN_VL_FAMILIES = ("qwen2_5_vl", "qwen3_vl")
QWEN_FAMILIES = ("qwen2", "qwen3") + QWEN_VL_FAMILIES
DECODER_FAMILIES = ("gpt2", "llama") + QWEN_FAMILIES
ROLES = ("attention", "mlp", "block")
VISUAL_ROLES = ("vision_block", "vision_merger")
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
ALLOWED_IMAGE_FORMATS = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "WEBP": "image/webp",
    "BMP": "image/bmp",
}
_CLASSES = {"gpt2": "GPT2LMHeadModel", "llama": "LlamaForCausalLM", "qwen2": "Qwen2ForCausalLM",
            "qwen3": "Qwen3ForCausalLM", "qwen2_5_vl": "Qwen2_5_VLForConditionalGeneration",
            "qwen3_vl": "Qwen3VLForConditionalGeneration"}


@dataclass(frozen=True)
class DecoderLayout:
    family: str
    blocks: torch.nn.ModuleList
    prefix: str          # module path of the block list
    final_norm: torch.nn.Module
    lm_head: torch.nn.Module
    norm_path: str
    attention_name: str
    hidden_size: int
    vocab_size: int
    max_positions: int
    decoder: torch.nn.Module

    @property
    def decoder_path(self):
        return self.prefix.rsplit(".", 1)[0]

    def path(self, layer, role):
        base = f"{self.prefix}.{layer}"
        return base + {"attention": "." + self.attention_name, "mlp": ".mlp", "block": ""}[role]

    def kind(self, role):
        if self.family == "gpt2":
            return "attn" if role == "attention" else role
        return f"{self.family}_{role}"


@dataclass(frozen=True)
class DecoderTraceResult:
    output: object
    events: tuple
    tensor_bytes: int
    token_spans: dict | None = None
    modality: str = "text_only"


def read_bounded_image_bytes(source, *, allowed_root=None, max_bytes=MAX_IMAGE_BYTES, max_pixels=MAX_IMAGE_PIXELS):
    """Read and validate an image from raw bytes or a local file with strict path/MIME/size bounds."""
    from PIL import Image, UnidentifiedImageError

    if type(max_bytes) is not int or not 1 <= max_bytes <= MAX_IMAGE_BYTES:
        raise ValueError(f"max_bytes must be an integer from 1 to {MAX_IMAGE_BYTES}")
    if type(max_pixels) is not int or not 1 <= max_pixels <= MAX_IMAGE_PIXELS:
        raise ValueError(f"max_pixels must be an integer from 1 to {MAX_IMAGE_PIXELS}")

    source_path = None
    if isinstance(source, (str, Path)):
        raw_path = Path(source).expanduser()
        if not raw_path.exists():
            raise ValueError("image file does not exist")
        resolved = raw_path.resolve(strict=True)
        if allowed_root is not None:
            root = Path(allowed_root).expanduser().resolve(strict=True)
            if not resolved.is_relative_to(root):
                raise ValueError("image path escapes the allowed stimulus root")
        info = resolved.stat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("image path must be an ordinary regular file")
        if info.st_size <= 0 or info.st_size > max_bytes:
            raise ValueError(f"image file must be between 1 and {max_bytes} bytes")
        with resolved.open("rb") as handle:
            raw_bytes = handle.read(max_bytes + 1)
        if not raw_bytes or len(raw_bytes) > max_bytes:
            raise ValueError(f"image file exceeds the {max_bytes}-byte limit")
        source_path = str(resolved)
    elif type(source) is bytes:
        if not source or len(source) > max_bytes:
            raise ValueError(f"image bytes must be nonempty and at most {max_bytes} bytes")
        raw_bytes = source
    else:
        raise ValueError("image source must be bytes or a local file path")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            fmt = (img.format or "").upper()
            if fmt not in ALLOWED_IMAGE_FORMATS:
                raise ValueError("unsupported image format; only PNG, JPEG, WEBP and BMP are allowed")
            width, height = int(img.width), int(img.height)
            if width <= 0 or height <= 0 or width * height > max_pixels:
                raise ValueError(f"image dimensions exceed the {max_pixels}-pixel limit")
            img.verify()
    except ValueError:
        raise
    except Image.DecompressionBombError as exc:
        raise ValueError(f"image dimensions exceed the {max_pixels}-pixel limit") from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError("image payload is unreadable or corrupted") from exc

    metadata = {
        "format": fmt,
        "mime": ALLOWED_IMAGE_FORMATS[fmt],
        "width": width,
        "height": height,
        "bytes": len(raw_bytes),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
    }
    if source_path is not None:
        metadata["path"] = source_path
    return raw_bytes, metadata


def visual_token_spans(input_ids, config):
    """Tag each token position as ``visual_patch``, ``vision_special``, or ``text``."""
    if isinstance(input_ids, torch.Tensor):
        ids = input_ids[0].tolist() if input_ids.ndim == 2 else input_ids.tolist()
    else:
        ids = [int(x) for x in input_ids]
    image_id = getattr(config, "image_token_id", None)
    video_id = getattr(config, "video_token_id", None)
    patch_ids = {x for x in (image_id, video_id) if type(x) is int and x >= 0}
    special_ids = {
        x for x in (
            getattr(config, "vision_start_token_id", None),
            getattr(config, "vision_end_token_id", None),
        )
        if type(x) is int and x >= 0
    }
    visual_indices, special_indices, text_indices = [], [], []
    spans = []
    for idx, tok in enumerate(ids):
        if tok in patch_ids:
            kind = "visual_patch"
            visual_indices.append(idx)
        elif tok in special_ids:
            kind = "vision_special"
            special_indices.append(idx)
        else:
            kind = "text"
            text_indices.append(idx)
        if spans and spans[-1]["kind"] == kind:
            spans[-1]["end"] = idx + 1
            spans[-1]["length"] = spans[-1]["end"] - spans[-1]["start"]
        else:
            spans.append({"kind": kind, "start": idx, "end": idx + 1, "length": 1})
    return {
        "total_tokens": len(ids),
        "visual_patch_count": len(visual_indices),
        "vision_special_count": len(special_indices),
        "text_token_count": len(text_indices),
        "visual_patch_indices": visual_indices,
        "vision_special_indices": special_indices,
        "text_token_indices": text_indices,
        "spans": spans,
    }


def build_mm_token_type_ids(input_ids, config, *, include_video=False):
    """Build per-token modality IDs (0=text, 1=image, 2=video) for Qwen VL 3D M-RoPE."""
    mm = torch.zeros_like(input_ids, dtype=torch.int64)
    image_id = getattr(config, "image_token_id", None)
    if type(image_id) is int and image_id >= 0:
        mm[input_ids == image_id] = 1
    if include_video:
        video_id = getattr(config, "video_token_id", None)
        if type(video_id) is int and video_id >= 0:
            mm[input_ids == video_id] = 2
    return mm


def _qwen2_5_vl_vision_reverse_indices(visual, image_grid_thw):
    """Return CPU ``reverse_indices`` inverting Qwen2.5-VL window-attention permutation."""
    if hasattr(visual, "get_window_index"):
        window_index, _ = visual.get_window_index(image_grid_thw)
    else:
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import get_vision_window_index
        window_index, _ = get_vision_window_index(
            image_grid_thw,
            spatial_merge_size=int(visual.spatial_merge_size),
            window_size=int(visual.window_size),
            patch_size=int(visual.patch_size),
        )
    return torch.argsort(window_index).to(device="cpu", dtype=torch.int64)


def text_config(config):
    """Qwen2.5-VL and Qwen3-VL nest the decoder fields; other supported families are flat."""
    return config.text_config if getattr(config, "model_type", None) in QWEN_VL_FAMILIES else config


def decoder_layout(model, family):
    if family not in _CLASSES:
        raise ValueError("This feature supports GPT-2, Llama, Qwen2, Qwen3, Qwen2.5-VL and Qwen3-VL text decoders only")
    if type(model).__name__ != _CLASSES[family]:
        raise TypeError(f"model must be a standard {_CLASSES[family]}")
    config = text_config(model.config)
    if family == "gpt2":
        core, prefix, norm, name = model.transformer, "transformer.h", "ln_f", "attn"
        blocks = core.h
    elif family in QWEN_VL_FAMILIES:
        core, prefix, norm, name = model.model.language_model, "model.language_model.layers", "norm", "self_attn"
        blocks = core.layers
    else:
        core, prefix, norm, name = model.model, "model.layers", "norm", "self_attn"
        blocks = core.layers
    norm_path = prefix.rsplit(".", 1)[0] + "." + norm
    return DecoderLayout(family, blocks, prefix, getattr(core, norm), model.lm_head, norm_path, name,
                         int(config.hidden_size), int(config.vocab_size), int(config.max_position_embeddings),
                         core)


def count_forward_hooks(model):
    """Forward and pre-forward hooks on every module, plus process-global ones."""
    total = sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())
    g = torch.nn.modules.module
    return total + len(g._global_forward_hooks) + len(g._global_forward_pre_hooks)


def validate_qwen_config(config):
    """Reject unsupported geometry/RoPE from raw config.json before loading weights."""
    family = config.get("model_type")
    values = config.get("text_config") if family in QWEN_VL_FAMILIES and type(config.get("text_config")) is dict else config
    for key in ("hidden_size", "num_attention_heads", "num_hidden_layers", "intermediate_size", "vocab_size", "max_position_embeddings"):
        value = values.get(key, config.get(key))
        if type(value) is not int or value <= 0:
            raise ValueError(f"Qwen {key} must be a positive integer")
    heads = values.get("num_attention_heads", config.get("num_attention_heads"))
    kv = values.get("num_key_value_heads", config.get("num_key_value_heads")) or heads
    if type(kv) is not int or kv <= 0 or heads % kv:
        raise ValueError("unsupported Qwen attention/GQA head geometry")
    if values.get("num_hidden_layers", config.get("num_hidden_layers")) > 256:
        raise ValueError("num_hidden_layers must be a positive integer <= 256")
    for rope in (values.get("rope_parameters"), values.get("rope_scaling"), config.get("rope_scaling")):
        if rope is None:
            continue
        if type(rope) is not dict or rope.get("rope_type", rope.get("type", "default")) not in ("default", "mrope"):
            raise ValueError("Qwen RoPE requires the default (or Qwen VL mrope) type; scaled variants are unsupported")


def capture_tensor(output):
    """Return (tensor, selector) for a boundary that yields a tensor or a tuple."""
    if type(output) is tuple:
        return output[0], (0,)
    return output, ()


def replace_tensor(output, tensor):
    return (tensor,) + output[1:] if type(output) is tuple else tensor


@contextmanager
def boundary_hooks(model, hooks):
    """Install ``[(module_path, forward_hook)]`` and guarantee their removal."""
    before, handles = count_forward_hooks(model), []
    try:
        for path, hook in hooks:
            handles.append(model.get_submodule(path).register_forward_hook(hook))
        yield
    finally:
        for handle in reversed(handles):
            handle.remove()
        if count_forward_hooks(model) != before:
            raise RuntimeError("forward hook cleanup failed; restart the local app")


def decoder_forward(model, input_ids, attention_mask, *, last_only=False, use_cache=False, past=None,
                    pixel_values=None, image_grid_thw=None, mm_token_type_ids=None):
    kwargs = dict(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache, past_key_values=past,
                  logits_to_keep=1 if last_only else 0, output_attentions=False, output_hidden_states=False,
                  return_dict=True)
    if pixel_values is not None:
        kwargs["pixel_values"] = pixel_values
    if image_grid_thw is not None:
        kwargs["image_grid_thw"] = image_grid_thw
    if mm_token_type_ids is None and (pixel_values is not None or image_grid_thw is not None):
        mm_token_type_ids = build_mm_token_type_ids(input_ids, model.config)
    if mm_token_type_ids is not None:
        kwargs["mm_token_type_ids"] = mm_token_type_ids
    return model(**kwargs)


def _positive(name, value):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be positive integer")


def trace_decoder_causal_lm(model, family, input_ids, attention_mask, *, run_id, layers=(0,), modules=ROLES,
                            max_events=128, max_trace_bytes=16 * 1024**2, max_tensor_bytes=16 * 1024**2,
                            max_logits_bytes=64 * 1024**2, pixel_values=None, image_grid_thw=None,
                            mm_token_type_ids=None, vision_layers=(), capture_vision_merger=False):
    """One uncached forward; each selected boundary retains its full output as float32.

    Reduced-precision values widen to float32 exactly.  LoRA hooks, if any, are
    installed by the caller's ``AdapterManager.applied`` scope.  Optional image
    inputs and vision-encoder/projector hooks are supported for ``qwen2_5_vl``
    only, keeping text-only captures and image+text captures distinctly labeled.
    """
    layout = decoder_layout(model, family)
    for name, value in (("max_events", max_events), ("max_trace_bytes", max_trace_bytes),
                        ("max_tensor_bytes", max_tensor_bytes), ("max_logits_bytes", max_logits_bytes)):
        _positive(name, value)
    identity = RunIdentity(run_id)
    if any(m.training for m in model.modules()):
        raise ValueError("eval mode is required")
    if (type(layers) not in (tuple, list) or not layers or len(set(layers)) != len(layers)
            or any(type(x) is not int or not 0 <= x < len(layout.blocks) for x in layers)):
        raise ValueError("layers must be distinct valid layer indices")
    modules = tuple("attention" if x == "attn" else x for x in modules)
    if not modules or any(x not in ROLES for x in modules) or len(set(modules)) != len(modules):
        raise ValueError("modules must be distinct supported boundary names")
    if type(capture_vision_merger) is not bool:
        raise ValueError("capture_vision_merger must be a boolean")
    if type(vision_layers) not in (tuple, list):
        raise ValueError("vision_layers must be a tuple or list of valid vision block indices")
    vision_layers = tuple(vision_layers)
    multimodal = pixel_values is not None or image_grid_thw is not None
    if (multimodal or vision_layers or capture_vision_merger or mm_token_type_ids is not None) and family != "qwen2_5_vl":
        raise ValueError("image-input and vision-projector tracing is supported for qwen2_5_vl only")
    if (vision_layers or capture_vision_merger or mm_token_type_ids is not None) and not multimodal:
        raise ValueError("vision_layers, capture_vision_merger and mm_token_type_ids require image inputs (pixel_values and image_grid_thw)")

    device = layout.lm_head.weight.device
    for name, value in (("input_ids", input_ids), ("attention_mask", attention_mask)):
        if (type(value) is not torch.Tensor or value.device != device or value.dtype != torch.int64
                or value.ndim != 2 or not value.numel()):
            raise ValueError(f"{name} must be a nonempty same-device int64 matrix")
    batch, length = input_ids.shape
    if (attention_mask.shape != input_ids.shape or length > layout.max_positions
            or not bool(((attention_mask == 0) | (attention_mask == 1)).all())
            or not bool(((input_ids >= 0) & (input_ids < layout.vocab_size)).all())):
        raise ValueError("invalid IDs/mask or sequence exceeds position limit")

    vision_points = []
    vision_bytes = 0
    vision_reverse_indices = None
    spatial_merge_unit = 1
    raw_patches = 0
    merged_tokens = 0
    if multimodal:
        if pixel_values is None or image_grid_thw is None:
            raise ValueError("both pixel_values and image_grid_thw are required for image+text tracing")
        if (type(pixel_values) is not torch.Tensor or pixel_values.device != device
                or not pixel_values.is_floating_point() or pixel_values.ndim != 2 or not pixel_values.numel()
                or not bool(torch.isfinite(pixel_values).all())):
            raise ValueError("pixel_values must be a finite nonempty same-device 2D floating tensor")
        if (type(image_grid_thw) is not torch.Tensor or image_grid_thw.device != device
                or image_grid_thw.dtype != torch.int64 or image_grid_thw.ndim != 2
                or image_grid_thw.shape[1] != 3 or not image_grid_thw.numel()
                or not bool((image_grid_thw > 0).all())):
            raise ValueError("image_grid_thw must be a positive same-device int64 (N, 3) tensor")
        visual = model.model.visual
        vblocks = visual.blocks
        if len(set(vision_layers)) != len(vision_layers) or any(
                type(x) is not int or not 0 <= x < len(vblocks) for x in vision_layers):
            raise ValueError("vision_layers must be distinct valid vision-block indices")
        merge_size = int(getattr(model.config.vision_config, "spatial_merge_size", 2))
        spatial_merge_unit = merge_size * merge_size
        raw_patches = int(image_grid_thw.prod(dim=1).sum().item())
        if pixel_values.shape[0] != raw_patches:
            raise ValueError("pixel_values row count does not match image_grid_thw patch count")
        if raw_patches % spatial_merge_unit != 0:
            raise ValueError("image_grid_thw patch count must be divisible by spatial_merge_size^2")
        merged_tokens = raw_patches // spatial_merge_unit
        image_token_id = getattr(model.config, "image_token_id", None)
        if type(image_token_id) is int and image_token_id >= 0:
            actual_image_tokens = int((input_ids == image_token_id).sum().item())
            if actual_image_tokens != merged_tokens:
                raise ValueError(
                    f"input_ids has {actual_image_tokens} image tokens, expected {merged_tokens} from image_grid_thw"
                )
        if mm_token_type_ids is None:
            mm_token_type_ids = build_mm_token_type_ids(input_ids, model.config)
        else:
            if (type(mm_token_type_ids) is not torch.Tensor or mm_token_type_ids.device != device
                    or mm_token_type_ids.dtype not in (torch.int64, torch.int32)
                    or mm_token_type_ids.shape != input_ids.shape
                    or not bool(((mm_token_type_ids >= 0) & (mm_token_type_ids <= 2)).all())):
                raise ValueError("mm_token_type_ids must be a same-device integer matrix matching input_ids with values in {0, 1, 2}")
            mm_img_count = int((mm_token_type_ids == 1).sum().item())
            if mm_img_count != merged_tokens:
                raise ValueError(
                    f"mm_token_type_ids marks {mm_img_count} image tokens, expected {merged_tokens} from image_grid_thw"
                )
        if vision_layers or capture_vision_merger:
            vision_reverse_indices = _qwen2_5_vl_vision_reverse_indices(visual, image_grid_thw)
        v_hidden = int(model.config.vision_config.hidden_size)
        v_out_hidden = int(getattr(model.config.vision_config, "out_hidden_size", layout.hidden_size))
        for v_layer in sorted(vision_layers):
            v_size = raw_patches * v_hidden * 4
            if v_size > max_tensor_bytes:
                raise ValueError("vision capture tensor exceeds max_tensor_bytes")
            vision_points.append(("vision_block", v_layer, f"model.visual.blocks.{v_layer}", (raw_patches, v_hidden)))
            vision_bytes += v_size
        if capture_vision_merger:
            m_size = merged_tokens * v_out_hidden * 4
            if m_size > max_tensor_bytes:
                raise ValueError("vision merger tensor exceeds max_tensor_bytes")
            vision_points.append(("vision_merger", None, "model.visual.merger", (merged_tokens, v_out_hidden)))
            vision_bytes += m_size

    size = batch * length * layout.hidden_size * 4
    points = [(layer, role) for layer in sorted(layers) for role in ROLES if role in modules]
    total_events = len(points) + len(vision_points)
    total_bytes = len(points) * size + vision_bytes
    if total_events > max_events or total_bytes > max_trace_bytes or size > max_tensor_bytes:
        raise ValueError("capture budget exceeded")
    if batch * length * layout.vocab_size * 4 > max_logits_bytes:
        raise ValueError("input/logit byte budget exceeded")
    saved = {}

    def recorder(key, expected_shape):
        def hook(_module, _inputs, output):
            value, selector = capture_tensor(output)
            if key in saved:
                raise RuntimeError("selected module ran more than once in one forward")
            if tuple(value.shape) != expected_shape:
                raise RuntimeError(f"unexpected boundary shape {tuple(value.shape)}, expected {expected_shape}")
            saved[key] = (value.detach().to("cpu", torch.float32, copy=True), selector, str(value.dtype))
        return hook

    hook_specs = [(layout.path(*p), recorder(("decoder", p), (batch, length, layout.hidden_size))) for p in points]
    for v_role, v_layer, v_path, v_shape in vision_points:
        hook_specs.append((v_path, recorder((v_role, v_layer), v_shape)))

    with torch.inference_mode(), boundary_hooks(model, hook_specs):
        output = decoder_forward(model, input_ids, attention_mask,
                                 pixel_values=pixel_values, image_grid_thw=image_grid_thw,
                                 mm_token_type_ids=mm_token_type_ids)
    if not bool(torch.isfinite(output.logits).all()):
        raise ValueError("model produced nonfinite logits; no completed trace published")
    if len(saved) != total_events:
        raise RuntimeError("missing decoder or vision capture")

    records = []
    seq = 0
    for v_role, v_layer, v_path, _v_shape in vision_points:
        value, selector, dtype = saved[(v_role, v_layer)]
        if not bool(torch.isfinite(value).all()):
            raise ValueError("model produced nonfinite vision activations; no completed trace published")
        # Restore canonical spatial/image-token order (undoing Qwen2.5-VL window-attention shuffle).
        if vision_reverse_indices is not None:
            if v_role == "vision_merger":
                value = value[vision_reverse_indices, :].contiguous()
            elif v_role == "vision_block":
                value = (
                    value.reshape(merged_tokens, spatial_merge_unit, -1)[vision_reverse_indices, :, :]
                    .reshape(raw_patches, -1)
                    .contiguous()
                )
        event = TraceEvent(
            identity=identity, sequence=seq, forward_index=0, module_path=v_path,
            module_kind=f"{family}_{v_role}", layer_index=v_layer, invocation=0, output_path=selector,
            shape=tuple(value.shape), dtype=dtype, device=str(device), capture_mode="direct",
            batch_positions=None, token_positions=tuple(range(value.shape[0])), batch_axis=None, token_axis=0,
            generation=GenerationContext(stage="forward", use_cache=False), saved_shape=tuple(value.shape),
            saved_dtype=str(value.dtype), saved_device="cpu",
        )
        records.append(TensorObservation(event, value))
        seq += 1

    for layer, role in points:
        value, selector, dtype = saved[("decoder", (layer, role))]
        if not bool(torch.isfinite(value).all()):
            raise ValueError("model produced nonfinite activations; no completed trace published")
        event = TraceEvent(identity=identity, sequence=seq, forward_index=0, module_path=layout.path(layer, role),
            module_kind=layout.kind(role), layer_index=layer, invocation=0, output_path=selector,
            shape=tuple(value.shape), dtype=dtype, device=str(device), capture_mode="direct",
            batch_positions=tuple(range(batch)), token_positions=tuple(range(length)), batch_axis=0, token_axis=1,
            generation=GenerationContext(stage="forward", use_cache=False), saved_shape=tuple(value.shape),
            saved_dtype=str(value.dtype), saved_device="cpu")
        records.append(TensorObservation(event, value))
        seq += 1

    spans = visual_token_spans(input_ids[0], model.config) if multimodal else None
    return DecoderTraceResult(output, tuple(records), total_bytes,
                              token_spans=spans, modality="image_text" if multimodal else "text_only")
