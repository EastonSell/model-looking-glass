# Qwen2, Qwen3 and Qwen2.5-VL Text-Decoder Jacobian Lens Support (Task #15)

`looking_glass.jacobian_lens` now supports five causal text-decoder families through
the shared `looking_glass.qwen_trace.decoder_layout` abstraction:

| Family | Model class | Text decoder (`decoder_path`) | Block list (`block_prefix`) | Text decoder | Visual tokens |
| --- | --- | --- | --- | --- | --- |
| `gpt2` | `GPT2LMHeadModel` | `transformer` | `transformer.h` | Supported | Not supported |
| `llama` | `LlamaForCausalLM` | `model` | `model.layers` | Supported | Not supported |
| `qwen2` | `Qwen2ForCausalLM` | `model` | `model.layers` | Supported | Not supported |
| `qwen3` | `Qwen3ForCausalLM` | `model` | `model.layers` | Supported | Not supported |
| `qwen2_5_vl` | `Qwen2_5_VLForConditionalGeneration` | `model.language_model` | `model.language_model.layers` | Supported | Not supported |

## Text-Decoder vs Visual-Token Scope

- `jacobian_lens.TEXT_DECODER_FAMILIES` lists the five supported text decoders;
  `jacobian_lens.VISUAL_TOKEN_FAMILIES` is empty (`()`).
- `jacobian_lens.modality_support(family)` returns explicit metadata separating
  `text_decoder_supported: True` from `visual_tokens_supported: False`, with
  `modality_scope: "text_decoder_only"` and the resolved `decoder_path` / `block_prefix`.
- For `qwen2_5_vl`, `decoder_stack` and `prompt_jacobians` operate exclusively on
  the nested `model.model.language_model` text decoder. The vision encoder
  (`model.model.visual`), multimodal projector (`visual.merger`), image inputs, and
  visual-token positions are never traced, fingerprinted, or differentiated.
  `prompt_jacobians` also explicitly rejects prompts containing Qwen2.5-VL's
  configured `image_token_id`, `video_token_id`, `vision_start_token_id`, or
  `vision_end_token_id` placeholders so visual placeholders are never silently
  treated as plain text tokens. Visual-token and image-input tracing remains a
  separate task (#42).
- App-level Jacobian lens fitting/readout continues to require Capture mode with
  `float32` weights (and base weights with no active LoRA adapter until Task #36).

## Backwards Compatibility & Fingerprint-Bound Metadata

- `FORMAT = "model-looking-glass-jacobian-lens-v1"` and the `model_fingerprint`
  SHA-256 hash definition are unchanged, so GPT-2 and Llama fingerprints remain
  bit-for-bit identical to prior versions.
- Saved safetensors lens headers now record `modality_scope="text_decoder_only"`,
  `text_decoder_supported="true"`, `visual_tokens_supported="false"`, and `decoder_path`.
- Legacy v1 safetensors lenses saved without those additive keys continue to load
  cleanly; files declaring unsupported families, mismatched `decoder_path`, or
  `visual_tokens_supported="true"` are rejected on load.
- `LocalModelRuntime.jacobian_prompts` and `jacobian_fit_prompt` resolve `vocab_size`
  and context limits through `qwen_trace.text_config`, supporting Qwen2.5-VL's nested
  `text_config`.
- App-level Jacobian lens readouts still require base weights (no active LoRA adapter);
  adapter-scoped Jacobian lens fitting and adapter-bound fingerprinting belong to Task #36.

## Validation & Limitations

Run the offline tiny-model CPU verification suite (no checkpoints, downloads, API keys,
or GPU work):

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_jacobian_lens_qwen.py -q
```

Tests verify `decoder_stack`/`decoder_layout` indexing across all five families,
proving `model.model.visual` is never invoked on Qwen2.5-VL, exact legacy GPT-2/Llama
fingerprints, multi-layer output shapes and `dim_batch` consistency, exact selected
directional derivatives and central finite-difference agreement, streaming Task #11
sensitivity agreement on Qwen2/Qwen3/Qwen2.5-VL, zero leaked hooks and preserved
base/adapter tensors and `.grad` buffers across normal/forward-failure/backward-failure
paths, legacy/tampered safetensors header validation, and end-to-end `AppState` +
`app_jlens` + `app_lens` CPU roundtrips.

A fitted Jacobian lens is a local linear readout averaged over text prompts; it does
not establish causal mechanism, behavioral silence, or multimodal/visual-token coverage.
