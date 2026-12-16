# Adapter-Scoped Jacobian Lens Fitting & Fingerprinting (Task #36)

`looking_glass.jacobian_lens`, `looking_glass.jacobian_sensitivity`, `looking_glass.app_runtime`,
`looking_glass.app_jlens`, `looking_glass.app_lens`, and `looking_glass.jlens_cli` now support
fitting, saving, loading, and applying Jacobian lenses inside `AdapterManager.applied(...)`
across all five supported text-decoder families (`gpt2`, `llama`, `qwen2`, `qwen3`, and
`qwen2_5_vl` text decoder only).

## Supported Estimator Modes

| `estimator_mode` | Entrypoint | Artifact / Report | Scope |
| --- | --- | --- | --- |
| `full_exact` | `jacobian_lens.prompt_jacobians`, `LensFit`, `app_jlens`, `jlens_cli` | `JacobianLens` (`layer.l` shaped `[width, width]`) | Full residual transport `J_l @ h` for every layer below the last |
| `selected_cotangent` | `jacobian_lens.prompt_cotangent_jacobians`, `LensFit(..., estimator_mode="selected_cotangent", cotangents=U)` | `JacobianLens` (`layer.l` shaped `[K, width]` + `cotangents` tensor) | Exact projected rows `U @ J_l` via `project_cotangents`; refuses full-width `transport()` |
| `second_moment` | `jacobian_sensitivity.evaluate_sensitivity(..., adapter_manager=..., adapter_id=..., adapter_scale=..., adapter_rank_slice=...)` | JSON report bound by composite fingerprint & `prompt_set_hash` | Streamed directional second moments `E[J_x^T diag(q) J_x]` without materializing dense `J` or `G` |

All three modes run inside `AdapterManager.applied(model, adapter_id, scale, rank_slice=...)`
with strict nested hook cleanup (`finally` removes block hooks before `AdapterManager.applied`
removes LoRA hooks and checks `count_forward_hooks`), keeping base and LoRA weights frozen,
preserving existing `.grad` buffers, and never accumulating gradients on base or LoRA tensors.
`AdapterManager.applied` also materializes non-inference hook views so autograd works even if
entered from `torch.inference_mode()`.

## Composite Fingerprinting & Backwards Compatibility

- **Base-fixed backwards compatibility:** For `lens_basis="base_fixed"`, `site="block_output"`,
  `estimator_mode="full_exact"` across all source layers, `composite_lens_fingerprint(...)`
  returns `model_fingerprint(model, family)` unchanged, so existing saved v1 base lenses under
  `looking-glass-lenses/` continue to load without migration.
- **Adapter-bound state fingerprint (`fingerprint`):** For adapted states (or non-default
  sites/estimators/cotangent bases), `composite_lens_fingerprint(...)` hashes:
  1. `base_fingerprint` (base text-decoder weights),
  2. `family`, `layer_count`, `width`,
  3. `lens_basis` (`"adapted"`),
  4. `adapter_id` and `adapter_weights_hash` (`AdapterManager.weights_hash(adapter_id)` over sorted target paths, shapes, multipliers, and float32 `A`/`B` bytes),
  5. canonical `adapter_scale` (IEEE-754 float64 bits, `-0.0` normalized to `0.0`),
  6. optional `adapter_rank_slice` (`[start, end]`),
  7. `site` (`"block_output"`), `source_layers`, `estimator_mode`, and `cotangent_basis_hash` (when `selected_cotangent`).
- **Artifact provenance fingerprint (`artifact_fingerprint`):** Adds `prompt_set_hash`
  (`prompt_set_digest` over the exact fitted prompts and `skip_first`/`max_tokens`) on top of
  the state fingerprint. `JacobianLens.load()` recomputes and validates both `fingerprint` and
  `artifact_fingerprint`, rejecting any tampered or incomplete adapted header.
  - For `estimator_mode="second_moment"`, `evaluate_sensitivity` also computes a split-aware
    `prompt_set_hash` (distinguishing `calibration` vs `heldout` split membership and normalized
    per-split weights) and `second_moment_spec_hash` (covering split membership, `directions`,
    `output_indices`, and `output_weights`) and folds `second_moment_spec_hash` into
    `artifact_fingerprint`. `full_exact` and `selected_cotangent` hashes are unchanged.
- **Adapter ID matching between CLI and Web App:** Because `adapter_id` is part of the
  composite fingerprint, loading the same adapter under two different IDs (for example, a local
  directory name in `jlens_cli` vs a Hugging Face repo/subfolder name in the app) produces
  different fingerprints. Pass `--adapter-id <id>` to `jlens_cli` matching the app's adapter ID
  when fitting lenses for reuse in the web app.

## Strict Basis Binding & Explicit Cross-Basis Policy

- `jacobian_lens.verify_lens_binding(lens_or_report, expected_identity, allow_cross_basis=False)`
  always enforces same base model (`base_fingerprint`, `family`, `layer_count`, `width`,
  `modality_scope`, `site`, `estimator_mode`, and `cotangent_basis_hash`).
- By default (`allow_cross_basis=False`), any mismatch in `lens_basis`, `adapter_id`,
  `adapter_weights_hash`, `adapter_scale`, or `adapter_rank_slice` raises `ValueError`.
  Base-fixed lenses are never silently applied to adapted captures, and adapted lenses are
  never silently reused across different adapters, reloaded weights, scales, or rank slices.
- Cross-basis projection (for example, comparing adapted residuals in a base-fixed J-lens
  basis) is permitted only when `allow_cross_basis=True` is explicitly requested on the same
  base model, and is explicitly labeled (`cross_basis: true`, `basis_binding.basis_match:
  "cross_basis"`, and a prominent `CROSS-BASIS PROJECTION` warning in `scope`).
- Importing external Anthropic `jlens` reference files (`app_jlens.import_file`) remains
  restricted to `base_fixed` states because external reference files carry no LoRA provenance.
- **Double-application & foreign-hook guards:**
  - Whenever `adapter_id` is supplied to `prompt_jacobians`, `prompt_cotangent_jacobians`, or
    `evaluate_sensitivity`, the preflight check raises `ValueError` if `count_forward_hooks(model) > 0`
    so an adapter is never double-applied on top of an active `AdapterManager.applied(...)` or
    foreign hook context.
  - `evaluate_sensitivity` checks `count_forward_hooks(model)` when called without an explicit
    `adapter_manager`/`adapter_id`: if foreign hooks are already active on the model, the report
    is labeled `lens_basis: "external_hooks_unverified"` (`external_hooks_present: true`) with
    `fingerprint: null` and `artifact_fingerprint: null` (keeping `base_fingerprint`), and
    `verify_lens_binding` always rejects `external_hooks_unverified` reports even when
    `allow_cross_basis=True`.
  - Low-level `prompt_jacobians` and `prompt_cotangent_jacobians` called *without* `adapter_id`
    still execute under whatever hooks are currently attached to the model and return raw
    `(matrices, valid_count)` tuples without provenance metadata; callers passing those outputs
    into a `base_fixed` `LensFit` must ensure `count_forward_hooks(model) == 0` first.

## CLI Usage (Local Files Only)

```powershell
.\.venv\Scripts\python.exe -m looking_glass.jlens_cli `
  --checkpoint .\path\to\model `
  --adapter .\path\to\lora_adapter `
  --adapter-scale 1.0 `
  --adapter-rank-slice 0:4
```

## Offline Validation

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_jacobian_lens_adapter.py -q
```

No checkpoints, downloads, credentials, or GPU work are required for offline validation.
A fitted adapted Jacobian lens remains a local linear readout averaged over text prompts
(and text-decoder-only on Qwen2.5-VL); it does not establish causal completeness or
behavioral equivalence without separate held-out intervention/behavioral evaluation.
