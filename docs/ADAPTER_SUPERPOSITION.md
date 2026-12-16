# Multi-Adapter Algebraic Superposition & Non-Additivity Diagnostics (Task #34)

`looking_glass.app_adapters`, `looking_glass.adapter_superposition`, `looking_glass.app_compare`,
`looking_glass.app_distill`, and the Compare/Observatory UI support composing $k \ge 2$ loaded LoRA
adapters simultaneously on the same base model with signed scalar weights
$[(\text{adapter\_id}_i, \alpha_i[, \text{rank\_slice}_i])]_{i=1}^k$, without mutating base or
adapter weights.

## Hook Composition & Exact Arithmetic

- `AdapterManager.applied(model, recipe)` and `AdapterManager.applied_many(model, recipe)` accept
  $1 \dots 8$ terms (`(adapter_id, scale[, rank_slice])` or `{"adapter_id", "scale", "rank_slice"}`).
- Before installing hooks, `applied_many` validates every term against the loaded model and merges
  terms sharing the same `(weights_hash, rank_slice)` (including repeated `(adapter_id, rank_slice)`
  terms and identical-weight twins) using `math.fsum`. Any merged group whose net scale satisfies
  $|\sum_j \alpha_j| \le 10^{-15} \sum_j |\alpha_j|$ is dropped as exact zero, so cancelling recipes
  such as $A - A$, $A + B - A - B$, and $0.1A + 0.2A - 0.3A$ leave 0 hook contributions and match
  the unadapted base model bitwise.
- Remaining terms targeting the same linear module are accumulated in **float32** in deterministic
  key order inside a single combined forward hook per touched module before casting once to the
  module's output dtype:
  $$\Delta y = \sum_{i} (\alpha_i \cdot m_i) \cdot (x_{\text{fp32}} A_i^T) B_i^T, \qquad y' = y + \operatorname{cast}(\Delta y).$$
- Dense $\Delta W$ matrices are never formed ($O(r \cdot d)$ memory).
- Zero-scale terms install no hook contribution. All hooks are removed in reverse order on both
  normal and error exits with `count_forward_hooks(model) == before` asserted.
- `AdapterManager.recipe_weights_hash(terms)` sorts normalized term tuples before hashing, so
  order-permuted recipes (e.g. $A - B$ and $-B + A$) produce identical hashes.

## Non-Additivity, Scale-Nonlinearity & Cross-Adapter Interaction Diagnostics

- **Python API:** `looking_glass.adapter_superposition.evaluate_superposition(model, family, input_ids, adapter_manager, recipe, ...)`
- **Loopback API:** `POST /api/compare/superposition` (also integrated as a `Superposition (α·A + β·B)` tab in the Compare Observatory UI, and as `kind: "adapter_recipe"` in `/api/compare`, `/api/compare/lens`, `/api/compare/sweep`, and `/api/compare/triad`).
  - **UI note:** The Compare tab supports `kind: "adapter_recipe"` directly (and the Sweep tab's paired Compare diff heatmap matches identical `adapter_recipe` specs); the Triad tab's condition picker currently exposes base and single-adapter conditions, while `adapter_recipe` conditions in Triad are supported via `POST /api/compare/triad`.

For a recipe $\{(\text{adapter}_i, \alpha_i, \text{rank\_slice}_i)\}_{i=1}^k$ ($2 \le k \le 8$),
the engine runs:
1. the unadapted base model ($h_0, z_0$),
2. each unique constituent $(\text{adapter}_i, \text{rank\_slice}_i)$ at unit scale $1.0$ to obtain
   $\Delta h(A_i) = h(1 \cdot A_i) - h_0$ and $\Delta z(A_i) = z(1 \cdot A_i) - z_0$,
3. each unique non-unit, non-zero scaled constituent $(\text{adapter}_i, \text{rank\_slice}_i, \alpha_i)$
   to obtain $\Delta h(\alpha_i A_i)$ and $\Delta z(\alpha_i A_i)$ (reusing the base forward when
   $\alpha_i = 0$ and the unit-scale forward when $\alpha_i = 1$), and
4. the simultaneous composed recipe to obtain $\Delta h_{\text{comb}} = h_{\text{comb}} - h_0$ and
   $z_{\text{comb}}$.

Thus `forward_count = 2 + (# unique unit constituents) + (# unique scaled constituents with scale not in {0, 1})`,
and `run_superposition` budgets activation memory against this exact forward count.

From those float64 measurements it reports:
- **Layer $\times$ Site activation residual and exact vector decomposition:**
  $$r = \Delta h_{\text{comb}} - \sum_{i=1}^k \alpha_i \Delta h(A_i) = s_{\text{scale}} + I_{\text{inter}},$$
  where:
  - **Single-adapter scale nonlinearity:**
    $$s_{\text{scale}} = \sum_{i=1}^k \bigl[\Delta h(\alpha_i A_i) - \alpha_i \Delta h(A_i)\bigr]$$
    captures each adapter's own nonlinearity away from unit scale (so $2A + 0B$ or $-1A + 0B$
    attributes its entire residual to $s_{\text{scale}}$ with $I_{\text{inter}} = 0$).
  - **Cross-adapter interaction:**
    $$I_{\text{inter}} = \Delta h_{\text{comb}} - \sum_{i=1}^k \Delta h(\alpha_i A_i)$$
    isolates genuine interference between simultaneously active adapters (identically $0$ whenever
    at most one term has nonzero scale).
  Both total $r$ and its components are reported with absolute L2/max-abs norms, normalized ratios,
  cancellation ratios, actual-vs-linear and actual-vs-scaled-sum cosines, and pairwise constituent
  cosines. Any ratio whose denominator is $\le 10^{-12}$ is returned as JSON `null` (rendered as
  `—` in the UI, never coerced to `0`).
- **Full-vocabulary logit & KL/JS/TV deviations:**
  comparing actual $z_{\text{comb}}$ against both the unit-scale linear prediction
  $z_{\text{lin}} = z_0 + \sum_i \alpha_i \Delta z(A_i)$ and the individually-scaled sum
  $z_{\text{scaled}} = z_0 + \sum_i \Delta z(\alpha_i A_i)$, reporting float64 logit L2/max-abs/ratios
  for total non-additivity, scale nonlinearity, and interaction, full-vocab KL/JS/TV divergences,
  and top non-additivity tokens.
- **Dtype & rounding-floor guide:**
  reports top-level `model_dtype`, `model_dtype_eps`, `rounding_flag_factor` (`4.0`), per-row
  `activation_dtype`, `base_norm_l2`, `rounding_scale_l2 = eps(dtype) * ||h_base||`, and
  `*_near_rounding_floor` boolean flags (`0 < residual <= 4 * rounding_scale_l2`) for both layer×site
  rows and logits. On `bfloat16`/`float16` models, small adapter deltas can exhibit noticeable
  rounding noise even on linear modules; `rounding_scale_l2` and the near-floor flags provide a
  rough precision guide rather than a strict mathematical bound.
- **Controls & provenance:** `hooks_remaining_before`, `hooks_remaining_after`,
  `base_weights_unchanged`, `adapter_weights_unchanged` (verified via live SHA-256 recomputation
  over LoRA A/B tensors), order-invariant `recipe_weights_hash`, and `base_fingerprint`.

## Scope & Scientific Caveat

Linear addition in LoRA weight space ($\sum_i \alpha_i \Delta W_i$) does **not** imply linear
superposition in activations or logits because of attention softmax, layer normalization, and MLP
nonlinearities. Total non-additivity mixes single-adapter scale nonlinearity with cross-adapter
interaction; inspect `scale_nonlinearity_l2` and `interaction_l2` (together with
`rounding_scale_l2` on reduced-precision dtypes) rather than assuming linearity or treating total
non-additivity as pure interference. Single-adapter Compare/Triad contracts remain unchanged.

## Offline Verification

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_adapter_superposition.py -q
```
