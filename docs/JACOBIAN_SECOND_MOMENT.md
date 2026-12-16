# Prompt-conditioned directional sensitivity (Task #11)

`looking_glass.jacobian_sensitivity.evaluate_sensitivity` is an explicit Python
API for a caller-owned, eval-mode, frozen GPT-2, standard Llama, Qwen2, Qwen3,
or Qwen2.5-VL (text decoder only) model. It compares energies on fixed
directions without constructing a dense Jacobian or second-moment matrix. On
Qwen2.5-VL it runs the nested text decoder (`model.model.language_model`) only
and rejects image/video/vision placeholder token IDs during preflight before any
forward pass. Existing J-lens fitting, artifacts and app routes are unchanged.
Adapter-bound reusable artifacts and Qwen2.5-VL visual-token tracing belong to
their separate tasks.

```python
from looking_glass.jacobian_sensitivity import evaluate_sensitivity

# Each mapping contains distinct int64 [1,tokens] tensors on the model device.
# directions has shape [direction_count, model_width] and is fixed in advance.
report = evaluate_sensitivity(
    model, "llama", calibration_prompts, heldout_prompts, directions,
    layer=0, output_indices=[0, 3, 7], output_weights=[1., .5, 2.],
    skip_first=0, dim_batch=2,
)
```

Declare directions and outputs before examining held-out results. The API
rejects overlapping IDs and duplicate token sequences, but the caller must
also enforce semantic/concept/prompt-family disjointness. Directions are not
learned or normalized by this estimator. Its calibration and held-out results
are independent summaries; it also reports their difference in mean squared
response. No fit/calibration result is substituted for a held-out result.

For each prompt, the current J-lens defines `J_p` by summing cotangents over
valid final-block target positions, then averaging gradients over valid source
positions. Positions skip the first `skip_first` tokens and the last token.
This API uses that exact reduction and float32 row arithmetic. It streams
small output batches into caller-supplied directions, retaining only a
`directions x outputs` response and running means. It also sums row squared
norms to compute `trace(G)` without a dense matrix. The graph is released after
each prompt. Graph storage depends on model/layer/token/batch sizes; it is not
a constant-memory or VRAM guarantee.

For a selected coordinate set `S`, nonnegative output metric weights `q`, and
normalized prompt weights `w`, the operator being measured is
`G_S = sum_p w_p J_p[S,:]^T diag(q) J_p[S,:]`. The reported response coordinates
are `sqrt(q) * J_p[S,:] dh`. Mean-lens energy is the squared norm of their
weighted prompt mean, and mean squared response is `dh^T G_S dh`. Directions
and output weights receive no width or unit-norm normalization. Output weights
default to one. Prompt weights default to equal per prompt regardless of token
count, and normalize separately within calibration and held-out sets. Zero
prompt weights contribute no moments; declared and positive-weight sample
counts are both shown.

`output_scope=full_output` requires every final-residual coordinate; it equals
the unweighted full `G` only when all output weights are one. Otherwise the
listed metric still applies. `selected_output_approximation` measures only the
declared coordinates and cannot certify full-output inactivity. Neither scope
includes final norm, logits, visual outputs or semantic scores.

Response variance is `E[||r||^2] - ||E[r]||^2`. Cancellation fraction instead
uses `1 - ||E[r]|| / E[||r||]`, so same-direction unequal magnitudes are not
flagged as cancellation. Classifications use the corrected Task #10 contract:
inactivity at `E[||r||^2] <= atol * trace(G_S) * ||dh||^2`; cancellation fraction
greater than `rtol`; full averaging cancellation when
`||E[r]|| <= rtol * E[||r||]`. Defaults are `atol=1e-12`, `rtol=1e-2`.
`rtol` is a chosen reporting threshold, not a significance test or a guarantee
of numerical accuracy. The 1% default avoids flagging negligible directional
dispersion and tolerates noisy opposite responses from model arithmetic.
Read `cancellation_fraction` for the continuous value and declare a different
threshold explicitly when appropriate. The exact float64 Task #10 oracle
retains its tighter default; label comparisons must pass the same `rtol`.
Zero perturbations have their own label. Inactive directions have undefined
(`None`) cancellation fractions. Labels are relative to this declared metric,
sample, and numerical resolution.

Prompt-level uncertainty uses online weighted energy moments. With normalized
weights, energy sample variance is `sum_p w_p (e_p - E[e])^2 / (1-sum_p w_p^2)`;
standard error is its square root times `sqrt(sum_p w_p^2)`. Effective sample
count is `1/sum_p w_p^2`. A single effective sample returns `None` for standard
error. This assumes independent prompts with a shared sampling variance;
unequal weights alone do not establish that assumption. Repeated concepts or
families require group-level resampling outside this API. These are sampling
standard errors, not confidence intervals, cross-model uncertainty or causal
evidence.

Hard limits are 128 total prompts, 128 tokens per prompt, width 16,384,
32 directions, 4,096 selected outputs, batch size 16, and 32,768 backward
passes. Requests are validated before hooks are installed; over-budget work
fails explicitly. The caller serializes model/adapter state for the entire
evaluation and owns GPU admission/synchronization. Each prompt uses the shared
`ModelLease`; hooks are removed and ownership released on forward/backward
failure. Parameters must already be frozen and the model in eval mode: the API
does not change train/eval flags, requires-grad flags, gradient buffers, base
weights, or installed adapter tensors/hooks. Adapter hooks can surround the
call, but reports are measurements of that live state, not reusable
adapter-bound lens artifacts.

Run offline tiny-model validation:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_jacobian_cancellation.py tests/test_jacobian_second_moment.py -q
```

Tests compare against a separately constructed dense Jacobian of a uniform
source injection, verify the existing J-lens position convention, compare
analytic cancellation and scalar energy standard errors, check finite local
residual edits on held-out tiny prompts, and exercise base/adapter/gradient
preservation and failure cleanup. Separate finite-edit tests measure actual
next-token distribution changes against exact no-op controls on the tiny
held-out prompts; geometry alone is never substituted for that endpoint.
These random-weight endpoints do not establish factual or semantic transfer.
No checkpoint, key, download or live
experiment is needed.

Within-prompt position cancellation remains because `J_p` already includes
that reduction. Low average local sensitivity says nothing by itself about
finite-edit behavioral silence, semantic transfer or causal completeness.
Finite-edit behavioral evaluation is explicitly marked unevaluated in the
report and must be supplied separately before making such claims.
