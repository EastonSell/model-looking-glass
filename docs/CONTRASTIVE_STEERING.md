# Contrastive steering (Task #35)

`looking_glass.contrastive_steering` consumes supplied saved activations and
explicitly evaluates one direction on a caller-owned frozen text decoder. It
does not load datasets or models, select a strength, generate text, schedule
experiments, or expose application routes. Task #18 remains the separate shared
causal-transfer protocol; the local protocol here is deliberately narrower.

## Extraction and splits

`fit_directions(positive, negative, group_ids=..., row_ids=..., manifest=...,
method="mean", seed=0)` accepts paired `[rows,width]` CPU floating tensors.
Each row uses the same declared layer/site, activation coordinates, reduction,
prompt position policy and model condition. Declare those policies and the
joint concept-stem/prompt-family grouping in the manifest's `grouping` string.
Positive and negative meanings are caller-declared; the direction points toward
positive. Inputs and existing gradient buffers are preserved.

Repeated pair differences within a fit concept are averaged first. Concepts
then receive equal weight, regardless of prompt count. The mean estimator
normalizes the average concept contrast. `top_pc` takes the top **uncentered**
right singular vector of the concept-contrast matrix and orients it toward the
mean contrast. This is an explicit estimator, not a centered PCA or a
generalized contrastive-PCA covariance subtraction. Zero mean, tied top
singular values (relative gap <= 1e-6), and orientation cosine <= 1e-8 yield a
null vector with a reason; arbitrary singular bases are never used as evidence.
A mean whose largest absolute component is <= `64 * eps(float64)` times the
largest absolute original activation is treated as `zero_mean_contrast`.
This prevents normalization from turning reduction rounding noise into signal.

`fit_labeled_directions(activations, labels, ...)` accepts binary integer labels
and first forms each concept's positive/negative class means. Every concept
must contain both labels. It then uses the same equal-concept estimator.
Common positive rescaling protects subtraction/SVD, without changing directions.
The rounding threshold uses raw observations before class means are computed,
including when opposite summation orders leave tiny class-mean residuals.

The exact manifest fields are:

| Field | Contract |
| --- | --- |
| `family` | `gpt2`, `llama`, `qwen2`, `qwen3`, `qwen2_5_vl` |
| `model_fingerprint` | SHA-256 from `steering_model_fingerprint(model,family)` |
| `dataset_fingerprint` | Caller-supplied SHA-256 of the saved dataset/capture identity |
| `layer`, `site` | Layer index and `block`, `attention` or `mlp` output boundary |
| `grouping` | Concept/family, position/reduction, coordinates and label definitions |
| `splits` | Nonempty `fit`, `calibration`, `test` lists of unique group IDs |

All three lists must be disjoint. Fit observations must cover exactly the fit
groups. This checks supplied IDs, not the semantics of concept stems or the
truth of dataset/model provenance. Construct the split before inspecting test
results, and keep equivalent concept variants together. A different layer/site
requires another artifact and independent confirmation or sweep correction.

The artifact stores unit steering and random directions and a balanced
concept-pair shuffle direction fitted with the same estimator. After drawing
the random direction, a local seeded permutation pairs disjoint fit concepts:
with `h = floor(n/2)`, null rows are `c[order[:h]] - c[order[h:2*h]]`.
Each contrast participates at most once; an odd leftover concept is unused.
The shared concept signal cancels before mean/PC fitting, whereas independent
row sign flips leave an uncentered PC unchanged. No calibration/test observations
are used. One deterministic null draw is used without resampling a null that
happens to align with the signal. A zero/tied/unoriented shuffle is null, and
one fit concept yields `insufficient_fit_concepts`; evaluation becomes
inconclusive. `steering_shuffled_cosine` records signed alignment, or null if
either vector is undefined. A single random/shuffled draw is a control, not a
null-distribution significance test. All RNGs are local to the call.

## Artifacts and descriptive alignment

`serialize_artifact` and `deserialize_artifact` operate on bounded JSON strings;
the caller chooses whether/where to save them. No pickle is used. The versioned
schema validates unit vectors, null reasons, all required fields, the split
digest, exact supplied fit tensor bytes/dtypes/shapes and IDs via a fit digest,
and a canonical digest of the entire artifact. Duplicate JSON keys are rejected.
These checks detect stale/corrupt local artifacts, not malicious re-signing.
The v2 schema requires the new shuffle protocol and cosine; v1 artifacts are
rejected and must be fitted again because their sign-flip null is invalid.

The model digest covers the full text decoder and output head state (all
parameters and persistent/non-persistent buffers including dtype bytes, such as
rotary `inv_freq`) plus decoder config and explicit attention implementation. Hashing
uses <= 1 MiB CPU chunks of contiguous state. It does not use the Jacobian
lens's sampled-weight fingerprint and does not identify the vision encoder,
tokenizer or external adapter effects. Evaluation accepts only a hook-free base
decoder and checks the digest while holding exclusive cooperating ownership.
Inference on adapters requires a separately designed combined binding.
Config `_name_or_path` is included, so loading identical weights from a different
path conservatively requires a new artifact.

`direction_alignment(artifact, delta=[1,width], sensitivity_basis=[width,k])`
reports signed cosine to supplied LoRA activation delta dh and squared
projection norm onto supplied orthonormal J-sensitivity eigenspace columns.
Both inputs must use the artifact's exact coordinates and measurement condition;
the caller owns that provenance. No J matrix is fitted here. Zero delta and
undefined steering vectors give null metrics. High alignment is descriptive
and does not demonstrate a shared causal mechanism or behavioral transfer.

## Explicit injection evaluation

`evaluate_injection(model, artifact, cases, protocol=..., split="test")` uses
the standard frozen, eval-mode GPT-2/Llama/Qwen text decoders. Existing hooks,
multiple devices, stale model fingerprints and Qwen2.5-VL visual placeholder
tokens are rejected before forwarding. It does not change training flags or
`requires_grad`, and it leaves parameters, input lists and gradient buffers
unchanged. Base models run under inference mode with caching disabled.

Each case has exactly `row_id`, `group_id`, `kind` (`target` or `off_target`),
`input_ids` (un-padded token IDs), `position` (the injection token index), and
`answer_token` (the declared next-token endpoint). Cases must cover every group
in the selected calibration/test split, with both target and off-target cases
within each concept. The two summaries therefore cover the same concept set.
This is fixed-prefix next-token evaluation, not answer-string or cross-tokenizer
behavioral scoring. Tokens, endpoint IDs and semantic grouping are explicit.

Protocol fields are exactly:

| Field | Meaning |
| --- | --- |
| `strength` | Signed L2 magnitude in activation units, absolute value <= 100 |
| `selection` | Must be `predeclared` |
| `max_offtarget_kl` | Maximum allowed baseline-to-edited full-vocabulary KL in nats over off-target cases |
| `max_offtarget_accuracy_drop` | Maximum allowed equal-concept next-token accuracy drop |
| `bootstrap_samples`, `seed` | 100-2,000 group bootstrap draws and deterministic local seed |

Freeze the strength before test evaluation. A calibration call can be used by
an external workflow, but this engine neither selects strengths nor proves
the caller did not inspect test results. Calibration/test reports are labeled
separately. The shared #18 protocol must handle wider searches, independent
confirmation and multiple-comparison correction.

For each case, seven separate fixed-prefix forwards run under one parent
`ModelLease`: baseline, null hook, captured self-swap, steering addition,
matched-norm random addition, balanced fit-concept shuffle addition, restoration. Additions
change only the selected token at the declared boundary. Each unit vector is
multiplied by the same strength; realized norms are reported after dtype
rounding (within 1% or 8 dtype eps of the requested norm). Unrepresentable
nonzero strengths fail. Existing `ActivationPlan` enforces operation landing,
ownership and cleanup, including synchronous CPU exception cleanup. CUDA work
is synchronized inside each plan on success/failure before hook cleanup.

The readout is always the last input token's next-token distribution. Reports
retain answer log probability, next-token accuracy and full-vocabulary
`KL(baseline || condition)` for every condition/case. Baseline/null/self-swap/
restoration last-token logits must agree bitwise, else the result is
`inconclusive`. Undefined steering or shuffle controls produce an inconclusive
report with zero model forwards. Runtime/validation failures raise and do not
publish partial successful results.

Target log-probability deltas are paired within a case, averaged within each
concept, then equally across concepts. Reports compare each direction to
baseline, and steering to random and shuffle. Percentile 95% intervals resample
concept-level paired deltas; one concept gives a null interval. Intervals cover
one predeclared contrast, without multiplicity correction. Off-target reports
include worst-case KL and equal-concept accuracy loss (negative loss means
improvement), with independent budget verdicts for each direction. A completed
report retains budget failures. No automatic transfer/mechanism claim is made.

## Bounds and validation

Fit inputs: at most 512 observations, width 4,096, 2,097,152 total elements
across positive/negative tensors. Alignment J bases have at most 128 columns.
JSON artifacts/reports are capped at 1 MiB. Evaluation: at most 32 cases, 128
tokens per case, 224 forwards, 16 MiB per boundary/logit tensor and 16 GiB model
state, on one CPU/CUDA device. Model activations and attention workspaces are
additional to stored state/output caps; these are work/input bounds, not a
promise about total CUDA allocator peak on arbitrary model implementations.
No CUDA or real-capture experiment is launched by the test command below.

Offline fixtures cover planted directions plus common-mode distractors,
unequal concept counts, labeled reductions, planted-signal null separation,
one/odd concept controls, mean/PC cancellation nulls, precision and extreme
scales, artifact tampering, non-persistent buffer binding, analytic alignment,
independent manual-hook/log-probability/KL oracles, all five families and three
sites, budget failures, split leakage, visual-token rejection, gradient/state/
RNG preservation and downstream failure cleanup. The optional repeated CUDA
allocation check requires explicit `--run-cuda`.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_contrastive_steering.py -q
```
