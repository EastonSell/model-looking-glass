# Residual-writer LoRA projection (Task #37)

`looking_glass.residual_writer_projection.project_residual_writer` is an
explicit offline CPU API for supplied factors. It does not load adapters,
fit a lens, capture inputs/deltas, invoke a model, or add application routes.
Artifact fitting (#15/#36), the captured-delta Ghost Ratio workflow (#25),
and held-out behavioral evaluation remain separate dependencies.

Supply `A[r,input]`, `B[residual,r]` and `F[prompt*output,residual]` for
`W = scale * multiplier * B @ A`, `G = F.T @ F`. The multiplier includes the
adapter's alpha/r or rsLoRA multiplier; scale is the condition scale. Factors
F and their `sensitivity_provenance` use exactly the per-prompt, square-root
prompt/output-weighted contract in [READOUT_ROTATION.md](READOUT_ROTATION.md),
including the base/adapted lens condition, full/selected output scope,
estimator, reduction and post-block residual coordinate basis. A prompt-mean
Jacobian is not a substitute. Directional scalars from #11 cannot reconstruct F.

`writer_provenance` has exactly `model_fingerprint`, `adapter_fingerprint`
(weight identity) and `module_path`. Its base fingerprint must match the
sensitivity provenance. Supported paths are decoder `layers.L.self_attn.o_proj`
or `layers.L.mlp.down_proj`, optionally under standard `model`, `language_model`
and PEFT `base_model.model` prefixes. `source_layer` must match L; B must write
the residual width. Input-side q/k/v/gate/up projections and visual paths are
rejected even when their shapes happen to match. Metadata is caller-declared;
the API cannot verify how supplied factors were computed.

The raw o_proj output shares residual coordinates, but the block MLP lies
between its residual addition and the post-block sensitivity site. Its report
therefore explicitly says `MLP_transport_omitted`: this is raw coordinate
orientation, not the true post-block perturbation or its causal response.
Transport through the local MLP Jacobian requires a separate explicit mapping.
Down-projection coordinates meet the post-block residual addition directly;
even there the fixed G remains a local diagnostic.

The existing low-rank QR/core-SVD computes W = U S Vh without constructing W.
An optional `[start,end]` `rank_slice` selects singular directions of W, not
LoRA factor indices, following the existing adapter slice convention. A slice
through tied update singular values is basis-dependent; use the whole cluster.
No truncation is applied when a slice is absent. A and B are normalized
independently before decomposition to handle reciprocal factor scales.

The `isotropic` measurement reports
`tr(W.T G W) / ||W||_F^2`. This weights output directions by squared update
singular values; it is not uniform column-space overlap. `energy_denominator`
is `||W||_F^2`. For each relative eigenvalue cutoff c, active means
`lambda > c * lambda_max`, strictly. Active energy is `||P_active W||_F^2`
divided by that denominator. The complementary low-sensitivity fraction includes
discarded positive modes and every true null direction, including the implicit
null space absent from the thin SVD. A complete eigenvalue cluster is selected
at a cutoff; no unstable top-k boundary is chosen. Points are always retained.

Optional `input_factor=H[samples,input]` defines the **uncentered input second
moment** `C = H.T @ H`. Rows are `sqrt(normalized_weight) * x`; centering would
remove the mean input contribution and would change the quantity. The
`input_weighted` measurement replaces W by W H.T, and reports
`tr(W C W.T G) / tr(W C W.T)`. It uses products in the low-rank coordinates.
This combines marginal C and marginal G. It is not the prompt-paired quantity
`E[||J_x W x||^2]`: input gating and Jacobian orientation can be correlated.

Optional `captured_dh_factor=D[samples,residual]` contains weighted measured
delta rows in the same post-block residual coordinates. It is analyzed under
the same fixed G, separately from weight predictions. `empirical_comparison`
reports the empirical low-sensitivity fraction minus each prediction for every
cutoff. It does not assume D equals W H.T; full model deltas can include other
modules, propagation and nonlinear effects. A positive difference means more
measured delta energy lies in the declared low-sensitivity subspace. These
comparisons are descriptive and do not identify the cause of a discrepancy.

If either H or D is supplied, `sample_provenance` must declare exactly:

| Field | Meaning |
| --- | --- |
| `sample_ids` | Unique ordered observation IDs; include token/position identity |
| `sample_weights` | Nonnegative weights, normalized in the copied report |
| `sample_set_hash` | Ordered sample/content/position hash |
| `measurement` | Explicit input condition, module input definition, delta conditions/site and weighting/reduction |

H and D must use that same ordered sample definition and already contain the
square-root weights. They need not use the sensitivity calibration prompts;
all sets remain separately declared. The function does not apply weights
again or perform data capture. Zero-weight rows must be zero in F/H/D.

Zero update or zero gated/captured energy yields JSON null ratios and
`undefined_reason=zero_energy`. Zero G with a nonzero update gives sensitivity
zero and low-sensitivity fraction one. No absolute inactivity threshold is
applied. Cancellation at decomposition precision yields null ratios with
`below_numerical_resolution`: the reported norm resolution bound is
`max(input,residual) * eps64 * ||A||_F * ||B||_F * abs(scale*multiplier)`
(times `||H||_F` for covariance weighting). This conservative error floor is
relative to the factors, not an absolute inactivity criterion or a significance
test. Tiny well-scaled updates still have defined ratios. The measured
denominator and untruncated singular values remain available even when a ratio
is unresolved. The singular/eigen spectra and all metrics are computed in float64;
this cannot restore lost input precision. Inspect cutoff curves, especially
for bf16 factors; `1e-2` is a starting cutoff, not a guarantee.

Hard caps: rank 64, width/input dimension 16,384, 256 F rows/observations,
4,194,304 total supplied elements and 32 cutoff points. Preflight precedes
decomposition. Thin SVDs and low-rank products avoid dense W, G, C and ambient
projectors. Small cores can numerically equal tiny fixture widths, and thin
decompositions can span the full width on tiny/full-rank fixtures. Workspace
is additional to the copied factors. Inputs and existing gradient buffers are
preserved on success and failure; unrepresentable finite float64 results fail.

No credential, download, GPU work or live model run is needed. Validate with:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_residual_writer_projection.py -q
```

`behavioral_verification=not_evaluated` is explicit. High low-sensitivity
energy is local to the declared output metric, prompt set and cutoff. It does
not prove behavioral silence, welfare/conlang transfer or causal activation.
