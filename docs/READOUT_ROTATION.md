# Base/adapted readout-sensitivity rotation (Task #38)

`looking_glass.readout_rotation.compare_readout_sensitivity` is an explicit,
offline CPU diagnostic for **supplied matched operators**, represented by
weighted per-prompt Jacobian row factors. It does not fit an adapted lens,
load artifacts, call a model, capture activation deltas, add app routes, or
run welfare/conlang experiments. Qwen/adapter-bound fitting and rank-aware
compression/evaluation remain their own tasks (#15, #36 and #12).

For each source layer, supply real CPU factors with the same shape
`[prompt_count * output_count, residual_width]`, in prompt-major order:

```python
# J_p is the per-prompt Jacobian in the declared residual coordinate basis.
# w is normalized per prompt; q is the unnormalized diagonal output metric.
F[p * output_count + o, :] = sqrt(w[p] * q[o]) * J_p[o, :]
# G = F.T @ F = sum_p w[p] * J_p.T @ diag(q) @ J_p
```

Construct factors from per-prompt rows, never from the prompt-mean Jacobian.
Opposite prompt responses can cancel in the latter while second-moment energy
remains positive. Task #11's directional scalar summaries do not contain
enough information to reconstruct these factors or their eigenspaces. This
API does not claim to recover them from those summaries. Supplied factors
must already include the weights; the function does not weight them again.

Call the function with `{source_layer: F}` dictionaries for base and adapted,
plus `base_provenance`, `adapted_provenance`, `ranks=[1,2,4,8]`, and
`relative_cutoffs=[1e-8,1e-4,1e-2]`. Both provenance dictionaries must have
exactly these fields:

| Field | Meaning |
| --- | --- |
| `model_fingerprint` | Same base checkpoint/weight identity for both conditions |
| `prompt_set_hash` | Same ordered token content/tokenization identity |
| `prompt_ids`, `prompt_weights` | Ordered unique IDs and nonnegative prompt weights; weights normalize |
| `output_basis` | Explicit shared final-block residual basis before final norm |
| `output_indices`, `output_weights` | Ordered unique residual coordinates and nonnegative diagonal metric |
| `output_scope` | `full_output` or `selected_output_approximation`; full requires all coordinates |
| `source_site` | `post_block_residual` |
| `position_reduction` | Exact target/source position reduction and excluded positions |
| `estimator` | `prompt_second_moment` |
| `condition` | Base: `{"kind":"base"}`; adapted: `{"kind":"adapter", "adapter_fingerprint":"weights hash", "scale":0.7, "rank_slice":null}` |

Measurement fields must agree, including row order and output metric. Normalized
prompt weights alone use relative tolerance `1e-12` (zero absolute tolerance)
to accept equivalent rescalings such as `[1,3]` and `[0.1,0.3]`; all other
measurement fields compare exactly. Adapter
fingerprint, scale and optional `[start,end]` rank slice identify the measured
condition. Metadata is caller-declared: these checks cannot prove that factors
were actually computed from the named weights/prompts. Zero-weight rows must
be zero. Metadata is copied into the report; tensors and metadata are preserved.
No credential belongs in this metadata.

Thin factor SVD gives `sqrt(eigenvalues(G))` and the active input eigenspaces.
These singular values describe the stacked weighted per-prompt response
operator, not `E[J_p]`. The spectrum lists `min(rows,width)` values and declares
the number of additional implicit zero eigenvalues. At each relative
eigenvalue cutoff `c`, support means `lambda > c * lambda_max`, strictly.

For each requested rank `k` and cutoff, the report gives supported ranks,
principal angles in radians, Grassmann overlap
`||V_base[:k] @ V_adapted[:k].T||_F^2 / k`, and Frobenius distance between the
two rank-k projectors. Overlap 1 means equal subspaces; 0 means orthogonal.
Rank-k results are null if either support has fewer than k directions. They
are also null if either relative boundary eigengap
`(lambda_k-lambda_(k+1))/lambda_max` is at most `boundary_gap_rtol=1e-5`:
a tied or near-tied top-k boundary does not define a stable rank-k subspace.
The whole tied cluster can still be compared at its full rank. Thresholds
are declared numerical/reporting choices, not significance tests.
Float64 decomposition cannot recover precision lost in the supplied factors.
For bf16 factors, `boundary_gap_rtol=1e-2` and a relative eigenvalue cutoff
of `1e-2` are starting points, not guarantees: rounding can open false gaps
or turn null directions into apparent support under the default `1e-8`
cutoff. Larger thresholds can also discard real directions. Inspect the
reported gaps and rank/cutoff curves with the factors' precision in mind.

Per-layer `operator_frobenius_change` is `||G_adapted-G_base||_F`;
`relative_operator_frobenius_change` divides by `||G_base||_F`.
`relative_sorted_spectrum_change` compares sorted eigenvalues with the same
base norm denominator. `trace_ratio` compares traces. Sorted singular-value
ratios within each cutoff are null outside either supported spectrum; they
compare ranked magnitudes and do not match eigenvector identities. A pure
rotation can change the operator without changing the sorted spectrum; pure
rescaling changes the spectrum without rotating its supported subspaces.

Zero base norm produces null relative changes and trace ratio. Zero operators
have no supported subspace, so angles and overlap are null rather than zero.
All curve points, including unsupported/ambiguous ones, are retained.
The diagnostic provides no automatic mechanism classification: activation
drift is not measured here, so unchanged sensitivity alone cannot show that
an adapter moved activations within a fixed basis.

The implementation uses CPU float64, common factor scaling, thin SVDs, and a
QR union-row-space operator difference to avoid catastrophic cancellation
from subtracting nearly equal squared norms. It does not construct ambient
`width x width` G. The difference workspace has side at most
`min(width,2*rows)` (it can equal width on tiny/full-rank inputs). Hard caps:
32 layers, 256 factor rows per condition/layer, width 16,384, 4,194,304 input
elements total across both conditions/layers, and 128 rank/cutoff points per
layer. Decomposition workspace/time is bounded by these caps but is additional
to the copied factors. Requests beyond finite float64 scale/range fail.

Run offline validation:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_readout_rotation.py -q
```

Analytic and independent dense NumPy/eigh oracles cover known rotations,
spectrum rescaling, rank-deficient/zero/tied operators, unchanged controls,
factor output-coordinate gauge changes, multiple layers, weighted prompt
cancellation, cutoffs, provenance rejection, and preserved inputs/grad buffers.
`behavioral_verification=not_evaluated` is explicit. Readout rotation is a local
diagnostic for declared prompts/outputs, and requires separate held-out
behavioral and activation-drift measurements before mechanism/transfer claims.
