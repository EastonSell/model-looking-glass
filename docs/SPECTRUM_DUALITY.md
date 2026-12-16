# Spectrum duality and outlier ablation (Task #39)

`looking_glass.spectrum_duality` provides two bounded offline CPU APIs for
supplied maps and observations. Neither API loads a model, captures tensors,
fits a production bridge/lens artifact, whitens data, or adds application routes.
Tasks #21/#22 remain the fitting, whitening and evaluation dependencies.

## Direction-matched spectra

`compare_dual_spectra(W_H, W_J, Q, provenance=...)` uses **column** vectors:
`h_B = W_H h_A` and `j_B = W_J j_A`. Both maps have shape `[target, source]`.
For row-vector fits `H_A @ C = H_B`, supply `W_H = C.T` and apply the same
transpose convention to covectors. An exact invertible linear map M transports
covectors by `M^(-T)`: if `M = U diag(s) V.T`, then
`M^(-T) = U diag(1/s) V.T`. This depends on the declared coordinate metrics;
arbitrary normalization or whitening changes the meaning.

Q `[source, support]` is a caller-supplied orthonormal basis for the declared
source support. Its Frobenius orthogonality error must be <= 1e-6; use a fresh
float64 QR basis rather than a rounded bf16 basis. We analyze `H = W_H Q` and
`J = W_J Q`. At each cutoff c we retain `s_H > c * max(s_H)`, strictly, and
derive `P_S = Q V_keep V_keep.T Q.T`. The report evaluates
`||(J V_keep).T (H V_keep) - I_rank||_F`, also divided by `sqrt(rank)`.
This compares both maps on the same retained support; it never compares a
rectangular/rank-deficient map against the full ambient identity. P_S is
represented implicitly by that basis; the ambient projector is not constructed.
The supplied Q and retained singular indices/ranks define the support; numerical
rank and condition number are reported per cutoff. An empty support gives null.

**Sorted singular values cannot be paired by index.** Inversion reverses their
ordering. For each H singular pair `(u_i, v_i)` we compute `d_i = u_i.T J v_i`
and check both `J v_i = d_i u_i` and `J.T u_i = d_i v_i`. The maximum residual
is divided by `abs(d_i)`, so a large unrelated J mode cannot hide weak-mode
misalignment. Only when it is <= `direction_rtol` do we report
`sigma_J = abs(d_i)` as a matched singular value. Products are
`sigma_H * sigma_J`; signed products retain negative alignment so that `-M^-T`
cannot pass as inverse-transpose duality. The signed product error compares to
one, while product dispersion measures constancy around the mean. Constancy
alone permits arbitrary global scale and does not establish duality.

H singular values separated by <= `degeneracy_rtol * max(s_H)` yield null paired
products: individual singular vectors inside a tied cluster are arbitrary.
The support-level duality residual remains available. Unmatched directions,
zero maps and cutoff-excluded modes also yield explicit null/reason values.
All curve points and spectra remain available, with matched counts. A dispersion
of zero for one matched pair contains no evidence about unpaired directions.
For each cutoff c, a direction-matched covector value must also exceed
`c * max(svdvals(J V_keep))`: its cutoff is relative to J on the retained H
support, so discarded weak H modes cannot suppress valid retained matches.
Empty retained support has no matches. The covector sorted spectrum and
`covector_supported_rank` remain descriptive over all of Q, with rank measured
relative to `max(svdvals(J))`; they are not matched identities.
H's omitted thin-SVD null modes are counted separately for wide maps.

Default singular cutoffs are `(1e-8, 1e-4, 1e-2)`; direction and degeneracy
tolerances are `1e-5`. These are starting points, not precision guarantees.
float64 arithmetic cannot restore lost float32/bf16 input information. Inspect
the full cutoff curve and choose tolerances for input precision and conditioning.
Small discarded directions may dominate an inverse map. A restricted
pseudoinverse-transpose can pass the rectangular synthetic control without
implying a globally invertible map. Even with exact full maps M and M^(-T),
restricting Q to an arbitrary source subspace can destroy paired singular
directions while preserving the support-level duality residual at zero. The
restricted spectrum inversion law needs a compatible singular subspace, such
as a span of M's right singular vectors. An unmatched pair is not by itself a
violation of vector/covector duality. Real deviations may reflect regularization,
rank, finite-sample noise, distribution shift or nonlinearity.

## Controlled outlier curve

`outlier_ablation_curve(fit, heldout, fit_metadata=..., heldout_metadata=...,
provenance=..., ablations=...)` accepts two dictionaries with exactly:

| Key | Shape |
| --- | --- |
| `activation_source` | `[observations, source]` |
| `activation_target` | `[observations, target]` |
| `covector_source` | `[observations, source]` |
| `covector_target` | `[observations, target]` |

Each row is a paired source/target observation and one **declared corresponding
cotangent**. The caller must specify cotangent selection, positions, conditions,
centering/reduction and coordinate metrics in `measurement`. Multiple
cotangents per token can be expanded to separate weighted rows, with repeated
position/group labels. Data are used as supplied: no automatic centering or
whitening. Source and target widths may differ.

Both metadata dictionaries have exactly `row_ids` (unique), `group_ids`,
`position_ids`, and nonnegative `weights` with positive total. Weights normalize
independently for fit and heldout. Raw observations are **not** preweighted.
Fit and heldout row IDs and group IDs must be disjoint; prompt/concept grouping
is the caller's responsibility. Fit groups must equal provenance's groups.

Dimension ranking is descending fit-weighted activation squared norm,
independently on source and target; ties use ascending dimension index. Position
ranking aggregates weighted row energy by position label, adding source and
target contributions after normalizing each side's total energy. Ties use
lexical label order. Normalization is only for ranking, not fitting. All
selection uses fit data only. A position label may encode a token index or a
declared structural position, repeated across prompts. This is an energy-based
candidate ranking; it does not establish an attention sink or rogue dimension.

Each plan is `(dimensions_per_side, position_count, retained_weight)`. The top m
source and top m target activation coordinates are multiplied by w. Fit rows
at the top p position labels receive weight `w^2`. Thus w=0 masks, w=1 preserves,
and intermediate values downweight. Combined dimension/position plans compose
both operations. The unablated `(0,0,1)` control is always first.

For each point we refit the activation partial polar map from the weighted
cross moment `H_B.T diag(weights) H_A`. Keep cross-moment singular values
strictly above `relative_cutoff * s_max` (default 1e-8), and use `U_keep V_keep.T`.
This avoids arbitrary null-space completions. The covector reference is fitted
once from the original J rows with the original fit weights and stays fixed.
Each side is independently rescaled before the cross product; the positive
global factor preserves the polar map and its relative cutoff while avoiding
uniform-scale overflow/underflow in fitting. Unrepresentable heldout energies
still fail, including nonzero norms whose squared energies underflow.
This API specifically tests **activation-only measurement ablations**, not
inverse coordinate rescaling of covectors, a causal edit, whitening, or ridge
fitting. The separately supplied-map API accepts linear/ridge maps fitted by
other workflows.

Reports include both polar ranks and the Frobenius map cosine/angle in radians.
This angle is `acos(<R_H,R_J>_F / (||R_H||_F ||R_J||_F))`, not principal angles.
Null polar rank produces null angles. Masking changes support/rank; a reduced
angle by itself does not imply better transfer. Do not interpret it as
rank-matched evidence or evidence that outliers uniquely caused disagreement.

Heldout activation errors report weighted squared prediction error and target
energy, plus their ratio, on original coordinates and dimension-masked
coordinates. Heldout rows are never selected/dropped by fit position labels:
all heldout observations keep their original evaluation weights. The original
coordinate error exposes damage to removed dimensions; the masked error
describes the retained task. A separate fixed-reference covector geometry error
is retained. Zero target energy yields a null ratio. These are geometry
measurements, **not** behavioral transfer or damage. Keep off-target and causal
behavior evaluation separately controlled and matched to intervention budgets.

## Provenance, trust and bounds

Both APIs require `provenance` with exactly:

| Field | Meaning |
| --- | --- |
| `data_kind` | `synthetic` or `captured` |
| `source_model_fingerprint`, `target_model_fingerprint` | Weight/adapter condition identities |
| `source_coordinates`, `target_coordinates` | Layer/site/basis and metric definition |
| `fit_group_ids` | Unique fit/calibration groups |
| `measurement` | Explicit fitting, ridge strength if any, centering, cotangent selection, weighting and reduction |

For captured data, `behavioral_report` is required, with exactly `protocol`,
`heldout_group_ids`, `transfer`, and `damage`. The last two are nonempty dictionaries
of finite metric values; specify budgets, controls, uncertainty and metric units
in the protocol. Behavioral heldout groups must be disjoint from fit groups.
Reports are copied, labeled `caller_supplied_unverified`, and not independently
validated. Synthetic calls may omit them (`behavioral_verification=not_evaluated`).
No real-capture experiment is performed by this implementation. Missing
behavioral results must be obtained through the separate evaluation workflow
before using captured inputs; do not manufacture a report to bypass the guard.

Inputs must be real floating strided CPU tensors. Caps: width 512, 128 supplied
support columns, 1,024 observations per split, 2,097,152 total input elements,
32 curve points including the ablation control. Shape/budget preflight precedes
copies and decompositions. Dense supplied maps and width-bounded cross moments
are allowed; ambient supported-source projectors are avoided. Workspace is
additional to float64 copies. Nonfinite or unrepresentable results fail.
Tensors, existing gradient buffers and metadata are preserved on success/failure.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_spectrum_duality.py -q
```
