# Bridge-refit stability

`looking_glass.bridge_stability.refit_bridge_stability` is an explicit CPU
analysis of supplied captures. It calls the existing `fit_cross_modal_bridge`
ridge/rank baseline, without running or training a neural model.

Supply fit/calibration/test dictionaries with real floating CPU `source` and
`target` matrices, unique `row_ids` and per-row `group_ids`. A validated shared
transfer protocol fixes the disjoint group inventory, ordered test cases,
bootstrap seed and replicate count. Exact donor-state reuse across groups is
rejected. Calibration captures are reserved and fingerprinted, never used to
select rank, ridge or perturbations. Declare those before viewing test results.

Every bootstrap draw resamples whole fit concept groups. A group's total
weight equals its bootstrap multiplicity, distributed equally over its rows;
adding repeated views cannot inflate its weight. Fixed source/target capture
perturbations at predeclared signed scales affect fit data only. Every refit
is evaluated on the same test donor states. All draws/refits and failed
thresholds (including zero support) remain visible in the report.

Map disagreement is `||(M_refit-M_reference) Q||_F`, where Q is fixed from the
original weighted source anchors, retaining singular values strictly above
`max(absolute_singular_cutoff, rank_rtol*smax)`. This is not full-identity
comparison. The held-out supported-energy fraction and state MSE are separate
from intended transfer and off-target damage.

The required behavioral callback receives a copied mapped test matrix in
protocol case order. It returns per-row `intended_transfer` and
`off_target_damage` CPU vectors bounded in [-1,1]. Each endpoint averages
within its target/off-target cases, then equally across test groups. The
caller must compute these scores with meaningful task endpoints and matched
controls; `evaluator_id` identifies that external implementation. The report
labels scores `caller_supplied_unverified`. It does not attest callback
behavior or register its maps as causal-gate candidates.

Intervals are percentile ranges over fit-group refits, describing refit
variability only. They are not test-sampling confidence bounds and never
decide pass/fail; `decision` remains `None`. The registered transfer gate and
its fingerprints/decisions are unchanged. Configuration fingerprints bind
captures, perturbations, protocol and declared diagnostic settings.

A deterministic cross-group row derangement preserves the exact target
marginal distribution while breaking correspondence. If unequal group sizes
make that derangement impossible, it is explicitly unavailable. The symmetric
CPU counterexample has identical target marginals yet reverses held-out task
predictions and damages off-target examples under shuffled pairing.

Bounds: at most 512 rows per split, width 128, 512 refits, eight perturbation
scales and 100 million estimated fit-work units. Errors reject instead of
becoming zero effects. Tests cover an independent NumPy weighted ridge and
percentile oracle, group multiplicity, rank deficiency, shifts, leakage,
state/RNG preservation and separate behavior endpoints. These are synthetic
CPU checks, not results from a real model.

The exact quadratic Brenier/uniform convex-source W2^(1/3) theorem does not
guarantee empirical ridge or Procrustes stability, or stability of activation
clouds. Distribution similarity alone does not identify concept alignment.
