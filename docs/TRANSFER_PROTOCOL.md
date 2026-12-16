# Shared causal protocol (#18)

`looking_glass.transfer_protocol` wraps the existing conservative #30 gate with
explicit concept-stem/prompt-family grouping, frozen candidate strength/artifact
plans, correction across a declared model/task/endpoint scope family, and paired
group bootstrap diagnostics. No execution, data loading, geometry claim or routes.

Register before test results: `register_protocol(spec)`. The exact JSON spec is:

- `gate_spec`: the complete #30 specification (see TRANSFER_EVIDENCE.md).
- `groups`: every fit/calibration/test group exactly once, each with `group_id`,
  `split`, `concept_stems` and `prompt_families` (nonempty unique string lists).
  Shared stems or families must be merged into one independent connected group
  before registration. They cannot appear in another group, even within a split.
- `candidate_plans`: exact candidate coverage, each with `candidate_id`,
  `artifact_fingerprint`, `strength` in [-100,100], `selected_on` equal to
  predeclared/calibration. Test-based strength selection is rejected.
- `scope_count`: total predeclared model/task/endpoint scopes (1..1024).
- `bootstrap`: seed (uint32) and replicates (128..8192).

`compile_gate(protocol)` returns the frozen #30 protocol for sealing evidence;
its alpha is divided by scope_count. #30 further divides by 4*K candidate bounds.
Registration returns derived `feasibility` diagnostics using that full correction:
actual radius, minimum radius at #30's group cap, required mean gain, and flags
for impossible gain thresholds or damage budgets requiring negative measured
damage. See TRANSFER_EVIDENCE.md for the exact precision limits. These diagnostics
do not alter the gate. Legacy envelopes without them retain their identity and
remain readable; supplied diagnostics are recomputed and checked.
Use that compiled fingerprint when calling #30 `seal_evidence`, then
`evaluate_protocol(protocol, evidence)` produces a versioned result with the
complete conservative gate decision and separate bootstrap diagnostics.
`serialize_result` detects mutation of both envelopes. Preserve the original
protocol before execution. A hash cannot attest registration timing, completeness
of a search family, truthful labels, null matching, or independent observations.

Target effect minus baseline, shuffled-anchor and random-subspace are paired by
exact case ID. Off-target baseline minus effect is separate, with adverse values
retained. Repeated prompts are averaged within each independent group, then groups
receive equal weight. Bootstrap resamples whole groups using the same resample for
all four contrasts. Sorted group IDs make input ordering immaterial. Percentiles
use linear interpolation and per-bound alpha. A local seeded RNG leaves global
random state unchanged. Bootstrap costs are capped at 2,097,152 group draws.

Percentile bootstrap intervals are descriptive, not guaranteed simultaneous bounds;
constant small samples can give zero bootstrap variance. Only the bounded Hoeffding
gate may pass/fail a claim. Missing, partial, stale, degenerate, failed-control and
failed-run evidence remains inconclusive. Observed damage failures are retained.
The declared group independence and family size are substantive producer claims;
no geometry score can substitute for the paired behavioral evidence.

`python -m pytest tests/test_transfer_protocol.py tests/test_transfer_evidence.py -q`
checks independent bootstrap arithmetic, repeat grouping, scope correction,
leakage, selection, small-sample uncertainty and retained failed/damaged runs.
