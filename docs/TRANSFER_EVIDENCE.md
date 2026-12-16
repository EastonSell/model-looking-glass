# Task-scoped transfer evidence gate (#30)

`looking_glass.transfer_evidence` evaluates saved paired behavioral scores for
one declared source/receiver model pair, task, endpoint and intervention. It
executes no models, imports no captures, fits no maps, selects no strengths and
starts no jobs. Shared protocol #18, read-only bridge API #29, scorecard UI #31
and replay runner #40 remain separate. This component supplies the local
versioned input contract and display text for those future consumers.

`register_protocol(spec)` freezes a caller-declared specification and returns
`{format, spec, fingerprint, feasibility}`. Save it **before inspecting test results**.
`seal_evidence(payload)` returns `{format, payload, fingerprint}` for saved
paired scores. `evaluate_transfer(protocol, evidence=None)` returns a bounded
JSON decision. `serialize_decision(result)` verifies its full digest before
serializing. Functions copy inputs and use no RNG, filesystem or network.

## Registration contract

Registration reports data-free `feasibility` diagnostics: the declared-group
`radius`, `per_bound_alpha`, `minimum_radius_at_group_cap` (1,024 test groups),
`required_mean_gain_exceeds`, zero-damage upper bound, and explicit feasibility
flags/issues. These use all declared candidates; #18 also applies its scope
correction before reporting. Diagnostics never relax the gate or reject an
otherwise valid protocol. Legacy v1 envelopes without this derived field remain
readable with unchanged specification fingerprints; supplied diagnostics are
recomputed and checked for tampering.

At alpha=.05 and K=1, the radius is 0.79649 for 16 independent groups and
0.09956 at the 1,024-group cap. Zero measured damage therefore cannot clear a
0.05 budget even at that cap. The flag
`damage_budget_unattainable_at_group_cap_with_zero_damage` states that specific
limitation; negative measured damage can still clear the gate. A declared
`min_improvement + radius >= 1` makes a pass impossible even at maximum gain,
and is flagged as `gain_threshold_unattainable`. Wider search/scope correction
increases both radii. More repeated prompts within a group do not help.

The specification has exactly these fields:

| Field | Contract |
| --- | --- |
| `scope` | Exactly `source_model_fingerprint`, `target_model_fingerprint` (SHA-256), and descriptive `task`, `endpoint`, `intervention` strings |
| `dataset_fingerprint` | SHA-256 of the saved cases/captures and exact scoring inputs |
| `splits` | Exactly `fit`, `calibration`, `test`: unique concept/prompt-family IDs, disjoint across splits |
| `cases` | Complete declared held-out cases: `{case_id, group_id, kind}`, where `kind` is `target` or `off_target` |
| `candidates` | Every candidate examined on test within this model/task/endpoint scope, including layers, strengths and maps |
| `min_improvement` | Required strictly exceeded paired intended-score gain, in [0,1] |
| `max_damage` | Maximum tolerated equal-concept mean baseline-minus-effect off-target score, in [0,1] |
| `familywise_alpha` | Family error budget in [0.000001,0.2] |
| `selection` | Exactly `predeclared_before_test` |
| `independence` | Exactly `independent_concept_families` |
| `uncertainty` | Exactly `bonferroni_group_hoeffding` |

Each test concept must have target **and** off-target cases; prompts within a
concept are repeated observations, not independent samples. Fit IDs used for
anchor permutation identify the independent fit-anchor units. Group all known
related prompt families/concept stems together before declaring the splits.

Every candidate has exactly:

| Field | Contract |
| --- | --- |
| `candidate_id` | Unique ID for this predeclared choice |
| `effective_hashes` | SHA-256 values keyed by `effect`, `shuffled_anchor`, `random_subspace` |
| `anchor_permutation` | Fit-anchor IDs in their shuffled assignment, in the original fit-ID order |
| `shuffled_construction` | Exactly `refit_deranged_fit_anchors` |
| `random_construction` | Exactly `matched_rank_norm_random_subspace` |

Hash the actual effective intervention in canonical declared coordinates,
including scale, supported rank/slice, centering and model binding. A new name
or seed is insufficient. The shuffled map must be fitted after deranging only
fit anchors; every assignment must change. Random maps must match the declared
rank and intervention norm. Use predeclared local seeds and retain the first
draw, including degenerate outcomes. Independent sign flips of rows used by
an uncentered PC are invalid null constructions. Do not use calibration/test
outcomes to resample controls until they fail or pass.

The gate retains identical effective intervention hashes or non-deranged
anchors as **inconclusive**, including the one-anchor case. Distinct hashes do
not guarantee distinguishable behavior: all paired null contrasts must still
pass the behavioral criterion. Future producers must verify the effective
operators and matched rank/norm before declaring `null_status="valid"`.

## Saved evidence contract

The evidence payload has exactly:

| Field | Contract |
| --- | --- |
| `protocol_fingerprint`, `candidate_id` | Exact registered protocol and candidate |
| `binding` | Exact `source_model_fingerprint`, `target_model_fingerprint`, `dataset_fingerprint`, `endpoint`, `effective_hashes` from that registration |
| `run_status` | `complete`, `failed` or `cancelled` |
| `null_status` | `valid`, `degenerate` or `undefined` |
| `control_checks` | Raw-output equality checks for `no_op`, `self_swap`, `restoration`; all must be true |
| `rows` | `{case_id, conditions}` records matched to the exact registered case set |

Each conditions dictionary supplies finite higher-is-better scores in [0,1]
for `baseline`, `no_op`, `self_swap`, `effect`, `shuffled_anchor`,
`random_subspace`, `restoration`. This local contract supports bounded success,
accuracy or predeclared bounded utility endpoints. Raw log-probabilities and
uncapped KL are unsupported. Do not clip outcomes or redefine score scaling
after observing them. The endpoint must fully declare scoring, aliases/token
boundaries, eligibility and normalization before results. Scores at no-op,
self-swap and restoration must equal baseline exactly; raw output checks are
also required because equal coarse scores alone can hide changed outputs.

Missing evidence, cases, conditions or controls stay inconclusive. Failed,
cancelled or degenerate runs, unregistered candidates and mismatched bindings
also stay inconclusive with explicit issues. Duplicate cases, leaking protocol
splits, unbounded/nonfinite/boolean scores, unknown fields and broken digests
raise `ValueError`. Do not turn these failures into absent successful rows.

These digests detect accidental corruption and stale/inconsistent provenance.
They do **not** independently prove registration time, model execution,
operator identity, raw control checks, semantic disjointness, independence or
scorer correctness. A caller can re-sign fabricated data. Preserve the actual
registered protocol, operator artifacts and replay outputs for independent
review; the gate labels this limitation in every decision. No production or
real-capture claim is established by synthetic fixtures.

## Statistical decision

For each target case, compute effect minus baseline, shuffled-anchor and
random-subspace score on the same case. Average repeated prompts within a
concept, then average the concepts equally. Off-target damage is computed
as baseline minus effect in the same way; negative damage means improvement.

Every group difference is bounded in [-1,1]. For `G` independent held-out
concept families, `K` registered candidates and family error budget `a`, each
of the four contrasts uses `alpha = a/(4*K)` and the two-sided Hoeffding bound:

```
radius = sqrt(2 * log(2 / alpha) / G)
interval = [max(-1, mean - radius), min(1, mean + radius)]
```

The union bound covers all three intended contrasts plus damage across all
registered candidates, regardless of dependence between contrasts/candidates.
Independent concept families are assumed. This interval is conservative,
including when all observed deltas are identical. Repeating one prompt or
duplicating prompts within the same declared group does not narrow it. This
contract uses bounded-score concentration, not bootstrap percentile intervals.
Small samples will often remain inconclusive; do not weaken thresholds after
seeing that result. Broader/unregistered searches require a newly frozen
protocol on fresh confirmation data through #18. This local family correction
does not cover testing additional model pairs, tasks or endpoints on the same
cases; keep this scope fixed or use fresh confirmation data and a shared
cross-scope correction designed through #18.

A **pass** requires every intended lower bound to exceed `min_improvement`
(and therefore zero), and the damage **upper bound** to be at most `max_damage`.
A point estimate within budget is insufficient. An observed mean damage breach
is explicitly **fail**, as is an intended upper bound at or below the required
gain. Otherwise unresolved uncertainty is **inconclusive**. Complete reports
retain all contrasts, uncertainty, observed budget breach and upper-bound
verdicts. Invalidly bound or incomplete evidence cannot support those estimates.

The result includes model/task/endpoint/intervention scope, candidate and
protocol/evidence fingerprints, declared group/case counts, observed case count,
each interval, correction, issues and `display_text`. Consumers must display
that scope and sample size with the state. A pass applies only to this tested
scope; it is never a universal "transfer verified" label. Geometry is absent
from the input contract and cannot produce a positive state.

## Bounds and validation

Caps: 1,024 groups per split, 4,096 cases, 128 registered candidates and 8 MiB
per JSON input/result. All work is scalar CPU arithmetic and copying bounded
metadata. No tensors, model loads, datasets, credentials, GPU jobs or routes.

Deterministic fixtures cover positive/failing/missing/inconclusive states,
independent formula oracles, paired nulls, degenerate operators/one-anchor
nulls, uncertain and breached damage, candidate-family correction, unequal
prompt counts, exact case coverage, split leaks, stale provenance, raw/score
control failures, failed runs, strict bounds, tampering and input preservation.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_transfer_evidence.py -q
```
