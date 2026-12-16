# Explicit CPU Bridge evaluation and replay (#40)

`looking_glass.bridge_evaluation.evaluate_bridge(source_model, target_model,
source_tokenizer, target_tokenizer, bridges, protocol, cases,
candidate_id=..., max_seconds=30, max_forwards=1024)` is explicit opt-in execution.
It consumes already loaded, frozen, hook-free CPU text decoders. It never fits
bridges/nulls, selects strengths, generates text, downloads models, or runs from
read-only `/api/bridge/analyze` or a visualization. GPU execution is rejected;
VRAM use is zero. Active hook-based adapters must first be materialized into an
independently fingerprinted model; runtime active-adapter orchestration is separate.
External adapter tensors are never accessed or changed.

`bridges` contains validated #28 artifacts under effect/shuffled_anchor/random_subspace.
All share exact endpoints and the #18 split hash, numerical rank, support rank and
Frobenius map norm (relative tolerance 1e-6). Nulls are supplied, never silently
fitted here. The #18 protocol must predeclare their effective hashes, deranged
anchor permutation, selected artifact/strength and test cases. Rank/norm checks
are independent of producer claims; the actual shuffled refit/random construction
and independence remain caller-supplied provenance. Degenerate/identical effective
operators cannot pass. No null is resampled after seeing a result.
Effective operators within 1e-10 relative Frobenius distance are also retained as
degenerate, even if their byte fingerprints differ through numerical noise.

Each case has exactly `case_id`, `group_id`, `kind`, `source_prompt`, `target_prompt`,
`answers` (a frozen #19 declaration). Case ordering/IDs/kinds/groups must exactly
match #18. Use `case_fingerprint(cases)` for its dataset fingerprint,
`endpoint_name(cases)` for its scope endpoint, and
`intervention_name(effect_artifact, strength)` for its intervention. Use
`effective_hashes(bridges, strength)` for candidate operator hashes. Hashes cover
effective dense maps AND supported receiver projectors (width <=256 here), plus
endpoint coordinates; no metadata-only alternate ID can hide an identical map.
Store the complete registered protocol before execution. Timing is not attested.

The source captures its specified site at the last prompt token. The receiver
edits the last prompt position during every teacher-forced answer run:

`h_new = h + strength * (bridge(h_donor) - Q_target Q_target.T h)`.

This replaces only the declared supported component; the orthogonal receiver
component remains. Source/target widths and tokenizers may differ. Only last-token
policies are currently executable. Endpoints validate full runtime weight/buffer/
config fingerprints, complete fast-tokenizer hashes, width/layer/site and case
vocabulary/context. The fixed #19 answer contrasts produce receiver-local [0,1]
scores, not cross-model likelihood calibration. Both intended and unrelated-task
damage cases are required per independent held-out group.

This is a tiny-model CPU test harness. Its 32-case limit allows at most 16
independent groups (one target and one off-target case each). At alpha=.05,
K=1 and one scope, the best possible Hoeffding radius here is **0.79649**:
each intended mean gain must exceed `min_improvement + 0.79649`, and zero
measured damage needs a budget of at least 0.79649. Negative measured damage
can offset the damage radius. More candidates or scopes make precision worse.
Useful passes under small damage budgets are therefore generally unavailable;
an inconclusive result does not establish failed transfer. The 64 MiB/model
state limit also excludes normal production-size models.

#18 registration now returns `feasibility` with the actual radius, required mean
gain, and flags for a damage budget unattainable at zero measured damage, including
at #30's 1,024-group cap (minimum radius 0.09956 at alpha=.05, K=1, one scope).
Saved reports retain these diagnostics in `protocol.feasibility`. Register and
inspect them before running. The gate and execution limits remain unchanged.

Conditions: baseline, raw no-op edit, actual self-swap arithmetic, effect,
shuffled-anchor, random-subspace and restoration rerun after edits are removed.
All no-op/self-swap/restoration logits are checked exactly against baseline across
every declared answer. Model state hashes before/after and zero remaining hooks
are checked, with scoped forward-hook cleanup on every error path. Both model
trees are held under cooperating ModelLease ownership for execution. Training
flags/gradient requirements/tensors are preserved; no optimizer exists here.

The returned `EvaluationRun` has `report`, CPU float64 `replay` tensors and optional
source/target BridgeCaptures. Versioned report fields include full #18 protocol,
#30 sealed evidence, conservative decision, controls, budget counters, effective
identities and replay index. Each case/condition index includes every receiver
block's activation at the edited position, all declared-answer token scores,
next-token top probabilities and entropy at the prompt boundary. Donor vectors
are separate replay keys. These are actual forward activations, not inferred
intermediate behavioral scores. Captures hold baseline endpoint observations.
`report['evaluation']` is the exact matching link accepted by #29. UI/replay
consumers (#31/#33) can scrub these saved layer keys without live model access.

`run.save(new_directory)` exclusively creates report.json, replay.safetensors,
source.safetensors and target.safetensors. `EvaluationRun.load(directory)` validates
report/tensor/capture fingerprints and recomputes the #18/#30 decision. It does not
execute models. Failed runs preserve partial replay/rows and an explicit failure
class, never raw exception text/private paths; the gate stays inconclusive and
no complete capture/evaluation link is published. Invalid/stale job inputs are
rejected before any forward rather than saved as legitimate experiments.

`run.field_replay(case_id)` directly exports #33's donor-replay-v1 JSON from saved
readouts; `.save` includes field-000.json etc. for every complete case. It is tested
against the actual Field parser and Bridge scorecard parser. Depth points apply
the receiver's final norm and head to each intermediate block vector, showing
logit-lens entropy/top tokens and preferred **first-token** probability mass.
This is explicitly labeled a descriptive proxy, not the multi-token behavioral
endpoint or a per-layer causal effect. `effect_size` is its difference from the
same layer's baseline; the separately linked gate still uses full teacher-forced
answer scores. Additional readout projections are counted separately from model
forwards. No live model is needed to export/reopen a saved Field replay.
The evidence link exports `observed_damage_breach: null` when the gate has no
valid damage estimate (for example, degenerate nulls), and a boolean only when
damage was measured. Consumers must display missing damage as unknown.

Bounds: <=32 cases, <=8 layers/model, width <=256, vocab <=4096, <=64 MiB state/model,
<=128 tokens/answer, <=1024 model forwards, <=60 declared seconds, <=16 MiB replay,
<=8 MiB report plus two independently bounded #29 captures. Forward count and output
allocations are preflighted. Wall time is checked before AND after every model
forward; timeout becomes a failed run. It cannot preempt a single hung Python/native
forward; use process supervision for hostile/custom model code. Only built-in local
models without remote code are supported by the CLI. No hard real-time claim.

Explicit CLI (CPU only):

```powershell
python -m looking_glass.bridge_evaluation --spec job.json --output new-bundle
```

The <=8 MiB job JSON has exactly source_model/target_model (local directories),
bridges (three local artifact paths), protocol, cases, candidate_id. Each model
directory must be <=64 MiB; model loading uses local_files_only, trust_remote_code=False,
use_safetensors=True and eager attention. CLI currently loads AutoModelForCausalLM
families; the Python API additionally accepts supported VL text decoders without
visual inputs. CLI prints only status/decision/fingerprint. No credentials are read.

`python -m pytest tests/test_bridge_evaluation.py -q` exercises a rectangular tiny
model end-to-end intervention against an independent dense oracle, five native
receiver families, real local CLI save/load, #29 replay consumption, failures across
forward stages, budget exhaustion, stale fingerprints, null degeneracy and tamper.
