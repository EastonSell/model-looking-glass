# Text-to-ViT & Multimodal J-Space Bridge Falsification Pilot (#32)

## Pathway Separation

`looking_glass/multimodal_bridge_pilot.py` enforces explicit pathway declarations
that keep standalone ViT and Qwen2.5-VL pathways strictly separate:

- `standalone_vit` (`family="vit"`): `cls_token_block`, `patch_grid_block`,
  `attention`, `intermediate`.
- `qwen2_5_vl_vision_pathway` (`family="qwen2_5_vl"`): `vision_block`,
  `vision_merger` (from `#42` multimodal capture hooks).
- `qwen2_5_vl_text_decoder` (`family="qwen2_5_vl"`): `block`, `attention`, `mlp`.
- `text_decoder` (`gpt2`, `llama`, `qwen2`, `qwen3`, `qwen3_vl`): `block`,
  `attention`, `mlp`.

## Falsification Controls & Contracts

- **Matched states & token/patch correspondence**: every case records explicit
  `underlying_state_id`, `text_token_indices`, `visual_patch_indices`, and
  `damage_modality` (`image`, `text`, or `both`) across strictly disjoint
  `fit`, `calibration`, and `test` concept families. Each underlying state must
  belong to exactly one concept group across all splits; repeated views within
  that group are allowed and do not count as independent groups.
- **Comparable rank/compute budgets & nulls**: emits a real `#28`
  `BridgeArtifact` alongside a deranged `shuffled_anchor` refit and a
  matched-rank, matched-Frobenius-norm `random_subspace` null. Shuffling rotates
  complete fit groups in declared split order, pairing sorted case IDs within
  groups. The report records both the group permutation and actual case pairs.
  Every paired group must have equal target-case counts and disjoint states;
  unsupported unbalanced groups fail explicitly rather than recycling targets.
- **Control scope**: `no_op`, `self_swap`, and `restoration` rescore unchanged
  saved vectors. These check scorer determinism only. No live no-op,
  self-transfer, or restoration operation is executed or validated by this pilot.
- **Artifact precision and provenance**: scoring uses `BridgeArtifact.apply`
  with the saved float32 factors promoted to float64. The effective-map hash
  comes from those same factors. Dataset/protocol fingerprints bind exact donor
  and receiver capture bytes, dtype, shape and case ID, including held-out inputs;
  the artifact fit hash also binds the fitting captures and ridge/rank settings.
- **Evidence gate (pilot v2)**: `evidence_gate_decision` is a multimodal decision,
  distinct from a serialized `#30` decision. It requires the existing `#30`
  pooled gate **and** separate image and text damage upper bounds within budget.
  Bonferroni covers six intervals: three intended contrasts, pooled damage,
  image damage and text damage. The pooled protocol receives `4/6` of the
  familywise alpha; every interval uses `alpha/6`. Keeping the redundant pooled
  damage interval makes the composition conservative and preserves `#30`.
  The original familywise alpha must be a finite number in `[0.000001, 0.2]`
  before allocation. The allocated pooled alpha must also satisfy `#30`'s range,
  so the existing effective minimum for the pilot remains `0.0000015`.
  Modality bounds average cases within each independent concept group first,
  using only groups with that modality's off-target cases (`both` enters both).
  Missing modality evidence or inadequate precision prevents a pass; an observed
  breach in either modality fails even when pooled damage cancels to zero.
  The report includes the pre-scoring declaration, pooled protocol/decision,
  modality group counts, bounds, and local linearization error.
- **Text-only review**: callers must explicitly supply the boolean
  `text_only_pilot_reviewed`. A false value is reported and prevents a pass;
  the pilot cannot independently attest that a review took place.
- **Caveat**: Image/text similarity and existing text-decoder support do NOT
  establish causal cross-modal transfer. Review the text-only pilot outcome
  before scaling.
