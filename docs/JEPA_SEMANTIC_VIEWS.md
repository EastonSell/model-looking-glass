# JEPA Semantic-View Experiment (#26)

## Scope & Protocol

`looking_glass/jepa_semantic_views.py` implements an offline, audited, small-budget
semantic-view dataset contract and matched-capacity evaluation runner:

- **Verified positives (`same_state_positive`)**: distinct paraphrases or
  translations of the **exact same underlying problem state** (`problem_state_id_a == problem_state_id_b`,
  `equivalence_verified = True`, matching canonical answer).
- **False-positive control 1 (`same_answer_different_problem`)**: pairs that
  share the same final answer by coincidence across distinct problem states
  (`problem_state_id_a != problem_state_id_b`). Audited to NEVER be labeled as
  semantic positives.
- **False-positive control 2 (`style_matched_wrong`)**: surface-style distractors
  with different answers and distinct underlying problem states.

## Audit & Leakage Guarantees

`audit_semantic_views` enforces:
1. Bounded size (`<= 2048` pairs).
2. Strict cross-split disjointness across `fit`, `calibration`, and `test` for:
   - `group_id` (concept families),
   - `problem_state_id`,
   - normalized surface view text.
3. Explicit separation of positives from negative controls in the test split.

## Frozen Downstream Evaluation & Non-Guarantee Caveat

- Backbone weights and downstream evaluators stay strictly frozen.
- This is low-rank MSE regression on frozen targets with no learned encoder;
  it is not end-to-end JEPA pretraining.
- The declared protocol is reconstructed and its fingerprint recomputed before
  training. Exact `rep_a` and `rep_b` tensor bytes, dtypes, widths and pair IDs
  are fingerprinted in the report. Both scorers must return finite [0,1] scores;
  invalid off-target values are rejected rather than clamped.
- The JEPA low-rank predictor is compared against an exact matched-capacity
  closed-form linear baseline and a shuffled-pair null control at identical rank
  and parameter count.
- The shuffled fit null must derange problem states, including when multiple
  paraphrases share a state. One fit pair or an impossible state derangement
  is rejected before training.
- Reports collapse/rank (`participation_rank`, `effective_rank`, `numerical_rank`),
  held-out geometry separated by condition kind, group-level behavioral transfer
  with paired Hoeffding intervals, and unrelated-task damage against `max_damage`.
- Paired JEPA-minus-linear and JEPA-minus-shuffled intervals compare scores on
  the same held-out concept groups. All eight reported intervals share a
  Bonferroni correction (`familywise_alpha / 8`): three models times gain and
  damage, plus two direct comparisons. Gains and both comparisons must clear
  `min_improvement`, damage's upper bound must meet `max_damage`, and the JEPA
  predictor must not collapse before the experiment reports a pass.
- **Caveat:** A common final answer is NOT semantic equivalence, and
  population-optimum / injective-rendering JEPA theory does NOT guarantee causal
  transfer for these models.
