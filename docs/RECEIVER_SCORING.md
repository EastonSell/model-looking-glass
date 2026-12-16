# Receiver-local answer scorer (#19)

`looking_glass.receiver_scoring` provides `register_answers(spec)`,
`prepare_answers(tokenizer, prompt, declaration)` and
`score_answers(forward, prepared, declaration, receiver_fingerprint=...)`.
The explicit forward callback receives a token-ID list and returns CPU floating
logits `[sequence,vocab]`. It owns model lifetime, hook cleanup and execution budget.
No downloads, generation, model loading, fitting or routes occur in the scorer.
The runner may implement callbacks for an already loaded receiver under one lease.

The frozen spec has exactly `receiver_fingerprint`, `tokenizer_fingerprint`,
`answers` (2..8 `{answer_id,text}` entries), `preferred_ids` (proper nonempty subset),
`boundary`, `leading_space`, `bos`, `eos`, `length_normalization`, `endpoint`.
Use `tokenizer_fingerprint(tokenizer)` with a serializable fast tokenizer: the
backend vocabulary, added tokens, normalizer, pretokenizer, postprocessor and
special IDs are hashed. Transient backend truncation/padding settings are excluded,
so earlier batched calls cannot make a tokenizer stale. This corrected identity
requires regenerating declarations that used the earlier state-dependent hash;
existing mismatches still fail closed rather than being silently rebound.
Receiver identity must include current weights/adapters and execution config.
Fingerprints check caller consistency, not preregistration time or model identity
attestation. Store the declaration before testing and bind it into the #18 endpoint.

`joint_prefix` tokenizes prompt and prompt+answer without automatic special tokens,
requiring the prompt IDs to remain an exact prefix. Merging across the boundary
fails; use a declared delimiter or explicit `separate_tokens` policy. The latter
concatenates separately tokenized prompt/answer IDs and describes that exact token
sequence, which may differ from ordinary joint text tokenization. No offset guess
silently drops a boundary token. Leading space is preserve or prepend (exactly one
space; prepend rejects an already whitespace-prefixed answer). BOS none/prepend
and EOS exclude/append are explicit. A causal prefix and nonempty answer tokens
are required. Distinct answers collapsing to one token sequence are rejected.
No chat template is applied; a caller supplies any fully declared prompt wrapper.

Teacher forcing reads each answer token from the previous position's float64
log-softmax. The final answer token is omitted from forward input. Results retain
per-token log probabilities, sum and declared sum/mean normalized scores. Mean
includes EOS when appended. Softmax across declared answer scores yields restricted
answer probabilities; this is a declared contrast, not unconditional success or
cross-model calibration. `preferred_mass` in [0,1] or unique-argmax `accuracy`
can feed #30 paired evidence. All exact ties score accuracy zero. Report actual
generated exact-match success separately if that is the desired endpoint.

Compare intervention versus baseline within the same receiver and answer spec.
Aggregate those paired [0,1] endpoints by independent groups using #18. Raw
sequence likelihoods are not calibrated across tokenizers/models. Never use KL
over unrelated token IDs; within-receiver full-vocabulary off-target KL remains
valid when the receiver vocabulary is fixed. This scorer reports no such KL.

Caps: 8192 prompt characters, 2048 per answer, 128 total causal tokens per answer,
4,194,304 forward-logit elements, 16 MiB tokenizer metadata. The callback must
preflight allocations before its model forward; postflight checks cannot prevent
an arbitrary callback from allocating memory. Results and preparation are hashed;
mutation/stale declarations/tokenizers/receiver IDs fail. No tensors are modified.

`python -m pytest tests/test_receiver_scoring.py -q` includes hand-computed
multi-token/EOS/length arithmetic, tokenizer boundary/UNK failures and native
teacher-forcing parity for five tiny decoder families, without downloads.
