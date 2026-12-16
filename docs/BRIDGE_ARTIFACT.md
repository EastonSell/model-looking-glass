# Bridge artifact v1 (#28)

`looking_glass.bridge_artifact.BridgeArtifact(manifest, tensors)` validates an
explicit supplied bridge without loading a model, fitting, or evaluating behavior.
Use `.save(path)` (exclusive create), `.load(path, expected_source=..., expected_target=...)`,
`.validate(...)` and `.apply(rows)`. Import does not certify transfer. Always pass
the complete current source and target descriptors when consuming an artifact.
Fingerprints detect inconsistency, not malicious forgery or truthful provenance.

One safetensors file contains four real CPU float32/float64 tensors and two metadata
strings: canonical JSON `manifest` and SHA-256 `fingerprint`. The fingerprint binds
all tensor bytes/dtypes/shapes and every manifest field. Unknown fields, including
credential fields, are rejected. Do not put credentials in symbolic IDs/revisions.

The manifest has exactly `format=model-looking-glass-bridge-v1`,
`orientation=column_target_from_source`, `source`, `target`, `scale`, and `fit`.
Each endpoint declares `fingerprint`, `tokenizer_fingerprint`, `tokenizer_revision`,
`family`, `layer`, `site`, `token_policy`, `token_selection_hash`, `lens_fingerprint`,
`lens_mode`, `width`. Fingerprints/hashes are full lowercase SHA-256 digests.
Sites are block/attention/mlp; token policy last/explicit_ids/pooled; lens mode
base_fixed/adapted/none. Even unused lens identity is explicitly hash-bound.
The model fingerprint must include weights, adapters and execution configuration;
the producer owns its completeness. Tokenizer identity includes vocabulary and
normalization/special-token configuration; revision alone is insufficient.

`fit` declares `method` (supplied/procrustes/ridge/j_covector/whitened), `fit_rank`,
`numerical_rank`, `rank_rtol`, `fit_hash`, `split_hash`, `seed`, `output_definition`
(activations/next_token_logits/selected_logits/sequence_score), `cotangent_definition`
(none/full_exact/selected_cotangent), `weighting` (uniform_prompt/uniform_group/explicit),
and `weights_hash`. Hash the full fit definition, regularization, split membership,
prompt weights and output/cotangent selections in these digests; symbolic labels
alone are not a full fit recipe.

For source width s, target width t, and fit support rank r, tensors are `left[t,r]`,
`right[s,r]`, `source_basis[s,r]`, `target_basis[t,r]`. Column convention:
`h_target = scale * left @ right.T @ h_source`; row inputs use its transpose.
The numerical rank describes the unscaled fitted map with singular cutoff strictly
greater than `rank_rtol * max(singular_values)`. Zero-scale interventions retain
their original fit rank. Rank zero is supported. Both bases are orthonormal to
1e-6 Frobenius and contain their associated factors. Supported projectors are
implicitly QQ.T; no dense ambient projector is stored or constructed. Rank checks
use an r by r core. Rectangular/rank-deficient support is never an ambient identity.

Bounds: 32 MiB read/write, 64 KiB header/manifest, width 4096, support rank 128,
2,097,152 tensor elements, apply batches <=1024 rows and <=2,097,152 input/output
elements. File reads are capped before safetensors decoding. Constructors own
copies. Mutation invalidates the fingerprint. No pickle, remote fetch, overwrite,
hooks, application routes, or model tensor access. Fitting/compression (#21/#12)
are independent producers; this schema accepts supplied maps now.

Run `python -m pytest tests/test_bridge_artifact.py -q` for rectangular/dense-oracle
roundtrips, rank-zero/deficient support, stale provenance, tamper and bounded reads.
