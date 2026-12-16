# Saved Bridge analysis API (#29)

`POST /api/bridge/analyze` is an authenticated, read-only route, independent of
Compare. It never acquires a model, fits a bridge, trains, launches a job, installs
hooks, changes model selection, or writes a file. Incompatible family/width captures
use the supplied #28 rectangular map. Same-shape Compare behavior is unchanged.

Request fields: `artifact_path`, `source_capture_path`, `target_capture_path`,
complete current `expected_source`/`expected_target` #28 descriptors,
`source_capture_fingerprint`, `target_capture_fingerprint`, and optional `evaluation`.
These local paths refer to previously saved #28 BridgeArtifact and BridgeCapture
safetensors files. No URLs, pickle, credential lookup or model objects are involved.
Read paths are a trusted local-user interface. Selection fingerprints reject a
replaced/stale capture; endpoint equality rejects stale model/tokenizer/lens/site
bindings. Model identity is supplied by the selector, not checked against a live model.

Python: `BridgeCapture(metadata, rows)`, `.save(path)`, `.load(path,
expected_fingerprint=...)`, and `analyze_bridge(...)`; or `run_saved_analysis(data)`.
Capture metadata is exactly `format=model-looking-glass-bridge-capture-v1`, `endpoint`
(#28 descriptor), `dataset_fingerprint`, `row_ids`, `group_ids`, `weights`.
Rows are CPU float32/64 `[n,width]`, n=1..1024. Semantic row IDs are unique;
group IDs may repeat. Positive weights are explicit. Metadata and tensor bytes are
hashed. No implicit cross-tokenizer token alignment occurs. Prepare corresponding
semantic observations before saving; equal row IDs assert the producer's pairing.
Both captures must have identical dataset/row/group/weight lists in the same order.

Geometry reports weighted squared error, null relative error for zero target energy,
thin-supported source/target energy fractions, rank tolerance, fitted/numerical rank,
singular spectrum and supported conditioning. Dense maps/projectors are avoided.
The source/target bases declare only their thin support; rectangular/rank-deficient
maps are never compared against full ambient identity. The #21 fitting API remains
a separate producer; analysis does not silently fit or recompute its provenance.

Optional evaluation link has exactly `artifact_fingerprint`, source/target capture
fingerprints, `protocol` (#18) and `evidence` (#30 or null). The model/dataset/candidate
artifact bindings and captured case/group membership must match. The result retains
the full #18 decision and protocol/evidence fingerprints for matching links.
Missing evidence is inconclusive; partial/failed evidence keeps the gate's reasons;
mismatched links return inconclusive with no decision/transfer score. Geometry alone
cannot produce pass. Reports are caller-supplied consistency checks, not attestation
of held-out execution or valid independent grouping. #40 produces these links.

Bounds: <=32 MiB per file, <=64 KiB header/capture metadata, <=2,097,152 capture
elements; combined source+target+predicted geometry elements <=2,097,152 plus
bounded #28 factors and float64 workspace. Responses contain aggregate geometry,
never the captured rows. Existing 8 MiB HTTP body/auth/origin limits apply.

`python -m pytest tests/test_bridge_analysis.py -q` checks rectangular dense oracles,
rank-zero nulls, saved roundtrips, stale/mismatched provenance, absent/partial
evaluations and HTTP authentication without touching the runtime.
