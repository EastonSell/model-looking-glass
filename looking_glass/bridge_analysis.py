"""Read-only rectangular Bridge diagnostics over explicitly supplied saved rows."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import torch

from .bridge_artifact import BridgeArtifact, MAX_BYTES, MAX_ELEMENTS, _endpoint, _tensor_hash, canonical, digest, hex64
from .jacobian_lens import require
from .transfer_protocol import compile_gate, evaluate_protocol, validate_protocol

CAPTURE_FORMAT = "model-looking-glass-bridge-capture-v1"
FORMAT = "model-looking-glass-bridge-analysis-v1"


class BridgeCapture:
    """Saved observations with explicit semantic row pairing, no live binding."""

    def __init__(self, metadata, rows):
        canonical(metadata)
        require(type(metadata) is dict and set(metadata) == {"format", "endpoint", "dataset_fingerprint", "row_ids", "group_ids", "weights"}
                and metadata["format"] == CAPTURE_FORMAT and hex64(metadata["dataset_fingerprint"]), "invalid capture metadata")
        _endpoint(metadata["endpoint"])
        require(torch.is_tensor(rows) and rows.device.type == "cpu" and rows.layout == torch.strided
                and rows.dtype in (torch.float32, torch.float64) and rows.ndim == 2
                and 1 <= rows.shape[0] <= 1024 and rows.shape[1] == metadata["endpoint"]["width"]
                and rows.numel() <= MAX_ELEMENTS and bool(torch.isfinite(rows).all()), "invalid bounded capture rows")
        for key in ("row_ids", "group_ids"):
            values = metadata[key]
            require(type(values) is list and len(values) == len(rows)
                    and all(type(v) is str and 0 < len(v) <= 128 for v in values), "invalid capture row/group IDs")
        require(len(set(metadata["row_ids"])) == len(rows), "duplicate capture row IDs")
        weights = metadata["weights"]
        import math
        require(type(weights) is list and len(weights) == len(rows)
                and all(type(w) in (int, float) and math.isfinite(w) and 0 < w <= 1e6 for w in weights), "invalid capture weights")
        self.metadata, self.rows = copy.deepcopy(metadata), rows.detach().clone().contiguous()
        self.fingerprint = self._fingerprint()

    def _fingerprint(self):
        return digest({"metadata": self.metadata, "rows": _tensor_hash(self.rows)})

    def validate(self, expected_fingerprint):
        require(hex64(expected_fingerprint) and expected_fingerprint == self.fingerprint == self._fingerprint(), "stale/mutated saved capture")
        return self

    def save(self, path):
        from safetensors.torch import save
        self.validate(self.fingerprint)
        raw = save({"rows": self.rows}, metadata={"capture": canonical(self.metadata), "fingerprint": self.fingerprint})
        require(len(raw) <= MAX_BYTES, "capture file exceeds cap")
        require(0 < int.from_bytes(raw[:8], "little") <= 65536, "capture header exceeds cap")
        with Path(path).open("xb") as stream: stream.write(raw)

    @classmethod
    def load(cls, path, *, expected_fingerprint):
        from safetensors import SafetensorError
        from safetensors.torch import load
        with Path(path).open("rb") as stream: raw = stream.read(MAX_BYTES + 1)
        require(8 <= len(raw) <= MAX_BYTES, "invalid capture file size")
        size = int.from_bytes(raw[:8], "little")
        require(0 < size <= 65536 and size + 8 <= len(raw), "capture header exceeds cap")
        try:
            header = json.loads(raw[8:8 + size])
            meta = header["__metadata__"]
            require(set(meta) == {"capture", "fingerprint"}, "invalid capture file metadata")
            tensors = load(raw)
            require(set(tensors) == {"rows"}, "unexpected capture tensors")
            result = cls(json.loads(meta["capture"]), tensors["rows"])
            require(result.fingerprint == meta["fingerprint"], "capture file fingerprint mismatch")
            return result.validate(expected_fingerprint)
        except (KeyError, TypeError, UnicodeError, json.JSONDecodeError, SafetensorError) as exc:
            raise ValueError("malformed saved capture") from exc


def _behavior(bridge, source, target, evaluation):
    missing = {"status": "inconclusive", "evidence_state": "missing", "issues": ["missing_behavioral_evaluation"], "decision": None}
    if evaluation is None: return missing
    require(type(evaluation) is dict and set(evaluation) == {"artifact_fingerprint", "source_capture_fingerprint", "target_capture_fingerprint", "protocol", "evidence"}, "invalid saved evaluation link")
    p = validate_protocol(evaluation["protocol"])
    spec = compile_gate(p)["spec"]
    candidate = None if evaluation["evidence"] is None else evaluation["evidence"].get("payload", {}).get("candidate_id")
    plan = next((c for c in p["spec"]["candidate_plans"] if c["candidate_id"] == candidate), None)
    pairs = {c["case_id"]: c["group_id"] for c in spec["cases"]}
    matches = (evaluation["artifact_fingerprint"] == bridge.fingerprint
               and evaluation["source_capture_fingerprint"] == source.fingerprint
               and evaluation["target_capture_fingerprint"] == target.fingerprint
               and spec["scope"]["source_model_fingerprint"] == bridge.manifest["source"]["fingerprint"]
               and spec["scope"]["target_model_fingerprint"] == bridge.manifest["target"]["fingerprint"]
               and spec["dataset_fingerprint"] == source.metadata["dataset_fingerprint"]
               and all(pairs.get(r) == g for r, g in zip(source.metadata["row_ids"], source.metadata["group_ids"]))
               and (candidate is None or plan is not None and plan["artifact_fingerprint"] == bridge.fingerprint))
    if not matches:
        return dict(missing, evidence_state="mismatched", issues=["evaluation_binding_mismatch"])
    result = evaluate_protocol(p, evaluation["evidence"])
    return {"status": result["gate"]["status"], "evidence_state": result["gate"]["evidence_state"],
            "issues": result["gate"]["issues"], "decision": result,
            "protocol_fingerprint": p["fingerprint"], "evidence_fingerprint": result["gate"]["evidence_fingerprint"]}


@torch.inference_mode()
def analyze_bridge(bridge, source, target, *, expected_source, expected_target,
                   source_capture_fingerprint, target_capture_fingerprint, evaluation=None):
    bridge.validate(expected_source=expected_source, expected_target=expected_target)
    source.validate(source_capture_fingerprint)
    target.validate(target_capture_fingerprint)
    require(source.metadata["endpoint"] == expected_source and target.metadata["endpoint"] == expected_target, "capture endpoint does not match bridge")
    for key in ("dataset_fingerprint", "row_ids", "group_ids", "weights"):
        require(source.metadata[key] == target.metadata[key], "saved observations require exact semantic row/group/weight pairing")
    require(source.rows.numel() + target.rows.numel() + len(source.rows) * expected_target["width"] <= MAX_ELEMENTS, "analysis memory element budget exceeded")
    a, b = source.rows.double(), target.rows.double()
    predicted = bridge.apply(a)
    w = torch.tensor(source.metadata["weights"], dtype=torch.float64)
    w /= w.sum()
    def energy(value):
        result = float((value.square() * w[:, None]).sum())
        import math
        require(math.isfinite(result), "geometry energy overflow")
        return result
    qs, qt = bridge.tensors["source_basis"].double(), bridge.tensors["target_basis"].double()
    residual, reference = energy(predicted - b), energy(b)
    source_energy, target_energy = energy(a), reference
    source_supported, target_supported = energy(a @ qs), energy(b @ qt)
    fit = bridge.manifest["fit"]
    singular = torch.linalg.svdvals((qt.T @ bridge.tensors["left"].double()) @ (qs.T @ bridge.tensors["right"].double()).T)
    keep = singular > singular.max() * fit["rank_rtol"] if len(singular) else torch.zeros(0, dtype=torch.bool)
    report = {"format": FORMAT, "artifact_fingerprint": bridge.fingerprint,
              "source_capture_fingerprint": source.fingerprint, "target_capture_fingerprint": target.fingerprint,
              "source": copy.deepcopy(expected_source), "target": copy.deepcopy(expected_target),
              "sample_size": {"rows": len(a), "groups": len(set(source.metadata["group_ids"]))},
              "geometry": {"weighted_squared_error": residual, "target_energy": reference,
                           "relative_squared_error": residual / reference if reference else None,
                           "source_supported_energy_fraction": source_supported / source_energy if source_energy else None,
                           "target_supported_energy_fraction": target_supported / target_energy if target_energy else None,
                           "fit_rank": fit["fit_rank"], "numerical_rank": fit["numerical_rank"],
                           "singular_values": singular.tolist(), "rank_rtol": fit["rank_rtol"],
                           "condition_number": float(singular[0] / singular[keep][-1]) if bool(keep.any()) else None},
              "behavior": _behavior(bridge, source, target, evaluation),
              "scope": "Saved supplied-map geometry on declared thin support; no fitting, live model execution or geometry-only transfer claim."}
    report["fingerprint"] = digest(report)
    return report


def run_saved_analysis(data):
    """Authenticated route helper, reads only named local artifacts; no AppState."""
    required = {"artifact_path", "source_capture_path", "target_capture_path", "expected_source", "expected_target", "source_capture_fingerprint", "target_capture_fingerprint"}
    require(type(data) is dict and required <= set(data) <= required | {"evaluation"}, "invalid saved analysis request")
    for key in ("artifact_path", "source_capture_path", "target_capture_path"):
        require(type(data[key]) is str and 0 < len(data[key]) <= 4096, "invalid bounded artifact path")
    bridge = BridgeArtifact.load(data["artifact_path"], expected_source=data["expected_source"], expected_target=data["expected_target"])
    source = BridgeCapture.load(data["source_capture_path"], expected_fingerprint=data["source_capture_fingerprint"])
    target = BridgeCapture.load(data["target_capture_path"], expected_fingerprint=data["target_capture_fingerprint"])
    return analyze_bridge(bridge, source, target, **{k: data[k] for k in ("expected_source", "expected_target", "source_capture_fingerprint", "target_capture_fingerprint")}, evaluation=data.get("evaluation"))
