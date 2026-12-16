import copy
import json

import pytest
import torch

from looking_glass.bridge_analysis import BridgeCapture, CAPTURE_FORMAT, analyze_bridge, run_saved_analysis
from looking_glass.transfer_protocol import compile_gate, register_protocol
from looking_glass.transfer_evidence import seal_evidence
from test_bridge_artifact import artifact
from test_transfer_protocol import shared_spec
from test_transfer_evidence import payload


def captures(bridge):
    a = torch.arange(20, dtype=torch.float64).reshape(4, 5)
    b = bridge.apply(a)
    def make(endpoint, rows):
        return BridgeCapture(dict(format=CAPTURE_FORMAT, endpoint=endpoint, dataset_fingerprint="c" * 64,
                             row_ids=["concept-0-target", "concept-0-off_target", "concept-1-target", "concept-1-off_target"],
                             group_ids=["concept-0"] * 2 + ["concept-1"] * 2, weights=[1.] * 4), rows)
    return make(bridge.manifest["source"], a), make(bridge.manifest["target"], b)


def analyze(b, a, t, evaluation=None):
    return analyze_bridge(b, a, t, expected_source=b.manifest["source"], expected_target=b.manifest["target"],
                          source_capture_fingerprint=a.fingerprint, target_capture_fingerprint=t.fingerprint, evaluation=evaluation)


def linked(b, a, t):
    s = shared_spec(2)
    base = s["gate_spec"]
    base["scope"].update(source_model_fingerprint="a" * 64, target_model_fingerprint="b" * 64)
    base["dataset_fingerprint"] = a.metadata["dataset_fingerprint"]
    s["candidate_plans"][0]["artifact_fingerprint"] = b.fingerprint
    p = register_protocol(s)
    return dict(artifact_fingerprint=b.fingerprint, source_capture_fingerprint=a.fingerprint,
                target_capture_fingerprint=t.fingerprint, protocol=p, evidence=seal_evidence(payload(compile_gate(p))))


def test_rectangular_geometry_independent_dense_oracle_and_missing_behavior():
    b = artifact()
    a, t = captures(b)
    before = a.rows.clone()
    r = analyze(b, a, t)
    assert r["geometry"]["weighted_squared_error"] == 0
    expected = float(a.rows[:, :2].square().sum() / a.rows.square().sum())
    assert r["geometry"]["source_supported_energy_fraction"] == pytest.approx(expected)
    assert r["geometry"]["numerical_rank"] == 1
    assert r["behavior"]["status"] == "inconclusive" and r["behavior"]["decision"] is None
    assert torch.equal(a.rows, before)


def test_capture_roundtrip_and_saved_request(tmp_path):
    b = artifact()
    a, t = captures(b)
    paths = [tmp_path / x for x in ("bridge", "source", "target")]
    for obj, path in zip((b, a, t), paths): obj.save(path)
    data = dict(artifact_path=str(paths[0]), source_capture_path=str(paths[1]), target_capture_path=str(paths[2]),
                expected_source=b.manifest["source"], expected_target=b.manifest["target"],
                source_capture_fingerprint=a.fingerprint, target_capture_fingerprint=t.fingerprint)
    assert run_saved_analysis(data) == analyze(b, a, t)
    data["source_capture_fingerprint"] = "f" * 64
    with pytest.raises(ValueError, match="stale"): run_saved_analysis(data)


@pytest.mark.parametrize("defect", ["rows", "groups", "weights", "dataset", "endpoint", "mutation"])
def test_mismatched_and_stale_capture_rejected(defect):
    b = artifact()
    a, t = captures(b)
    meta = copy.deepcopy(t.metadata)
    if defect == "rows": meta["row_ids"] = list(reversed(meta["row_ids"]))
    if defect == "groups": meta["group_ids"][0] = "other"
    if defect == "weights": meta["weights"][0] = 2.
    if defect == "dataset": meta["dataset_fingerprint"] = "f" * 64
    if defect == "endpoint": meta["endpoint"]["layer"] = 1
    t = BridgeCapture(meta, t.rows)
    if defect == "mutation": t.rows[0, 0] += 1
    with pytest.raises(ValueError): analyze(b, a, t)


def test_zero_rank_zero_energy_has_null_geometry():
    b = artifact(rank=0, numerical=0)
    a, t = captures(b)
    r = analyze(b, a, t)
    assert r["geometry"]["relative_squared_error"] is None
    assert r["geometry"]["target_supported_energy_fraction"] is None
    assert r["geometry"]["condition_number"] is None


@pytest.mark.parametrize("defect", [None, "partial", "artifact", "source", "scope", "candidate"])
def test_evaluation_link_is_checked_and_never_manufactures_pass(defect):
    b = artifact()
    a, t = captures(b)
    evaluation = linked(b, a, t)
    if defect == "partial":
        data = copy.deepcopy(evaluation["evidence"]["payload"])
        data["rows"].pop()
        evaluation["evidence"] = seal_evidence(data)
    if defect == "artifact": evaluation["artifact_fingerprint"] = "f" * 64
    if defect == "source": evaluation["source_capture_fingerprint"] = "f" * 64
    if defect in ("scope", "candidate"):
        s = copy.deepcopy(evaluation["protocol"]["spec"])
        if defect == "scope": s["gate_spec"]["scope"]["source_model_fingerprint"] = "f" * 64
        else: s["candidate_plans"][0]["artifact_fingerprint"] = "f" * 64
        evaluation["protocol"] = register_protocol(s)
    r = analyze(b, a, t, evaluation)["behavior"]
    assert r["status"] == "inconclusive"
    if defect in ("artifact", "source", "scope", "candidate"):
        assert r["evidence_state"] == "mismatched" and r["decision"] is None
    elif defect == "partial": assert "missing_or_undeclared_cases" in r["issues"]
    else: assert r["decision"] is not None


def test_http_route_auth_and_no_runtime_access(http_app, tmp_path, monkeypatch):
    import looking_glass.bridge_analysis as module
    state, request = http_app
    calls = []
    class NoRuntime:
        def __getattr__(self, name):
            raise AssertionError("saved analysis touched runtime")
    state.runtime = NoRuntime()
    monkeypatch.setattr(module, "run_saved_analysis", lambda data: calls.append(data) or {"read_only": True})
    assert request("POST", "/api/bridge/analyze", {}, token=False)[0] == 403
    assert request("POST", "/api/bridge/analyze", {}, token="wrong")[0] == 403
    assert calls == []
    status, body, _ = request("POST", "/api/bridge/analyze", {})
    assert status == 200 and json.loads(body) == {"read_only": True}
    assert calls == [{}]


@pytest.mark.parametrize("truncated", ["artifact", "source", "target"])
def test_truncated_saved_payload_returns_http_400(http_app, tmp_path, truncated):
    _, request = http_app
    b = artifact()
    a, t = captures(b)
    paths = {name: tmp_path / name for name in ("artifact", "source", "target")}
    for name, obj in zip(paths, (b, a, t)):
        obj.save(paths[name])
    paths[truncated].write_bytes(paths[truncated].read_bytes()[:-8])
    if truncated != "artifact":
        obj = a if truncated == "source" else t
        with pytest.raises(ValueError, match="malformed saved capture"):
            BridgeCapture.load(paths[truncated], expected_fingerprint=obj.fingerprint)
    status, body, _ = request("POST", "/api/bridge/analyze", dict(
        artifact_path=str(paths["artifact"]), source_capture_path=str(paths["source"]),
        target_capture_path=str(paths["target"]), expected_source=b.manifest["source"],
        expected_target=b.manifest["target"], source_capture_fingerprint=a.fingerprint,
        target_capture_fingerprint=t.fingerprint))
    assert status == 400
    assert "malformed" in json.loads(body)["error"]


@pytest.mark.parametrize("id_length", [24, 26])
def test_capture_save_checks_escaped_header_before_creating_file(tmp_path, id_length):
    from safetensors.torch import save
    from looking_glass.bridge_artifact import canonical
    b = artifact()
    meta = dict(format=CAPTURE_FORMAT, endpoint=b.manifest["source"], dataset_fingerprint="c" * 64,
                row_ids=[str(i).zfill(id_length) for i in range(1024)],
                group_ids=["g" * id_length] * 1024, weights=[1.] * 1024)
    capture = BridgeCapture(meta, torch.zeros(1024, 5, dtype=torch.float64))
    assert len(canonical(meta).encode()) <= 65536
    raw = save({"rows": capture.rows}, metadata={"capture": canonical(meta), "fingerprint": capture.fingerprint})
    header_size = int.from_bytes(raw[:8], "little")
    path = tmp_path / "capture.safetensors"
    if id_length == 26:
        assert header_size > 65536
        with pytest.raises(ValueError, match="header exceeds cap"):
            capture.save(path)
        assert not path.exists()
        path.write_bytes(b"existing data")
        with pytest.raises(ValueError, match="header exceeds cap"):
            capture.save(path)
        assert path.read_bytes() == b"existing data"
    else:
        assert header_size <= 65536
        capture.save(path)
        loaded = BridgeCapture.load(path, expected_fingerprint=capture.fingerprint)
        assert loaded.metadata == meta and torch.equal(loaded.rows, capture.rows)
