import copy
import json

import pytest
import torch

from looking_glass.bridge_artifact import BridgeArtifact, FORMAT


def endpoint(width, name="a"):
    return dict(fingerprint=name * 64, tokenizer_fingerprint="c" * 64,
                tokenizer_revision="revision-1", family="synthetic", layer=0, site="block",
                token_policy="last", token_selection_hash="d" * 64,
                lens_fingerprint="e" * 64, lens_mode="base_fixed", width=width)


def artifact(source=5, target=3, rank=2, numerical=1):
    manifest = dict(format=FORMAT, orientation="column_target_from_source",
                    source=endpoint(source), target=endpoint(target, "b"), scale=-.5,
                    fit=dict(method="supplied", fit_rank=rank, numerical_rank=numerical,
                             rank_rtol=1e-8, fit_hash="f" * 64, split_hash="a" * 64, seed=17,
                             output_definition="activations", cotangent_definition="none",
                             weighting="uniform_group", weights_hash="b" * 64))
    qs, qt = torch.eye(source, dtype=torch.float64)[:, :rank], torch.eye(target, dtype=torch.float64)[:, :rank]
    values = torch.tensor([2.] * numerical + [0.] * (rank - numerical), dtype=torch.float64)
    return BridgeArtifact(manifest, dict(left=qt * values, right=qs, source_basis=qs, target_basis=qt))


@pytest.mark.parametrize("shape", [(5, 3, 2, 1), (3, 5, 2, 2), (4, 4, 0, 0)])
def test_rectangular_rank_deficient_roundtrip(tmp_path, shape):
    bridge = artifact(*shape)
    path = tmp_path / "bridge.safetensors"
    bridge.save(path)
    loaded = BridgeArtifact.load(path, expected_source=bridge.manifest["source"], expected_target=bridge.manifest["target"])
    assert loaded.fingerprint == bridge.fingerprint
    rows = torch.arange(2 * shape[0], dtype=torch.float64).reshape(2, -1)
    dense = bridge.manifest["scale"] * bridge.tensors["left"] @ bridge.tensors["right"].T
    assert torch.equal(loaded.apply(rows), rows @ dense.T)
    assert all(torch.equal(loaded.tensors[k], v) for k, v in bridge.tensors.items())
    with pytest.raises(FileExistsError):
        bridge.save(path)


@pytest.mark.parametrize("key", list(endpoint(3)))
def test_stale_endpoint_fields_rejected(tmp_path, key):
    bridge = artifact()
    path = tmp_path / "bridge.safetensors"
    bridge.save(path)
    changed = copy.deepcopy(bridge.manifest["source"])
    changed[key] = "changed"
    with pytest.raises(ValueError, match="stale"):
        BridgeArtifact.load(path, expected_source=changed)


@pytest.mark.parametrize("field,value", [("format", "v99"), ("orientation", "row"), ("scale", float("nan")), ("api_key", "secret")])
def test_invalid_manifest(field, value):
    bridge = artifact()
    bridge.manifest[field] = value
    with pytest.raises(ValueError):
        BridgeArtifact(bridge.manifest, bridge.tensors)


@pytest.mark.parametrize("key", ["source", "fit", "target"])
def test_missing_provenance(key):
    bridge = artifact()
    del bridge.manifest[key]
    with pytest.raises(ValueError):
        BridgeArtifact(bridge.manifest, bridge.tensors)


@pytest.mark.parametrize("defect", ["shape", "nan", "rank", "basis", "support", "dtype", "extra"])
def test_bad_tensors(defect):
    bridge = artifact()
    tensors = bridge.tensors
    if defect == "shape": tensors["left"] = tensors["left"][:1]
    if defect == "nan": tensors["right"][0, 0] = float("inf")
    if defect == "rank": tensors["left"][:, 1] = tensors["target_basis"][:, 1]
    if defect == "basis": tensors["source_basis"] *= 2
    if defect == "support": tensors["right"][-1, 0] = 1
    if defect == "dtype": tensors["left"] = tensors["left"].half()
    if defect == "extra": tensors["extra"] = torch.ones(1)
    with pytest.raises(ValueError):
        BridgeArtifact(bridge.manifest, tensors)


def test_mutation_and_ownership():
    b = artifact()
    owned = BridgeArtifact(b.manifest, b.tensors)
    b.tensors["left"].zero_()
    assert owned.tensors["left"].abs().sum() > 0
    with pytest.raises(ValueError, match="mutated"):
        b.apply(torch.ones(1, 5))


@pytest.mark.parametrize("amplitude", [1e-10, 1e-200])
def test_tiny_factors_cannot_hide_entirely_unsupported_map(amplitude):
    b = artifact()
    tensors = {k: t.clone() for k, t in b.tensors.items()}
    tensors["right"].zero_()
    tensors["right"][-1, 0] = amplitude
    manifest = copy.deepcopy(b.manifest)
    manifest["fit"]["numerical_rank"] = 0
    with pytest.raises(ValueError, match="outside"):
        BridgeArtifact(manifest, tensors)


@pytest.mark.parametrize("raw", [b"", b"not a safetensors file", (65537).to_bytes(8, "little") + b"x" * 65537,
    (2).to_bytes(8, "little") + b"{}"])
def test_malformed_file(tmp_path, raw):
    path = tmp_path / "bad"
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        BridgeArtifact.load(path)


def test_forged_manifest_and_file_budget(tmp_path, monkeypatch):
    from safetensors.torch import save
    import looking_glass.bridge_artifact as module
    b = artifact()
    manifest = copy.deepcopy(b.manifest)
    manifest["scale"] = 1
    path = tmp_path / "bad"
    path.write_bytes(save(b.tensors, metadata={"manifest": json.dumps(manifest), "fingerprint": b.fingerprint}))
    with pytest.raises(ValueError, match="fingerprint"):
        BridgeArtifact.load(path)
    monkeypatch.setattr(module, "MAX_BYTES", 10)
    with pytest.raises(ValueError, match="size"):
        BridgeArtifact.load(path)
    with pytest.raises(ValueError, match="byte cap"):
        b.save(tmp_path / "too_large")
    assert not (tmp_path / "too_large").exists()


def test_truncated_tensor_payload_is_malformed_value_error(tmp_path):
    path = tmp_path / "truncated.safetensors"
    artifact().save(path)
    path.write_bytes(path.read_bytes()[:-8])
    with pytest.raises(ValueError, match="malformed bridge artifact"):
        BridgeArtifact.load(path)
