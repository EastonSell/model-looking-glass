"""Bounded, fingerprint-bound low-rank bridge interchange. No model execution."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from pathlib import Path

import torch

from .jacobian_lens import require

FORMAT = "model-looking-glass-bridge-v1"
MAX_BYTES = 32 * 1024**2
MAX_ELEMENTS = 2_097_152
MAX_WIDTH = 4096
MAX_RANK = 128
TENSORS = {"left", "right", "source_basis", "target_basis"}


def canonical(value):
    try:
        raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("requires finite JSON") from exc
    require(len(raw.encode()) <= 65536, "metadata exceeds byte cap")
    return raw


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def hex64(value):
    return type(value) is str and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _symbol(value):
    return type(value) is str and re.fullmatch(r"[A-Za-z0-9_.:/-]{1,128}", value) is not None


def _fields(value, fields):
    require(type(value) is dict and set(value) == set(fields.split()), "missing/unknown manifest fields")


def _endpoint(value):
    _fields(value, "fingerprint tokenizer_fingerprint tokenizer_revision family layer site token_policy token_selection_hash lens_fingerprint lens_mode width")
    require(all(hex64(value[k]) for k in ("fingerprint", "tokenizer_fingerprint", "token_selection_hash", "lens_fingerprint")), "invalid endpoint fingerprint")
    require(_symbol(value["family"]) and _symbol(value["tokenizer_revision"]), "invalid family/revision")
    require(type(value["layer"]) is int and 0 <= value["layer"] < 256
            and type(value["width"]) is int and 1 <= value["width"] <= MAX_WIDTH, "invalid layer/width")
    require(value["site"] in ("block", "attention", "mlp")
            and value["token_policy"] in ("last", "explicit_ids", "pooled")
            and value["lens_mode"] in ("base_fixed", "adapted", "none"), "invalid endpoint coordinates")


def validate_manifest(manifest):
    canonical(manifest)
    _fields(manifest, "format orientation source target scale fit")
    require(manifest["format"] == FORMAT and manifest["orientation"] == "column_target_from_source", "unsupported bridge version/orientation")
    _endpoint(manifest["source"])
    _endpoint(manifest["target"])
    require(type(manifest["scale"]) in (int, float) and math.isfinite(manifest["scale"])
            and abs(manifest["scale"]) <= 1e6, "invalid bridge scale")
    fit = manifest["fit"]
    _fields(fit, "method fit_rank numerical_rank rank_rtol fit_hash split_hash seed output_definition cotangent_definition weighting weights_hash")
    require(fit["method"] in ("supplied", "procrustes", "ridge", "j_covector", "whitened")
            and fit["output_definition"] in ("activations", "next_token_logits", "selected_logits", "sequence_score")
            and fit["cotangent_definition"] in ("none", "full_exact", "selected_cotangent")
            and fit["weighting"] in ("uniform_prompt", "uniform_group", "explicit"), "invalid fit definition")
    require(all(hex64(fit[k]) for k in ("fit_hash", "split_hash", "weights_hash")), "invalid fit hashes")
    require(type(fit["fit_rank"]) is int and type(fit["numerical_rank"]) is int
            and 0 <= fit["numerical_rank"] <= fit["fit_rank"] <= MAX_RANK
            and fit["fit_rank"] <= min(manifest[e]["width"] for e in ("source", "target")), "invalid fit rank")
    require(type(fit["seed"]) is int and 0 <= fit["seed"] < 2**32
            and type(fit["rank_rtol"]) in (int, float) and 0 < fit["rank_rtol"] < 1, "invalid seed/rank tolerance")
    return copy.deepcopy(manifest)


def _tensor_hash(tensor):
    t = tensor.contiguous()
    h = hashlib.sha256(str((str(t.dtype), list(t.shape))).encode())
    h.update(t.numpy().tobytes())
    return h.hexdigest()


def _norm(value):
    largest = float(value.abs().max()) if value.numel() else 0.
    result = largest * float((value / largest).norm()) if largest else 0.
    require(math.isfinite(result), "bridge factor norm overflow")
    return result


class BridgeArtifact:
    """Map h_target = scale * left @ right.T @ h_source; projectors are thin QQ.T.

    Import validates supplied provenance, not truth of fitting or causal transfer.
    Public tensors are owned copies; validate() detects later mutation.
    """

    def __init__(self, manifest, tensors):
        self.manifest = validate_manifest(manifest)
        require(type(tensors) is dict and set(tensors) == TENSORS, "invalid bridge tensor keys")
        r = self.manifest["fit"]["fit_rank"]
        shapes = {"left": (self.manifest["target"]["width"], r),
                  "right": (self.manifest["source"]["width"], r),
                  "source_basis": (self.manifest["source"]["width"], r),
                  "target_basis": (self.manifest["target"]["width"], r)}
        require(sum(t.numel() for t in tensors.values() if torch.is_tensor(t)) <= MAX_ELEMENTS, "bridge element budget exceeded")
        for key, value in tensors.items():
            require(torch.is_tensor(value) and value.device.type == "cpu" and value.layout == torch.strided
                    and value.dtype in (torch.float32, torch.float64) and tuple(value.shape) == shapes[key], "invalid bridge tensor shape/dtype/device")
            require(bool(torch.isfinite(value).all()), "nonfinite bridge tensor")
        self.tensors = {k: t.detach().clone().contiguous() for k, t in tensors.items()}
        left, right, qs, qt = (self.tensors[k].double() for k in ("left", "right", "source_basis", "target_basis"))
        for q in (qs, qt):
            require(float((q.T @ q - torch.eye(r, dtype=torch.float64)).norm()) <= 1e-6, "support basis is not orthonormal")
        require(_norm(right - qs @ (qs.T @ right)) <= 1e-6 * _norm(right)
                and _norm(left - qt @ (qt.T @ left)) <= 1e-6 * _norm(left), "factors outside declared support")
        # r x r SVD; never form an ambient map or projector.
        singular = torch.linalg.svdvals((qt.T @ left) @ (qs.T @ right).T)
        require(bool(torch.isfinite(singular).all()), "bridge spectrum overflow")
        numerical = int((singular > singular.max() * self.manifest["fit"]["rank_rtol"]).sum()) if r else 0
        require(numerical == self.manifest["fit"]["numerical_rank"], "numerical rank mismatch")
        self.fingerprint = self._fingerprint()

    def _fingerprint(self):
        return digest({"manifest": self.manifest, "tensors": {k: _tensor_hash(t) for k, t in sorted(self.tensors.items())}})

    def validate(self, *, expected_source=None, expected_target=None):
        require(self._fingerprint() == self.fingerprint, "bridge mutated after validation")
        for endpoint, expected in (("source", expected_source), ("target", expected_target)):
            if expected is not None:
                require(expected == self.manifest[endpoint], "stale/incompatible bridge endpoint")
        return self

    def apply(self, rows):
        self.validate()
        require(torch.is_tensor(rows) and rows.device.type == "cpu" and rows.ndim == 2
                and rows.is_floating_point() and rows.shape[1] == self.manifest["source"]["width"]
                and rows.numel() <= MAX_ELEMENTS and rows.shape[0] <= 1024, "invalid bounded source rows")
        require(rows.shape[0] * self.manifest["target"]["width"] <= MAX_ELEMENTS
                and bool(torch.isfinite(rows).all()), "bridge output budget/nonfinite input")
        result = self.manifest["scale"] * ((rows.double() @ self.tensors["right"].double()) @ self.tensors["left"].double().T)
        require(bool(torch.isfinite(result).all()), "bridge application overflow")
        return result

    def save(self, path):
        from safetensors.torch import save
        self.validate()
        raw = save(self.tensors, metadata={"manifest": canonical(self.manifest), "fingerprint": self.fingerprint})
        require(len(raw) <= MAX_BYTES, "bridge file exceeds byte cap")
        # Exclusive create: never overwrite an existing artifact.
        with Path(path).open("xb") as stream:
            stream.write(raw)

    @classmethod
    def load(cls, path, *, expected_source=None, expected_target=None):
        from safetensors import SafetensorError
        from safetensors.torch import load
        with Path(path).open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
        require(8 <= len(raw) <= MAX_BYTES, "invalid bridge file size")
        header_size = int.from_bytes(raw[:8], "little")
        require(0 < header_size <= 65536 and 8 + header_size <= len(raw), "bridge header exceeds cap")
        try:
            def unique(pairs):
                result = {}
                for key, value in pairs:
                    require(key not in result, "duplicate JSON key")
                    result[key] = value
                return result
            header = json.loads(raw[8:8 + header_size], object_pairs_hook=unique)
            meta = header["__metadata__"]
            require(set(meta) == {"manifest", "fingerprint"}, "invalid file metadata")
            manifest = json.loads(meta["manifest"], object_pairs_hook=unique)
            validate_manifest(manifest)
            require(hex64(meta["fingerprint"]), "invalid artifact fingerprint")
            tensors = load(raw)
            result = cls(manifest, tensors)
            require(result.fingerprint == meta["fingerprint"], "artifact fingerprint mismatch")
            return result.validate(expected_source=expected_source, expected_target=expected_target)
        except (KeyError, TypeError, UnicodeError, json.JSONDecodeError, SafetensorError) as exc:
            raise ValueError("malformed bridge artifact") from exc
