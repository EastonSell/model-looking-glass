"""Shared causal protocol: connected concept/family groups and paired bootstrap.

The conservative #30 gate remains the only decision rule. No model execution.
"""
from __future__ import annotations

import copy
import math
import random

from . import transfer_evidence as gate
from .jacobian_lens import require

FORMAT = "model-looking-glass-causal-protocol-v1"
RESULT_FORMAT = "model-looking-glass-causal-result-v1"


def register_protocol(spec):
    gate._json(spec)
    require(type(spec) is dict and set(spec) == {"gate_spec", "groups", "candidate_plans", "scope_count", "bootstrap"}, "invalid shared protocol fields")
    base = gate.register_protocol(spec["gate_spec"])["spec"]
    count = spec["scope_count"]
    require(type(count) is int and 1 <= count <= 1024, "declare bounded total model/task/endpoint scope count")
    # Allocate familywise error across all declared scopes, not only this one.
    compiled = copy.deepcopy(base)
    compiled["familywise_alpha"] /= count
    require(compiled["familywise_alpha"] >= .000001, "scope correction exceeds supported alpha range")
    compiled_registration = gate.register_protocol(compiled)
    groups = spec["groups"]
    require(type(groups) is list and len(groups) == sum(map(len, base["splits"].values())), "declare every independent group")
    seen_ids, concepts, families = set(), set(), set()
    for group in groups:
        require(type(group) is dict and set(group) == {"group_id", "split", "concept_stems", "prompt_families"}, "invalid grouping schema")
        group_id, split = group["group_id"], group["split"]
        require(split in base["splits"] and group_id in base["splits"][split] and group_id not in seen_ids, "invalid/duplicate group split")
        seen_ids.add(group_id)
        for key, seen in (("concept_stems", concepts), ("prompt_families", families)):
            gate._ids(group[key], gate.MAX_CASES)
            require(not set(group[key]) & seen, "shared concepts/prompt families must be merged into one group before splitting")
            seen.update(group[key])
    plans = spec["candidate_plans"]
    require(type(plans) is list and len(plans) == len(base["candidates"]), "declare every candidate strength/artifact plan")
    seen = set()
    for plan in plans:
        require(type(plan) is dict and set(plan) == {"candidate_id", "artifact_fingerprint", "strength", "selected_on"}
                and plan["candidate_id"] in {c["candidate_id"] for c in base["candidates"]}
                and plan["candidate_id"] not in seen, "invalid/duplicate candidate plan")
        seen.add(plan["candidate_id"])
        require(gate._hex(plan["artifact_fingerprint"]) and gate._number(plan["strength"], -100., 100.)
                and plan["selected_on"] in ("predeclared", "calibration"), "invalid strength selection")
    bootstrap = spec["bootstrap"]
    require(type(bootstrap) is dict and set(bootstrap) == {"seed", "replicates"}
            and type(bootstrap["seed"]) is int and 0 <= bootstrap["seed"] < 2**32
            and type(bootstrap["replicates"]) is int and 128 <= bootstrap["replicates"] <= 8192
            and bootstrap["replicates"] * len(base["splits"]["test"]) <= 2_097_152, "invalid bootstrap budget")
    return {"format": FORMAT, "spec": copy.deepcopy(spec), "fingerprint": gate._hash(spec),
            "feasibility": compiled_registration["feasibility"]}


def validate_protocol(value):
    require(type(value) is dict and set(value) in ({"format", "spec", "fingerprint"},
            {"format", "spec", "fingerprint", "feasibility"})
            and value["format"] == FORMAT, "invalid shared protocol envelope")
    expected = register_protocol(value["spec"])
    if "feasibility" not in value:
        expected.pop("feasibility")
    require(expected == value, "shared protocol fingerprint mismatch")
    return expected


def compile_gate(protocol):
    """Return the scope-corrected #30 protocol used to seal paired evidence."""
    shared = validate_protocol(protocol)
    spec = copy.deepcopy(shared["spec"]["gate_spec"])
    spec["familywise_alpha"] /= shared["spec"]["scope_count"]
    return gate.register_protocol(spec)


def _percentile(values, p):
    ordered = sorted(values)
    index = (len(ordered) - 1) * p
    lo = math.floor(index)
    hi = math.ceil(index)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def paired_group_bootstrap(vectors, *, seed, replicates, alpha):
    """Resample independent groups together for all paired contrasts.

    Input rows are group-level vectors, never individual repeated prompts.
    Percentile intervals are descriptive and cannot override the bounded gate.
    """
    require(type(vectors) is list and 1 <= len(vectors) <= gate.MAX_GROUPS
            and all(type(v) is list and len(v) == 4 and all(gate._number(x, -1., 1.) for x in v) for v in vectors), "invalid grouped contrast vectors")
    require(type(seed) is int and 0 <= seed < 2**32 and type(replicates) is int
            and 128 <= replicates <= 8192 and len(vectors) * replicates <= 2_097_152
            and gate._number(alpha, 1e-10, .2), "invalid bootstrap settings")
    rng = random.Random(seed)
    samples = [[] for _ in range(4)]
    for _ in range(replicates):
        selected = [vectors[rng.randrange(len(vectors))] for _ in vectors]
        for i in range(4):
            samples[i].append(math.fsum(v[i] for v in selected) / len(vectors))
    return [{"mean": math.fsum(v[i] for v in vectors) / len(vectors),
             "interval": [_percentile(samples[i], alpha / 2), _percentile(samples[i], 1 - alpha / 2)],
             "group_count": len(vectors)} for i in range(4)]


def evaluate_protocol(protocol, evidence=None):
    shared = validate_protocol(protocol)
    compiled = compile_gate(shared)
    decision = gate.evaluate_transfer(compiled, evidence)
    result = {"format": RESULT_FORMAT, "protocol_fingerprint": shared["fingerprint"],
              "compiled_gate_fingerprint": compiled["fingerprint"], "gate": decision,
              "bootstrap": None, "scope_count": shared["spec"]["scope_count"],
              "uncertainty_note": "Equal independent concept-family groups; percentile bootstrap is descriptive. Only simultaneous bounded Hoeffding gate determines pass/fail/inconclusive."}
    if decision["intended"]:
        spec = compiled["spec"]
        rows = {r["case_id"]: r["conditions"] for r in evidence["payload"]["rows"]}
        vectors = []
        for group in sorted(spec["splits"]["test"]):
            target = [rows[c["case_id"]] for c in spec["cases"] if c["group_id"] == group and c["kind"] == "target"]
            off = [rows[c["case_id"]] for c in spec["cases"] if c["group_id"] == group and c["kind"] == "off_target"]
            vectors.append([math.fsum(v["effect"] - v[k] for v in target) / len(target) for k in gate.CONTRASTS]
                           + [math.fsum(v["baseline"] - v["effect"] for v in off) / len(off)])
        estimates = paired_group_bootstrap(vectors, **shared["spec"]["bootstrap"], alpha=decision["uncertainty"]["per_bound_alpha"])
        names = ["effect_minus_" + k for k in gate.CONTRASTS] + ["damage"]
        result["bootstrap"] = dict(zip(names, estimates))
    result["fingerprint"] = gate._hash(result)
    gate._json(result)
    return result


def serialize_result(value):
    require(type(value) is dict and value.get("format") == RESULT_FORMAT
            and value.get("fingerprint") == gate._hash({k: v for k, v in value.items() if k != "fingerprint"}), "shared result fingerprint mismatch")
    gate.serialize_decision(value["gate"])
    return gate._json(value)
