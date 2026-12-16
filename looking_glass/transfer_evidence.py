"""Pure saved-evidence gate for one declared model pair and bounded score endpoint.

No model execution, protocol persistence, geometry input, or application routes.
Caller-supplied provenance is checked for consistency, not independently attested.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math

from .jacobian_lens import require

PROTOCOL_FORMAT = "model-looking-glass-transfer-protocol-v1"
EVIDENCE_FORMAT = "model-looking-glass-transfer-evidence-v1"
RESULT_FORMAT = "model-looking-glass-transfer-decision-v1"
MAX_BYTES = 8 * 1024**2
MAX_CASES = 4096
MAX_GROUPS = 1024
CONDITIONS = ("baseline", "no_op", "self_swap", "effect", "shuffled_anchor", "random_subspace", "restoration")
CONTRASTS = ("baseline", "shuffled_anchor", "random_subspace")
CONTROLS = ("no_op", "self_swap", "restoration")


def _json(value):
    try:
        raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError("requires finite JSON") from error
    require(len(raw.encode("utf-8")) <= MAX_BYTES, "JSON exceeds size cap")
    return raw


def _hash(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _text(value, maximum=512):
    return type(value) is str and bool(value.strip()) and len(value) <= maximum


def _hex(value):
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _number(value, lower, upper):
    return type(value) in (int, float) and math.isfinite(value) and lower <= value <= upper


def _ids(values, maximum):
    require(type(values) is list and 1 <= len(values) <= maximum
            and all(_text(x, 128) for x in values) and len(set(values)) == len(values), "invalid unique IDs")


def _spec(spec):
    _json(spec)
    require(type(spec) is dict and set(spec) == {"scope", "dataset_fingerprint", "splits", "cases", "candidates",
            "min_improvement", "max_damage", "familywise_alpha", "selection", "independence", "uncertainty"},
            "declare exactly the transfer protocol fields")
    scope = spec["scope"]
    require(type(scope) is dict and set(scope) == {"source_model_fingerprint", "target_model_fingerprint",
            "task", "endpoint", "intervention"}, "declare model/task/endpoint/intervention scope")
    require(all(_hex(scope[k]) for k in ("source_model_fingerprint", "target_model_fingerprint"))
            and all(_text(scope[k]) for k in ("task", "endpoint", "intervention"))
            and _hex(spec["dataset_fingerprint"]), "invalid scope/fingerprints")
    require(spec["selection"] == "predeclared_before_test"
            and spec["independence"] == "independent_concept_families"
            and spec["uncertainty"] == "bonferroni_group_hoeffding", "declare selection/independence/uncertainty")
    require(_number(spec["min_improvement"], 0., 1.) and _number(spec["max_damage"], 0., 1.)
            and _number(spec["familywise_alpha"], .000001, .2), "invalid thresholds/alpha")
    splits = spec["splits"]
    require(type(splits) is dict and set(splits) == {"fit", "calibration", "test"}, "declare three concept splits")
    groups = []
    for name in ("fit", "calibration", "test"):
        _ids(splits[name], MAX_GROUPS)
        groups.extend(splits[name])
    require(len(groups) == len(set(groups)), "concept/prompt-family splits must be disjoint")
    cases = spec["cases"]
    require(type(cases) is list and 2 <= len(cases) <= MAX_CASES, "invalid bounded cases")
    for case in cases:
        require(type(case) is dict and set(case) == {"case_id", "group_id", "kind"}
                and _text(case["case_id"], 128) and case["group_id"] in splits["test"]
                and case["kind"] in ("target", "off_target"), "invalid declared test case")
    _ids([c["case_id"] for c in cases], MAX_CASES)
    require({c["group_id"] for c in cases} == set(splits["test"]), "cases must cover the exact test groups")
    require(all({c["kind"] for c in cases if c["group_id"] == g} == {"target", "off_target"}
                for g in splits["test"]), "each concept requires target and off-target cases")
    candidates = spec["candidates"]
    require(type(candidates) is list and 1 <= len(candidates) <= 128, "declare all swept candidates")
    ids = []
    for candidate in candidates:
        require(type(candidate) is dict and set(candidate) == {"candidate_id", "effective_hashes", "anchor_permutation",
                "shuffled_construction", "random_construction"}, "invalid candidate/control schema")
        ids.append(candidate["candidate_id"])
        hashes = candidate["effective_hashes"]
        require(type(hashes) is dict and set(hashes) == {"effect", "shuffled_anchor", "random_subspace"}
                and all(_hex(h) for h in hashes.values()), "declare effective intervention hashes")
        require(candidate["shuffled_construction"] == "refit_deranged_fit_anchors"
                and candidate["random_construction"] == "matched_rank_norm_random_subspace", "invalid null constructions")
        permutation = candidate["anchor_permutation"]
        require(type(permutation) is list and len(permutation) == len(splits["fit"])
                and all(type(x) is str for x in permutation) and sorted(permutation) == sorted(splits["fit"]),
                "anchor permutation must cover only fit anchors")
    _ids(ids, 128)
    return copy.deepcopy(spec)


def _feasibility(spec):
    """Data-free precision diagnostics; never relax or replace the decision rule."""
    alpha = spec["familywise_alpha"] / (4 * len(spec["candidates"]))
    groups = len(spec["splits"]["test"])
    radius = math.sqrt(2 * math.log(2 / alpha) / groups)
    minimum_radius = math.sqrt(2 * math.log(2 / alpha) / MAX_GROUPS)
    zero_damage_ok = min(1., radius) <= spec["max_damage"]
    cap_zero_damage_ok = min(1., minimum_radius) <= spec["max_damage"]
    gain_possible = 1. - radius > spec["min_improvement"]
    issues = []
    if not zero_damage_ok:
        issues.append("damage_budget_requires_negative_measured_damage")
    if not cap_zero_damage_ok:
        issues.append("damage_budget_unattainable_at_group_cap_with_zero_damage")
    if not gain_possible:
        issues.append("gain_threshold_unattainable")
    return {"test_groups": groups, "max_test_groups": MAX_GROUPS, "candidate_count": len(spec["candidates"]),
            "per_bound_alpha": alpha, "radius": radius, "minimum_radius_at_group_cap": minimum_radius,
            "required_mean_gain_exceeds": spec["min_improvement"] + radius,
            "zero_damage_upper_bound": min(1., radius), "damage_budget_attainable_at_zero_damage": zero_damage_ok,
            "damage_budget_attainable_at_group_cap_with_zero_damage": cap_zero_damage_ok,
            "gain_threshold_attainable": gain_possible, "issues": issues}


def register_protocol(spec):
    """Freeze caller-declared scope/splits/cases/nulls/thresholds before test results.

    Store this return value before evaluation. The digest detects later changes;
    it cannot prove when the caller registered the protocol or inspected data.
    Scores are predeclared higher-is-better values bounded in [0,1].
    """
    spec = _spec(spec)
    return {"format": PROTOCOL_FORMAT, "spec": spec, "fingerprint": _hash(spec), "feasibility": _feasibility(spec)}


def validate_protocol(protocol):
    require(type(protocol) is dict and set(protocol) in ({"format", "spec", "fingerprint"},
            {"format", "spec", "fingerprint", "feasibility"})
            and protocol["format"] == PROTOCOL_FORMAT, "invalid protocol envelope")
    result = register_protocol(protocol["spec"])
    # Existing v1 envelopes remain usable; diagnostics are derived, not identity.
    if "feasibility" not in protocol:
        result.pop("feasibility")
    require(result == protocol, "protocol fingerprint mismatch")
    return result


def seal_evidence(payload):
    """Seal supplied paired score rows and run provenance, without executing them."""
    _json(payload)
    require(type(payload) is dict and set(payload) == {"protocol_fingerprint", "candidate_id", "binding",
            "run_status", "null_status", "control_checks", "rows"}, "invalid evidence fields")
    require(_hex(payload["protocol_fingerprint"]) and _text(payload["candidate_id"], 128)
            and payload["run_status"] in ("complete", "failed", "cancelled")
            and payload["null_status"] in ("valid", "degenerate", "undefined"), "invalid evidence identity/status")
    binding = payload["binding"]
    require(type(binding) is dict and set(binding) == {"source_model_fingerprint", "target_model_fingerprint",
            "dataset_fingerprint", "endpoint", "effective_hashes"}
            and all(_hex(binding[k]) for k in ("source_model_fingerprint", "target_model_fingerprint", "dataset_fingerprint"))
            and _text(binding["endpoint"]), "invalid evidence binding")
    require(type(binding["effective_hashes"]) is dict and set(binding["effective_hashes"]) == set(CONTRASTS[1:]) | {"effect"}
            and all(_hex(h) for h in binding["effective_hashes"].values()), "invalid bound effective hashes")
    checks = payload["control_checks"]
    require(type(checks) is dict and set(checks) <= set(CONTROLS)
            and all(type(v) is bool for v in checks.values()), "invalid raw control checks")
    rows = payload["rows"]
    require(type(rows) is list and len(rows) <= MAX_CASES, "too many evidence rows")
    seen = set()
    for row in rows:
        require(type(row) is dict and set(row) == {"case_id", "conditions"} and _text(row["case_id"], 128)
                and row["case_id"] not in seen, "invalid/duplicate evidence case")
        seen.add(row["case_id"])
        values = row["conditions"]
        require(type(values) is dict and set(values) <= set(CONDITIONS)
                and all(_number(v, 0., 1.) for v in values.values()), "scores must be bounded [0,1]")
    return {"format": EVIDENCE_FORMAT, "payload": copy.deepcopy(payload), "fingerprint": _hash(payload)}


def _evidence(value):
    require(type(value) is dict and set(value) == {"format", "payload", "fingerprint"}
            and value["format"] == EVIDENCE_FORMAT, "invalid evidence envelope")
    result = seal_evidence(value["payload"])
    require(result == value, "evidence fingerprint mismatch")
    return result


def _interval(values, alpha):
    # Independent groups, bounded differences in [-1,1]. This is conservative
    # even for a constant sample, unlike zero-width bootstrap intervals.
    mean = math.fsum(values) / len(values)
    radius = math.sqrt(2 * math.log(2 / alpha) / len(values))
    return {"mean": mean, "interval": [max(-1., mean - radius), min(1., mean + radius)],
            "group_count": len(values), "radius": radius}


def evaluate_transfer(protocol, evidence=None):
    """Return pass/fail/inconclusive for this registered task and sample only.

    Three paired intended contrasts and a damage contrast are simultaneously
    bounded across every registered candidate. Missing/invalidly bound evidence
    stays inconclusive. Malformed/unsealed inputs raise ValueError.
    """
    registered = validate_protocol(protocol)
    spec = registered["spec"]
    groups = spec["splits"]["test"]
    result = {"format": RESULT_FORMAT, "status": "inconclusive", "evidence_state": "missing", "issues": [],
              "protocol_fingerprint": registered["fingerprint"], "evidence_fingerprint": None,
              "scope": copy.deepcopy(spec["scope"]), "sample_size": {"groups": len(groups), "cases": len(spec["cases"])},
              "observed_cases": 0, "candidate_id": None, "intended": {}, "damage": None,
              "thresholds": {"min_improvement": spec["min_improvement"], "max_damage": spec["max_damage"]},
              "provenance": "caller_supplied_consistency_checked; registration timing and execution not independently attested",
              "uncertainty": {"method": spec["uncertainty"], "familywise_alpha": spec["familywise_alpha"],
                              "candidate_count": len(spec["candidates"]), "simultaneous_bounds": 4 * len(spec["candidates"])}}
    if evidence is None:
        result["issues"].append("missing_behavioral_evidence")
        return _finish(result)
    sealed = _evidence(evidence)
    payload = sealed["payload"]
    result.update(evidence_fingerprint=sealed["fingerprint"], candidate_id=payload["candidate_id"],
                  evidence_state="present", observed_cases=len(payload["rows"]))
    issues = result["issues"]
    candidate = next((c for c in spec["candidates"] if c["candidate_id"] == payload["candidate_id"]), None)
    if payload["protocol_fingerprint"] != registered["fingerprint"]:
        issues.append("protocol_binding_mismatch")
    expected = {k: spec["scope"][k] for k in ("source_model_fingerprint", "target_model_fingerprint", "endpoint")}
    expected["dataset_fingerprint"] = spec["dataset_fingerprint"]
    if candidate is None:
        issues.append("unregistered_candidate")
    else:
        expected["effective_hashes"] = candidate["effective_hashes"]
        if payload["binding"] != expected:
            issues.append("provenance_binding_mismatch")
        if len(set(candidate["effective_hashes"].values())) != 3:
            issues.append("identical_effective_interventions")
        if any(a == b for a, b in zip(spec["splits"]["fit"], candidate["anchor_permutation"])):
            issues.append("shuffled_anchors_not_deranged")
    if payload["run_status"] != "complete":
        issues.append("run_" + payload["run_status"])
    if payload["null_status"] != "valid":
        issues.append("null_" + payload["null_status"])
    if payload["control_checks"] != dict.fromkeys(CONTROLS, True):
        issues.append("raw_controls_missing_or_failed")
    declared = {c["case_id"]: c for c in spec["cases"]}
    rows = {r["case_id"]: r["conditions"] for r in payload["rows"]}
    if set(rows) != set(declared):
        issues.append("missing_or_undeclared_cases")
    if any(set(v) != set(CONDITIONS) for v in rows.values()):
        issues.append("missing_condition_scores")
    if issues:
        return _finish(result)
    if any(v[c] != v["baseline"] for v in rows.values() for c in CONTROLS):
        issues.append("control_scores_changed")
        return _finish(result)
    alpha = spec["familywise_alpha"] / (4 * len(spec["candidates"]))
    result["uncertainty"]["per_bound_alpha"] = alpha

    def grouped(kind, left, right):
        values = {g: [] for g in groups}
        for case_id, case in declared.items():
            if case["kind"] == kind:
                values[case["group_id"]].append(rows[case_id][left] - rows[case_id][right])
        return [math.fsum(values[g]) / len(values[g]) for g in groups]

    for control in CONTRASTS:
        estimate = _interval(grouped("target", "effect", control), alpha)
        estimate["clears_threshold"] = estimate["interval"][0] > spec["min_improvement"]
        result["intended"]["effect_minus_" + control] = estimate
    damage = _interval(grouped("off_target", "baseline", "effect"), alpha)
    damage["budget"] = spec["max_damage"]
    damage["observed_breach"] = damage["mean"] > spec["max_damage"]
    damage["upper_bound_within_budget"] = damage["interval"][1] <= spec["max_damage"]
    result["damage"] = damage
    if damage["observed_breach"]:
        issues.append("observed_damage_budget_breach")
    elif not damage["upper_bound_within_budget"]:
        issues.append("damage_upper_bound_exceeds_budget")
    for name, estimate in result["intended"].items():
        if not estimate["clears_threshold"]:
            issues.append(name + "_not_established")
    ruled_out = any(v["interval"][1] <= spec["min_improvement"] for v in result["intended"].values())
    if damage["observed_breach"] or ruled_out:
        result["status"] = "fail"
    elif not issues:
        result["status"] = "pass"
    return _finish(result)


def _finish(result):
    scope = result["scope"]
    size = result["sample_size"]
    result["display_text"] = (f"{result['status'].capitalize()}: {scope['task']} / {scope['endpoint']}; "
                              f"models {scope['source_model_fingerprint'][:12]} -> {scope['target_model_fingerprint'][:12]}; "
                              f"intervention: {scope['intervention']}; "
                              f"{result['observed_cases']}/{size['cases']} cases, {size['groups']} declared held-out concept families. "
                              "Applies only to this model pair, intervention, endpoint and registered candidate family.")
    result["fingerprint"] = _hash(result)
    _json(result)
    return result


def serialize_decision(result):
    """Serialize a decision only if its full digest still matches."""
    require(type(result) is dict and result.get("format") == RESULT_FORMAT
            and result.get("fingerprint") == _hash({k: v for k, v in result.items() if k != "fingerprint"}),
            "decision fingerprint mismatch")
    return _json(result)
