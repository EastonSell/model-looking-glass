"""Saved synthetic score fixtures; no models, downloads or device execution."""
import copy
import hashlib
import json
import math
import random

import pytest

from looking_glass.transfer_evidence import (
    CONDITIONS, CONTROLS, evaluate_transfer, register_protocol, seal_evidence,
    serialize_decision, validate_protocol,
)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def spec(groups=512, candidates=1):
    test = [f"concept-{i}" for i in range(groups)]
    return dict(scope=dict(source_model_fingerprint=digest("source"), target_model_fingerprint=digest("target"),
                           task="held-out country capitals", endpoint="receiver exact-answer success in [0,1]",
                           intervention="layer 0 block at declared last subject token; strength 1"),
                dataset_fingerprint=digest("saved-capture-and-prompt-dataset"),
                splits=dict(fit=["anchor-a", "anchor-b"], calibration=["cal"], test=test),
                cases=[dict(case_id=f"{g}-{k}", group_id=g, kind=k) for g in test for k in ("target", "off_target")],
                candidates=[dict(candidate_id=f"candidate-{i}", effective_hashes={k: digest(f"{i}-{k}")
                                 for k in ("effect", "shuffled_anchor", "random_subspace")},
                                 anchor_permutation=["anchor-b", "anchor-a"],
                                 shuffled_construction="refit_deranged_fit_anchors",
                                 random_construction="matched_rank_norm_random_subspace") for i in range(candidates)],
                min_improvement=.05, max_damage=.2, familywise_alpha=.05, selection="predeclared_before_test",
                independence="independent_concept_families", uncertainty="bonferroni_group_hoeffding")


def payload(protocol):
    s = protocol["spec"]
    c = s["candidates"][0]
    binding = {k: s["scope"][k] for k in ("source_model_fingerprint", "target_model_fingerprint", "endpoint")}
    binding.update(dataset_fingerprint=s["dataset_fingerprint"], effective_hashes=copy.deepcopy(c["effective_hashes"]))
    rows = []
    for case in s["cases"]:
        values = dict.fromkeys(CONDITIONS, .1 if case["kind"] == "target" else .9)
        if case["kind"] == "target": values["effect"] = .9
        rows.append(dict(case_id=case["case_id"], conditions=values))
    return dict(protocol_fingerprint=protocol["fingerprint"], candidate_id=c["candidate_id"], binding=binding,
                run_status="complete", null_status="valid", control_checks=dict.fromkeys(CONTROLS, True), rows=rows)


def decision(groups=512, mutate=None, change_spec=None):
    s = spec(groups)
    if change_spec: change_spec(s)
    p = register_protocol(s)
    e = payload(p)
    if mutate: mutate(e)
    return evaluate_transfer(p, seal_evidence(e))


def test_pass_is_scoped_serializable_and_has_independent_interval_oracle():
    p = register_protocol(spec())
    e = seal_evidence(payload(p))
    before = copy.deepcopy((p, e))
    rng = random.getstate()
    r = evaluate_transfer(p, e)
    assert r == evaluate_transfer(p, e)
    assert (p, e) == before and rng == random.getstate()
    assert r["status"] == "pass" and not r["issues"]
    alpha = .05 / 4
    radius = math.sqrt(math.log(2 / alpha) * 2 / 512)
    for control in ("baseline", "shuffled_anchor", "random_subspace"):
        estimate = r["intended"]["effect_minus_" + control]
        assert estimate["mean"] == pytest.approx(.8)
        assert estimate["interval"] == pytest.approx([.8 - radius, .8 + radius])
        assert estimate["group_count"] == 512
    assert r["damage"]["interval"] == pytest.approx([-radius, radius])
    assert r["sample_size"] == {"groups": 512, "cases": 1024}
    assert "1024/1024 cases" in r["display_text"] and "512 declared held-out" in r["display_text"]
    assert "transfer verified" not in r["display_text"].lower()
    assert json.loads(serialize_decision(r)) == r
    r["status"] = "fail"
    with pytest.raises(ValueError, match="fingerprint"): serialize_decision(r)


def test_missing_behavioral_evidence_stays_inconclusive():
    r = evaluate_transfer(register_protocol(spec()))
    assert r["status"] == "inconclusive" and r["evidence_state"] == "missing"
    assert r["issues"] == ["missing_behavioral_evidence"]
    assert r["intended"] == {} and r["observed_cases"] == 0
    assert "0/1024 cases" in r["display_text"]


@pytest.mark.parametrize("groups,expected_radius", [(16, .7964902553730511), (1024, .09956128192163138)])
def test_registration_reports_precision_and_zero_damage_budget_limit(groups, expected_radius):
    s = spec(groups)
    s["max_damage"] = .05
    p = register_protocol(s)
    f = p["feasibility"]
    assert f["radius"] == pytest.approx(expected_radius)
    assert f["minimum_radius_at_group_cap"] == pytest.approx(.09956128192163138)
    assert f["required_mean_gain_exceeds"] == pytest.approx(.05 + expected_radius)
    assert not f["damage_budget_attainable_at_zero_damage"]
    assert not f["damage_budget_attainable_at_group_cap_with_zero_damage"]
    assert "damage_budget_requires_negative_measured_damage" in f["issues"]
    assert "damage_budget_unattainable_at_group_cap_with_zero_damage" in f["issues"]
    # Precision reporting must not turn zero observed damage into a pass.
    result = evaluate_transfer(p, seal_evidence(payload(p)))
    assert result["status"] == "inconclusive"
    assert result["damage"]["radius"] == f["radius"]


def test_registration_feasibility_handles_strict_gain_and_clipped_damage_boundaries():
    s = spec(1)
    s["max_damage"] = 1.
    f = register_protocol(s)["feasibility"]
    assert f["radius"] > 1 and f["zero_damage_upper_bound"] == 1
    assert f["damage_budget_attainable_at_zero_damage"]
    assert not f["gain_threshold_attainable"] and f["issues"] == ["gain_threshold_unattainable"]
    s = spec(16)
    radius = math.sqrt(2 * math.log(160) / 16)
    s.update(min_improvement=1 - radius, max_damage=radius)
    f = register_protocol(s)["feasibility"]
    assert not f["gain_threshold_attainable"]  # Intended comparison is strict.
    assert f["damage_budget_attainable_at_zero_damage"]  # Damage comparison is inclusive.


def test_registration_diagnostics_tamper_rejected_and_legacy_identity_preserved():
    p = register_protocol(spec())
    legacy = {k: copy.deepcopy(v) for k, v in p.items() if k != "feasibility"}
    assert validate_protocol(legacy) == legacy
    assert evaluate_transfer(p, seal_evidence(payload(p))) == evaluate_transfer(legacy, seal_evidence(payload(legacy)))
    p["feasibility"]["radius"] = 0
    with pytest.raises(ValueError, match="fingerprint"):
        validate_protocol(p)


def test_geometry_cannot_enter_protocol_or_evidence():
    s = spec(2)
    s["cosine"] = 1.
    with pytest.raises(ValueError, match="protocol fields"): register_protocol(s)
    p = register_protocol(spec(2))
    e = payload(p)
    e["geometry"] = dict(cka=1., cosine=1.)
    with pytest.raises(ValueError, match="evidence fields"): seal_evidence(e)


def test_constant_small_sample_cannot_pass_on_zero_bootstrap_variance():
    r = decision(groups=2)
    assert r["status"] == "inconclusive"
    assert r["damage"]["mean"] == 0. and r["damage"]["interval"][1] > .2
    assert "damage_upper_bound_exceeds_budget" in r["issues"]
    assert r["intended"]["effect_minus_shuffled_anchor"]["interval"][0] < 0.


def test_damage_observed_breach_is_explicit_failure_even_with_target_gain():
    def change(e):
        for row in e["rows"]:
            if row["case_id"].endswith("off_target"): row["conditions"]["effect"] = .4
    r = decision(mutate=change)
    assert r["status"] == "fail" and r["damage"]["observed_breach"]
    assert r["damage"]["mean"] == pytest.approx(.5)
    assert "observed_damage_budget_breach" in r["issues"]
    assert all(v["clears_threshold"] for v in r["intended"].values())


def test_damage_uncertainty_can_block_a_positive_point_estimate():
    def change(e):
        for row in e["rows"]:
            if row["case_id"].endswith("off_target"): row["conditions"]["effect"] = .8
    r = decision(mutate=change)
    assert r["status"] == "inconclusive"
    assert not r["damage"]["observed_breach"]
    assert r["damage"]["mean"] == pytest.approx(.1)
    assert r["damage"]["interval"][1] > .2


def test_transfer_worse_than_null_is_failure():
    def change(e):
        for row in e["rows"]:
            if row["case_id"].endswith("target") and not row["case_id"].endswith("off_target"):
                row["conditions"]["shuffled_anchor"] = 1.
                row["conditions"]["effect"] = .5
    r = decision(mutate=change)
    assert r["status"] == "fail"
    assert r["intended"]["effect_minus_shuffled_anchor"]["interval"][1] < 0.


def test_no_advantage_over_null_is_inconclusive_despite_baseline_improvement():
    def change(e):
        for row in e["rows"]:
            row["conditions"]["shuffled_anchor"] = row["conditions"]["effect"]
    r = decision(mutate=change)
    assert r["status"] == "inconclusive"
    assert r["intended"]["effect_minus_baseline"]["clears_threshold"]
    assert not r["intended"]["effect_minus_shuffled_anchor"]["clears_threshold"]


def test_sweep_correction_is_fixed_before_results_and_can_change_verdict():
    def limits(s): s["max_damage"] = .16
    r = decision(change_spec=limits)
    assert r["status"] == "pass"
    s = spec(candidates=128)
    limits(s)
    p = register_protocol(s)
    r = evaluate_transfer(p, seal_evidence(payload(p)))
    assert r["status"] == "inconclusive"
    assert r["uncertainty"]["per_bound_alpha"] == pytest.approx(.05 / (4 * 128))
    assert r["damage"]["radius"] == pytest.approx(math.sqrt(2 * math.log(2 * 4 * 128 / .05) / 512))


def test_groups_get_equal_weight_despite_repeated_prompts():
    s = spec(2)
    s["cases"].extend([dict(case_id=f"repeat-{i}", group_id="concept-1", kind="target") for i in range(7)])
    p = register_protocol(s)
    e = payload(p)
    for row in e["rows"]:
        if row["case_id"] == "concept-0-target": row["conditions"]["effect"] = .1
    r = evaluate_transfer(p, seal_evidence(e))
    assert r["intended"]["effect_minus_baseline"]["mean"] == pytest.approx(.4)
    assert r["intended"]["effect_minus_baseline"]["group_count"] == 2


def test_case_order_does_not_change_pairing_or_decision():
    p = register_protocol(spec(8))
    e = payload(p)
    baseline = evaluate_transfer(p, seal_evidence(e))
    e["rows"].reverse()
    changed = evaluate_transfer(p, seal_evidence(e))
    assert changed["evidence_fingerprint"] != baseline["evidence_fingerprint"]
    assert changed["intended"] == baseline["intended"]
    assert changed["damage"] == baseline["damage"]
    assert changed["status"] == baseline["status"]


@pytest.mark.parametrize("control", ["baseline", "shuffled_anchor", "random_subspace"])
def test_each_intended_contrast_is_required(control):
    def change(e):
        for row in e["rows"]:
            if row["case_id"].endswith("off_target"): continue
            row["conditions"][control] = row["conditions"]["effect"]
            if control == "baseline":
                for c in CONTROLS: row["conditions"][c] = row["conditions"]["baseline"]
    r = decision(mutate=change)
    assert r["status"] == "inconclusive"
    assert not r["intended"]["effect_minus_" + control]["clears_threshold"]


@pytest.mark.parametrize("mutation,issue", [
    ("protocol", "protocol_binding_mismatch"), ("candidate", "unregistered_candidate"),
    ("model", "provenance_binding_mismatch"), ("dataset", "provenance_binding_mismatch"),
    ("endpoint", "provenance_binding_mismatch"), ("operator", "provenance_binding_mismatch"),
    ("missing_row", "missing_or_undeclared_cases"), ("foreign_row", "missing_or_undeclared_cases"),
    ("condition", "missing_condition_scores"), ("raw_control", "raw_controls_missing_or_failed"),
    ("missing_control", "raw_controls_missing_or_failed"), ("score_control", "control_scores_changed"),
    ("failed", "run_failed"), ("cancelled", "run_cancelled"), ("degenerate", "null_degenerate"),
    ("undefined", "null_undefined"),
])
def test_invalid_or_incomplete_evidence_never_passes(mutation, issue):
    p = register_protocol(spec(2))
    e = payload(p)
    if mutation == "protocol": e["protocol_fingerprint"] = digest("other")
    elif mutation == "candidate": e["candidate_id"] = "not-registered"
    elif mutation == "model": e["binding"]["target_model_fingerprint"] = digest("other")
    elif mutation == "dataset": e["binding"]["dataset_fingerprint"] = digest("other")
    elif mutation == "endpoint": e["binding"]["endpoint"] = "other endpoint"
    elif mutation == "operator": e["binding"]["effective_hashes"]["effect"] = digest("other")
    elif mutation == "missing_row": e["rows"].pop()
    elif mutation == "foreign_row": e["rows"][0]["case_id"] = "foreign"
    elif mutation == "condition": e["rows"][0]["conditions"].pop("shuffled_anchor")
    elif mutation == "raw_control": e["control_checks"]["no_op"] = False
    elif mutation == "missing_control": e["control_checks"].pop("restoration")
    elif mutation == "score_control": e["rows"][0]["conditions"]["self_swap"] = .2
    elif mutation in ("failed", "cancelled"): e["run_status"] = mutation
    else: e["null_status"] = mutation
    r = evaluate_transfer(p, seal_evidence(e))
    assert r["status"] == "inconclusive" and issue in r["issues"]


@pytest.mark.parametrize("kind", ["identical", "not_deranged", "one_anchor"])
def test_nulls_must_change_the_effective_intervention(kind):
    s = spec(2)
    c = s["candidates"][0]
    if kind == "identical": c["effective_hashes"]["shuffled_anchor"] = c["effective_hashes"]["effect"]
    elif kind == "one_anchor":
        s["splits"]["fit"] = ["anchor-a"]
        c["anchor_permutation"] = ["anchor-a"]
    else: c["anchor_permutation"] = ["anchor-a", "anchor-b"]
    p = register_protocol(s)
    r = evaluate_transfer(p, seal_evidence(payload(p)))
    assert r["status"] == "inconclusive"
    expected = "identical_effective_interventions" if kind == "identical" else "shuffled_anchors_not_deranged"
    assert expected in r["issues"]


@pytest.mark.parametrize("mutation", ["split", "kind", "groups", "duplicate_case", "alpha", "threshold", "selection",
                                     "independence", "uncertainty", "permutation", "null_recipe", "hash", "size"])
def test_registration_rejects_malformed_or_leaking_protocol(mutation):
    s = spec(2)
    if mutation == "split": s["splits"]["calibration"] = ["anchor-a"]
    elif mutation == "kind": s["cases"][0]["kind"] = "geometry"
    elif mutation == "groups": s["cases"] = s["cases"][:2]
    elif mutation == "duplicate_case": s["cases"][1]["case_id"] = s["cases"][0]["case_id"]
    elif mutation == "alpha": s["familywise_alpha"] = True
    elif mutation == "threshold": s["max_damage"] = float("nan")
    elif mutation == "selection": s["selection"] = "best_test_result"
    elif mutation == "independence": s["independence"] = "individual_prompts"
    elif mutation == "uncertainty": s["uncertainty"] = "uncorrected_bootstrap"
    elif mutation == "permutation": s["candidates"][0]["anchor_permutation"] = ["concept-0", "concept-1"]
    elif mutation == "null_recipe": s["candidates"][0]["shuffled_construction"] = "independent_sign_flips"
    elif mutation == "hash": s["dataset_fingerprint"] = "not-a-hash"
    else: s["splits"]["test"] = [f"g-{i}" for i in range(1025)]
    with pytest.raises(ValueError): register_protocol(s)


@pytest.mark.parametrize("mutation", ["protocol", "evidence", "duplicate", "infinite", "unbounded", "boolean"])
def test_tampered_or_malformed_evidence_is_rejected(mutation):
    p = register_protocol(spec(2))
    raw = payload(p)
    if mutation == "protocol":
        p["spec"]["min_improvement"] = .9
        with pytest.raises(ValueError, match="fingerprint"): validate_protocol(p)
    elif mutation == "evidence":
        sealed = seal_evidence(raw)
        sealed["payload"]["rows"][0]["conditions"]["effect"] = 0.
        with pytest.raises(ValueError, match="fingerprint"): evaluate_transfer(p, sealed)
    else:
        if mutation == "duplicate": raw["rows"].append(raw["rows"][0])
        elif mutation == "infinite": raw["rows"][0]["conditions"]["effect"] = float("inf")
        elif mutation == "unbounded": raw["rows"][0]["conditions"]["effect"] = 1.1
        else: raw["rows"][0]["conditions"]["effect"] = True
        with pytest.raises(ValueError): seal_evidence(raw)
