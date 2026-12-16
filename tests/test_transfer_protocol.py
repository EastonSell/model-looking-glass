import copy
import math
import random

import pytest

from looking_glass import transfer_protocol as protocol
from looking_glass.transfer_evidence import seal_evidence
from test_transfer_evidence import spec, payload


def shared_spec(groups=8):
    base = spec(groups)
    return dict(gate_spec=base, groups=[dict(group_id=g, split=s, concept_stems=[g], prompt_families=["family-" + g])
                for s, ids in base["splits"].items() for g in ids],
                candidate_plans=[dict(candidate_id="candidate-0", artifact_fingerprint="a" * 64, strength=1., selected_on="calibration")],
                scope_count=2, bootstrap=dict(seed=42, replicates=128))


def test_scope_correction_and_small_constant_sample_cannot_bootstrap_pass():
    registered = protocol.register_protocol(shared_spec())
    compiled = protocol.compile_gate(registered)
    assert compiled["spec"]["familywise_alpha"] == .025
    result = protocol.evaluate_protocol(registered, seal_evidence(payload(compiled)))
    assert result["gate"]["status"] == "inconclusive"
    assert result["bootstrap"]["effect_minus_baseline"]["interval"] == pytest.approx([.8, .8])
    assert result["gate"]["uncertainty"]["per_bound_alpha"] == .05 / 8
    assert protocol.serialize_result(result)


def test_registration_feasibility_includes_all_candidate_and_scope_corrections():
    s = shared_spec(16)
    s["gate_spec"]["max_damage"] = .05
    s["gate_spec"]["candidates"].append(dict(s["gate_spec"]["candidates"][0], candidate_id="candidate-1"))
    s["candidate_plans"].append(dict(s["candidate_plans"][0], candidate_id="candidate-1"))
    registered = protocol.register_protocol(s)
    f = registered["feasibility"]
    alpha = .05 / (4 * 2 * 2)
    assert f["per_bound_alpha"] == alpha
    assert f["radius"] == pytest.approx(math.sqrt(2 * math.log(2 / alpha) / 16))
    assert f["minimum_radius_at_group_cap"] == pytest.approx(math.sqrt(2 * math.log(2 / alpha) / 1024))
    assert f == protocol.compile_gate(registered)["feasibility"]
    legacy = {k: copy.deepcopy(v) for k, v in registered.items() if k != "feasibility"}
    assert protocol.validate_protocol(legacy) == legacy
    assert protocol.compile_gate(legacy) == protocol.compile_gate(registered)
    registered["feasibility"]["damage_budget_attainable_at_zero_damage"] = True
    with pytest.raises(ValueError, match="fingerprint"):
        protocol.validate_protocol(registered)


def test_independent_bootstrap_enumeration_oracle_and_rng_preservation():
    vectors = [[i / 5, -i / 5, 0., .1] for i in range(5)]
    before = random.getstate()
    actual = protocol.paired_group_bootstrap(vectors, seed=9, replicates=128, alpha=.1)
    rng = random.Random(9)
    means = sorted(sum(rng.randrange(5) / 5 for _ in range(5)) / 5 for _ in range(128))
    def quantile(p):
        pos = 127 * p
        low = int(pos)
        return means[low] * (1 - (pos - low)) + means[min(127, low + 1)] * (pos - low)
    assert actual[0]["interval"] == pytest.approx([quantile(.05), quantile(.95)])
    assert actual[1]["interval"] == pytest.approx([-quantile(.95), -quantile(.05)])
    assert random.getstate() == before


@pytest.mark.parametrize("defect", ["concept", "family", "missing", "duplicate", "split", "test_selection", "candidate", "scope", "budget", "unknown"])
def test_rejects_leakage_and_unregistered_choices(defect):
    s = shared_spec()
    if defect == "concept": s["groups"][-1]["concept_stems"] = s["groups"][0]["concept_stems"]
    if defect == "family": s["groups"][-1]["prompt_families"] = s["groups"][0]["prompt_families"]
    if defect == "missing": s["groups"].pop()
    if defect == "duplicate": s["groups"][-1] = s["groups"][0]
    if defect == "split": s["groups"][0]["split"] = "test"
    if defect == "test_selection": s["candidate_plans"][0]["selected_on"] = "test"
    if defect == "candidate": s["candidate_plans"][0]["candidate_id"] = "not-registered"
    if defect == "scope": s["scope_count"] = 0
    if defect == "budget": s["bootstrap"]["replicates"] = 8193
    if defect == "unknown": s["geometry"] = 1.
    with pytest.raises(ValueError): protocol.register_protocol(s)


def test_missing_failed_and_damaged_runs_preserved():
    p = protocol.register_protocol(shared_spec())
    assert protocol.evaluate_protocol(p)["gate"]["status"] == "inconclusive"
    data = payload(protocol.compile_gate(p))
    data["run_status"] = "failed"
    failed = protocol.evaluate_protocol(p, seal_evidence(data))
    assert failed["bootstrap"] is None and "run_failed" in failed["gate"]["issues"]
    data["run_status"] = "complete"
    for row in data["rows"]:
        if row["case_id"].endswith("off_target"): row["conditions"]["effect"] = 0.
    damaged = protocol.evaluate_protocol(p, seal_evidence(data))
    assert damaged["gate"]["status"] == "fail"
    assert damaged["bootstrap"]["damage"]["mean"] == pytest.approx(.9)


def test_prompt_repetition_is_grouped_not_pseudoreplicated():
    s = shared_spec(2)
    s["gate_spec"]["cases"].append(dict(s["gate_spec"]["cases"][0], case_id="repeated"))
    p = protocol.register_protocol(s)
    compiled = protocol.compile_gate(p)
    data = payload(compiled)
    data["rows"][-1]["conditions"]["effect"] = .1
    r = protocol.evaluate_protocol(p, seal_evidence(data))
    assert r["bootstrap"]["effect_minus_baseline"]["mean"] == pytest.approx(.6)
    assert r["bootstrap"]["effect_minus_baseline"]["group_count"] == 2


def test_seal_tamper_and_ownership():
    s = shared_spec()
    p = protocol.register_protocol(s)
    saved = copy.deepcopy(p)
    s["scope_count"] = 99
    assert p == saved
    p["spec"]["scope_count"] = 1
    with pytest.raises(ValueError, match="fingerprint"): protocol.compile_gate(p)
    result = protocol.evaluate_protocol(saved)
    result["scope_count"] = 4
    with pytest.raises(ValueError, match="fingerprint"): protocol.serialize_result(result)
