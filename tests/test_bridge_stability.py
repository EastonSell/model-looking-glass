import copy
import json
import random

import numpy as np
import pytest
import torch

from looking_glass.bridge_stability import refit_bridge_stability
from looking_glass.transfer_protocol import register_protocol
from test_transfer_protocol import shared_spec


def fixture(unequal=False, rank_deficient=False):
    p = register_protocol(shared_spec(2))
    def capture(x, prefix, groups):
        x = torch.tensor(x, dtype=torch.float64)
        if rank_deficient:
            # Distinct concept groups retain distinct donor states after collapse.
            zero = x[:, 0] == 0
            x[zero, 0] = .2 * x[zero, 1].sign()
            x[:, 1] = 0.
        return dict(source=x, target=x.clone(), row_ids=[f"{prefix}-{i}" for i in range(len(x))], group_ids=groups)
    x = [[1., 0.], [0., 1.], [.7, .7], [-1., 0.], [0., -1.], [-.7, -.7]]
    labels = ["anchor-a"]*3 + ["anchor-b"]*3
    if unequal:
        # Repeated views remain in one group and get total group weight 1/2.
        x += [x[0]]
        labels += ["anchor-a"]
    fit = capture(x, "fit", labels)
    calibration = capture([[.3, .2], [.4, -.3]], "cal", ["cal"]*2)
    test = capture([[2., .3], [1.9, -.4], [-2., .2], [-1.7, -.5]], "test", ["concept-0"]*2 + ["concept-1"]*2)
    cases = p["spec"]["gate_spec"]["cases"]
    test["row_ids"] = [c["case_id"] for c in cases]
    goal = test["source"][:, 0] > 0
    def behavior(mapped):
        correct = ((mapped[:, 0] > 0) == goal).double()
        return dict(intended_transfer=correct-.5, off_target_damage=1.-correct)
    return fit, calibration, test, p, behavior


def run(parts=None, **kwargs):
    fit, cal, test, p, behavior = fixture() if parts is None else parts
    return refit_bridge_stability(fit, cal, test, protocol=p, rank=2,
                                   behavioral_evaluator=behavior, evaluator_id="synthetic sign readout v1", **kwargs)


def test_real_fitter_and_shuffled_marginal_counterexample(monkeypatch):
    import looking_glass.bridge_stability as module
    calls = []
    original = module.fit_cross_modal_bridge
    def observed(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(module, "fit_cross_modal_bridge", observed)
    r = run()
    assert len(calls) == 130  # reference, shuffle, 128 group refits
    assert r["reference"]["intended_transfer"] == .5
    assert r["reference"]["off_target_damage"] == 0.
    assert r["shuffled_pair_control"]["intended_transfer"] == -.5
    assert r["shuffled_pair_control"]["off_target_damage"] == 1.
    fit = fixture()[0]
    y = fit["target"].numpy()
    shuffled = y[r["shuffled_row_permutation"]]
    # Exact equal empirical distributions do not identify paired concepts.
    assert sorted(map(tuple, y)) == sorted(map(tuple, shuffled))
    assert r["source_supported_rank"] == 2
    assert r["heldout_supported_energy_fraction"] == pytest.approx(1.)
    assert r["decision"] is None


def test_bootstrap_matches_independent_numpy_group_weighted_ridge_and_percentiles():
    fit, cal, test, p, behavior = fixture()
    # Add inconsistency, so refit intervals have nonzero width.
    fit["target"][0, 0] += .6
    r = run((fit, cal, test, p, behavior))
    x, y, tx = (v.numpy() for v in (fit["source"], fit["target"], test["source"]))
    labels, groups = fit["group_ids"], p["spec"]["gate_spec"]["splits"]["fit"]
    def numpy_fit(draw):
        w = np.array([draw.count(g)/len(draw)/labels.count(g) for g in labels])
        return np.linalg.solve(x.T @ (w[:, None]*x) + 1e-4*np.eye(2), x.T @ (w[:, None]*y)).T
    reference = numpy_fit(groups)
    expected, disagreements = [], []
    for draw, actual in zip(r["bootstrap_draws"], r["curves"][0]["refits"]):
        matrix = numpy_fit(draw)
        mse = np.mean(np.sum((tx @ matrix.T-test["target"].numpy())**2, axis=1))
        expected.append(mse)
        disagreements.append(np.linalg.norm(matrix-reference))
        assert actual["heldout_state_mse"] == pytest.approx(mse, abs=1e-14)
        assert actual["supported_map_disagreement"] == pytest.approx(disagreements[-1], abs=1e-14)
    summary = r["curves"][0]["summaries"]["heldout_state_mse"]
    assert summary["interval"] == pytest.approx(np.quantile(expected, [.025, .975]))
    assert summary["mean"] == pytest.approx(np.mean(expected))
    assert summary["interval"][1] > summary["interval"][0]


def test_controlled_fit_shift_keeps_all_test_states_fixed_and_retains_damage():
    parts = fixture()
    seen = []
    behavior = parts[-1]
    def observed(mapped):
        seen.append(mapped.clone())
        return behavior(mapped)
    parts = (*parts[:-1], observed)
    r = run(parts, perturbation_scales=(0., -3.), target_perturbation=parts[0]["target"])
    assert r["curves"][0]["summaries"]["intended_transfer"]["interval"] == [.5, .5]
    assert r["curves"][1]["summaries"]["intended_transfer"]["interval"] == [-.5, -.5]
    assert r["curves"][1]["summaries"]["off_target_damage"]["interval"] == [1., 1.]
    assert all(v.shape == parts[2]["target"].shape for v in seen)
    assert r["configuration"]["target_perturbation"]


def test_unequal_group_sizes_not_row_bootstrap_and_unsupported_energy():
    parts = fixture(unequal=True, rank_deficient=True)
    # An unsupported held-out coordinate must not be silently counted as support.
    parts[2]["source"][:, 1] = torch.tensor([1., 2., 3., 4.])
    r = run(parts)
    assert r["source_supported_rank"] == 1
    x = parts[2]["source"]
    assert r["heldout_supported_energy_fraction"] == pytest.approx(float(x[:, 0].square().sum()/x.square().sum()))
    assert all(len(draw) == 2 for draw in r["bootstrap_draws"])
    assert r["shuffled_pair_control"] is None
    assert r["shuffled_unavailable_reason"] == "no_cross_group_row_derangement"


def test_reproducible_preserves_inputs_rng_and_calibration_is_reserved():
    parts = fixture()
    originals = copy.deepcopy(parts[:4])
    state, torch_state, numpy_state = random.getstate(), torch.random.get_rng_state(), np.random.get_state()
    a, b = run(parts), run(parts)
    assert a == b
    assert random.getstate() == state
    assert torch.equal(torch_state, torch.random.get_rng_state())
    assert np.array_equal(numpy_state[1], np.random.get_state()[1])
    for split, saved in zip(parts[:3], originals[:3]):
        for key in ("source", "target"):
            assert torch.equal(split[key], saved[key])
    assert parts[3] == originals[3]
    parts[1]["target"].mul_(10.)
    c = run(parts)
    assert c["curves"] == a["curves"]
    assert c["configuration_fingerprint"] != a["configuration_fingerprint"]
    json.dumps(a, allow_nan=False)


def test_behavioral_callback_cannot_mutate_fixed_test_states():
    parts = fixture()
    before = parts[2]["source"].clone()
    def mutate(mapped):
        mapped.zero_()
        return dict(intended_transfer=torch.zeros(len(mapped)), off_target_damage=torch.ones(len(mapped)))
    r = run((*parts[:-1], mutate))
    assert torch.equal(parts[2]["source"], before)
    assert r["reference"]["heldout_state_mse"] < 1e-5
    assert r["behavioral_verification"] == "caller_supplied_unverified"


@pytest.mark.parametrize("defect", ["group", "row", "state", "case", "width", "nan", "protocol"])
def test_binding_and_leakage_errors_reject_before_behavior(defect):
    fit, cal, test, p, behavior = fixture()
    if defect == "group": cal["group_ids"][0] = "anchor-a"
    if defect == "row": cal["row_ids"][0] = fit["row_ids"][0]
    if defect == "state": test["source"][0] = fit["source"][0]
    if defect == "case": test["row_ids"].reverse()
    if defect == "width": test["source"] = torch.ones(4, 3)
    if defect == "nan": fit["target"][0, 0] = float("nan")
    if defect == "protocol": p["fingerprint"] = "f"*64
    def forbidden(_):
        pytest.fail("invalid preflight reached behavior")
    with pytest.raises(ValueError):
        run((fit, cal, test, p, forbidden))


@pytest.mark.parametrize("change", [dict(rank_rtol=-1.), dict(ridge=0.), dict(interval_alpha=0.),
    dict(perturbation_scales=(1.,)), dict(perturbation_scales=(0., 0.)), dict(perturbation_scales=(True,)),
    dict(evaluator_id=""), dict(absolute_singular_cutoff=float("inf"))])
def test_invalid_configuration_rejects(change):
    fit, cal, test, p, behavior = fixture()
    args = dict(protocol=p, rank=2, behavioral_evaluator=behavior, evaluator_id="test")
    args.update(change)
    with pytest.raises(ValueError):
        refit_bridge_stability(fit, cal, test, **args)


def test_invalid_behavior_scores_are_not_coerced_to_zero():
    parts = fixture()
    def invalid(mapped):
        return dict(intended_transfer=torch.full((len(mapped),), float("nan")),
                    off_target_damage=torch.zeros(len(mapped)))
    with pytest.raises(ValueError, match="behavioral score"):
        run((*parts[:-1], invalid))


def test_repeating_every_view_in_one_fit_group_does_not_change_group_weight():
    parts = fixture()
    a = run(parts)
    fit = parts[0]
    for key in ("source", "target"):
        fit[key] = torch.cat([fit[key], fit[key][:3], fit[key][:3]])
    fit["row_ids"] += [f"repeated-{i}" for i in range(6)]
    fit["group_ids"] += ["anchor-a"]*6
    b = run(parts)
    assert a["bootstrap_draws"] == b["bootstrap_draws"]
    for ra, rb in zip(a["curves"][0]["refits"], b["curves"][0]["refits"]):
        for key in ra:
            assert ra[key] == pytest.approx(rb[key], abs=1e-14)


def test_unequal_heldout_case_counts_average_within_groups_before_endpoints():
    fit, cal, test, p, _ = fixture()
    declaration = copy.deepcopy(p["spec"])
    declaration["gate_spec"]["cases"].append(dict(case_id="extra-target", group_id="concept-0", kind="target"))
    p = register_protocol(declaration)
    for key in ("source", "target"):
        test[key] = torch.cat([test[key], test[key][:1]])
    test["row_ids"].append("extra-target")
    test["group_ids"].append("concept-0")
    def behavior(mapped):
        # Group 0 target mean=.5; group 1 target=0 -> mean=.25, not 1/3.
        return dict(intended_transfer=torch.tensor([1., 0., 0., 0., 0.]),
                    off_target_damage=torch.tensor([0., .2, 0., .8, 0.]))
    r = run((fit, cal, test, p, behavior))
    assert r["reference"]["intended_transfer"] == .25
    assert r["reference"]["off_target_damage"] == pytest.approx(.5)


def test_zero_supported_rank_is_undefined_not_perfect_map_agreement():
    r = run(absolute_singular_cutoff=1e3)
    assert r["source_supported_rank"] == 0
    assert r["reference"]["supported_map_disagreement"] is None
    assert r["curves"][0]["summaries"]["supported_map_disagreement"] is None
    assert r["heldout_supported_energy_fraction"] == 0.


def test_refit_budget_rejects_before_behavior_or_fitting(monkeypatch):
    import looking_glass.bridge_stability as module
    parts = fixture()
    declaration = copy.deepcopy(parts[3]["spec"])
    declaration["bootstrap"]["replicates"] = 513
    p = register_protocol(declaration)
    monkeypatch.setattr(module, "fit_cross_modal_bridge", lambda *a, **k: pytest.fail("budget reached fitter"))
    with pytest.raises(ValueError, match="refit count"):
        run((*parts[:3], p, parts[-1]))
