import json

import numpy as np
import pytest
import torch

from looking_glass.patch_response import analyze_patch_response


def report(d, jd, base, outputs, scales, target=None):
    tensor = lambda x: torch.tensor(x, dtype=torch.float64)
    return analyze_patch_response(tensor(d), tensor(jd), tensor(base), [tensor(y) for y in outputs],
                                  scales=scales, output_basis="analytic outputs",
                                  target_output=tensor(target) if target is not None else None)


def test_nonnormal_nilpotent_zero_eigenvalues_hide_gain_and_signed_responses():
    n = np.array([[0., 10.], [0., 0.]])
    assert np.linalg.eigvals(n).tolist() == [0., 0.]
    d, h = np.array([0., 1.]), np.array([2., 3.])
    scales = [-2., -.1, 0., .1, 2.]
    r = report(d, n @ d, n @ h, [n @ (h + a*d) for a in scales], scales)
    assert r["local_directional_gain"] == 10.
    for point, a in zip(r["points"], scales):
        assert point["actual_shift_l2"] == pytest.approx(10*abs(a))
        assert point["linearization_error_l2"] == pytest.approx(0., abs=1e-14)
        assert point["finite_directional_gain"] == (None if not a else pytest.approx(10.))


def test_nonlinear_signed_scales_keep_worsening_and_overshoot():
    scales = [-1., 0., .25, 1., 3.]
    # f(t)=t+t^2/2, f'(0)=1: finite response differs from a*Jd by a^2/2.
    ys = [[a + a*a/2] for a in scales]
    r = report([1.], [1.], [0.], ys, scales, target=[1.])
    for p, a, y in zip(r["points"], scales, ys):
        assert p["linearization_error_l2"] == pytest.approx(a*a/2)
        assert p["relative_linearization_error"] == (pytest.approx(a*a/2/abs(y[0])) if y[0] else None)
        assert p["target_progress"] == y[0]
    assert r["points"][0]["target_progress"] < 0.
    assert r["points"][-1]["target_progress"] > 1.
    assert r["points"][-1]["target_l2_restoration"] < 0.


def test_zero_actual_prediction_delta_and_target_denominators():
    r = report([0.], [0.], [1.], [[1.]], [0.], target=[1.])
    assert r["local_directional_gain"] is None
    assert all(r["points"][0][key] is None for key in (
        "relative_linearization_error", "error_relative_to_prediction", "finite_directional_gain",
        "target_progress", "target_l2_restoration"))
    p = report([1.], [2.], [0.], [[0.]], [1.])["points"][0]
    assert p["linearization_error_l2"] == 2.
    assert p["relative_linearization_error"] is None
    assert p["error_relative_to_prediction"] == 1.
    p = report([1.], [0.], [0.], [[4.]], [2.])["points"][0]
    assert p["linearization_error_l2"] == 4.
    assert p["error_relative_to_prediction"] is None
    # A small nonzero response must not be rounded into undefined.
    assert report([1e-100], [2e-100], [0.], [[2e-100]], [1.])["local_directional_gain"] == 2.


def test_rotations_preserve_metrics_but_rotating_one_side_changes_result():
    q = torch.tensor([[0., -1.], [1., 0.]], dtype=torch.float64)
    d, jd, b, y = [torch.tensor(v, dtype=torch.float64) for v in ([1., 2.], [3., 4.], [1., 0.], [5., 7.])]
    before = [v.clone() for v in (d, jd, b, y)]
    def call(d, jd, b, y):
        return analyze_patch_response(d, jd, b, [y], scales=[2.], output_basis="rotated")
    a, rotated = call(d, jd, b, y), call(q @ d, q @ jd, q @ b, q @ y)
    assert a["points"] == rotated["points"]
    assert a["local_directional_gain"] == rotated["local_directional_gain"]
    assert call(d, q @ jd, b, y)["points"] != a["points"]
    assert all(torch.equal(v, saved) for v, saved in zip((d, jd, b, y), before))


@pytest.mark.parametrize("change", [dict(scales=[]), dict(scales=[1., 1.]), dict(scales=[True]),
    dict(scales=[float("nan")]), dict(output_basis=""), dict(patched_outputs=[]),
    dict(j_delta=torch.ones(2)), dict(delta=torch.tensor([float("inf")])),
    dict(delta=torch.ones(1, dtype=torch.complex64)), dict(delta=torch.ones(1, 1))])
def test_invalid_inputs_reject(change):
    args = dict(delta=torch.ones(1), j_delta=torch.ones(1), baseline_output=torch.ones(1),
                patched_outputs=[torch.ones(1)], scales=[1.], output_basis="known")
    args.update(change)
    with pytest.raises(ValueError):
        analyze_patch_response(**args)


# Reuse the shipped Phase 2 HTTP sweep; observe its actual controlled forwards.
from test_backend_distill import BASE, PROMPT, lab, lora
from test_phase2_acceptance import snapshot, assert_preserved


@pytest.mark.parametrize("family", ["gpt2", "qwen3"])
def test_signed_diagnostics_use_existing_controlled_phase2_sweep(lab, monkeypatch, family):
    import looking_glass.app_distill as distill
    from looking_glass.app_lens import decoder_modules

    lab.standard(family)
    lab.compare(a=BASE, b=lora("qa"))
    saved = snapshot(lab.runtime)
    comparison = lab.state.comparison
    h = comparison["a"][(1, "block")][-1].clone()
    delta = comparison["b"][(1, "block")][-1] - h
    norm, head, _ = decoder_modules(lab.runtime.model, family)
    _, jd = torch.autograd.functional.jvp(lambda x: head(norm(x)), h, delta)
    original, outputs, sweeps = distill._forward, [], []
    def observed(*args, **kwargs):
        result = original(*args, **kwargs)
        edits = kwargs.get("edits", [])
        if edits and edits[0][0]["alpha"] != 1.0:
            outputs.append(result["logits"].clone())
        return result
    monkeypatch.setattr(distill, "_forward", observed)
    scales = [-1., 0., .01, 2.]
    for a in scales:
        sweeps.append(lab.post("/api/compare/sweep", dict(prompt=PROMPT, condition_a=BASE,
            condition_b=lora("qa"), target_condition="a", layers=[1], sites=["block"], alpha=a)))
    # Null forwards use strength=1, so only each requested patch was retained.
    assert len(outputs) == len(scales)
    r = analyze_patch_response(delta, jd, comparison["logits"]["a"], outputs, scales=scales,
                               output_basis="full next-token logits after final norm and head",
                               target_output=comparison["logits"]["b"])
    for point, sweep, output in zip(r["points"], sweeps, outputs):
        assert point["edit_l2"] == pytest.approx(sweep["points"][0]["edit_l2"], rel=1e-5, abs=1e-6)
        independent = (output - comparison["logits"]["a"] - point["scale"] * jd.double()).norm()
        assert point["linearization_error_l2"] == pytest.approx(float(independent), abs=1e-10)
        assert sweep["controls"]["null_edit_max_abs_logit_delta"] == 0.
        assert sweep["controls"]["restored_max_abs_logit_delta"] == 0.
    assert sweeps[0]["points"][0]["js_restoration_pct"] < 0.
    assert r["points"][2]["relative_linearization_error"] < .05
    assert_preserved(lab.runtime, saved)
    json.dumps(r, allow_nan=False)
