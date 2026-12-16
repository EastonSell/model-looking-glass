import json

import numpy as np
import pytest
import torch

from ghost_ratio_oracles import counterexample_report, ghost_ratio
from looking_glass.jacobian_sensitivity import evaluate_sensitivity
from test_jacobian_second_moment import dense_prompt_jacobian, prompts


@pytest.mark.parametrize("delta,fraction,response", [([1., 0., 0.], 0., 9.),
    ([0., 1., 0.], 1., 1e-10), ([0., 0., 1.], 1., 0.), ([1., 2., 2.], 8/9, 9.+4e-10)])
def test_known_row_kernel_and_near_null(delta, fraction, response):
    j = np.diag([3., 1e-5, 0.])[None]
    r = ghost_ratio(j, delta, output_basis="known", absolute_cutoffs=(1e-4,))
    c = r["curves"][0]
    assert c["low_sensitivity_fraction"] == pytest.approx(fraction)
    assert c["active_fraction"] == pytest.approx(1.-fraction)
    assert c["supported_rank"] == 1
    assert r["second_moment_response_energy"] == pytest.approx(response, abs=1e-20)


def test_cutoff_curve_absolute_relative_boundary_zero_and_rank_deficiency():
    r = ghost_ratio(np.diag([2., .01, 0.])[None], [0., 1., 0.], output_basis="known",
                    absolute_cutoffs=(0., .01), relative_cutoffs=(0., .1))
    assert [c["supported_rank"] for c in r["curves"]] == [2, 1, 1, 1]
    assert [c["low_sensitivity_fraction"] for c in r["curves"]] == [0., 1., 1., 1.]
    zero = ghost_ratio(np.zeros((2, 1, 4)), np.zeros(4), output_basis="zero")
    assert zero["curves"][0]["active_fraction"] is None
    assert zero["curves"][0]["low_sensitivity_fraction"] is None
    nonzero = ghost_ratio(np.zeros((2, 1, 4)), np.ones(4), output_basis="zero")
    assert nonzero["curves"][0]["low_sensitivity_fraction"] == 1.
    assert nonzero["curves"][0]["supported_rank"] == 0


def test_sign_cancellation_is_not_second_moment_kernel_and_weights_matter():
    j = np.array([np.diag([1., 1., 0.]), np.diag([1., -1., 0.])])
    r = ghost_ratio(j, [0., 1., 0.], output_basis="shared")
    assert r["mean_lens_energy"] == 0.
    assert r["second_moment_response_energy"] == 1.
    assert r["curves"][0]["low_sensitivity_fraction"] == 0.
    r = ghost_ratio(j, [0., 1., 0.], output_basis="shared", prompt_weights=[3., 1.])
    assert r["mean_lens_energy"] == .25
    assert r["second_moment_response_energy"] == 1.


def test_rotation_independent_eigensystem_and_input_rng_preservation():
    rng = np.random.default_rng(241)
    j = rng.normal(size=(3, 2, 5))
    j[:, :, -1] = 0.
    d = rng.normal(size=5)
    q = np.linalg.qr(rng.normal(size=(5, 5)))[0]
    o = np.linalg.qr(rng.normal(size=(2, 2)))[0]
    before = j.copy(), d.copy(), np.random.get_state()
    a = ghost_ratio(j, d, output_basis="original", relative_cutoffs=(.1, .5))
    b = ghost_ratio(np.einsum("ab,pbi,ij->paj", o.T, j, q), q.T @ d,
                    output_basis="rotated", relative_cutoffs=(.1, .5))
    g = sum(m.T @ m for m in j) / 3.
    eigenvalues, vectors = np.linalg.eigh(g)
    for c, rotated in zip(a["curves"], b["curves"]):
        projector = vectors[:, eigenvalues > c["effective_singular_cutoff"] ** 2]
        assert c["active_energy"] == pytest.approx(np.linalg.norm(projector.T @ d) ** 2)
        for key in ("active_energy", "tail_energy", "low_sensitivity_fraction"):
            assert c[key] == pytest.approx(rotated[key], abs=1e-12)
    assert a["second_moment_response_energy"] == pytest.approx(b["second_moment_response_energy"])
    assert np.array_equal(j, before[0]) and np.array_equal(d, before[1])
    assert np.array_equal(np.random.get_state()[1], before[2][1])


def test_selected_output_null_does_not_claim_full_output_or_finite_silence():
    full = np.eye(2)[None]
    selected = ghost_ratio(full[:, :1], [0., 1.], output_basis="output 0 only",
                           output_scope="selected_output_approximation")
    assert selected["curves"][0]["low_sensitivity_fraction"] == 1.
    assert selected["output_scope"] == "selected_output_approximation"
    assert ghost_ratio(full, [0., 1.], output_basis="full")["second_moment_response_energy"] == 1.
    # f(x,y)=x+y^2 at the origin: local kernel e2, finite response a^2.
    def nonlinear(h):
        return h[0] + h[1] ** 2
    origin, delta = np.zeros(2), np.array([0., 1.])
    for scale in (-2., -.25, .25, 2.):
        actual = nonlinear(origin + scale * delta) - nonlinear(origin)
        assert actual == scale ** 2
        assert actual > 0.
    local = ghost_ratio([[[1., 0.]]], [0., 1.], output_basis="x+y^2 at origin")
    assert local["second_moment_response_energy"] == 0.
    assert "finite edits" in local["warning"]


@pytest.mark.parametrize("family", ["gpt2", "llama"])
@pytest.mark.parametrize("selected", [False, True])
def test_oracle_matches_real_streamed_second_moment(model_factory, family, selected):
    model = model_factory(family)
    calibration, heldout = prompts()
    delta = torch.eye(32, dtype=torch.float64)[:2]
    indices = [0, 3] if selected else list(range(32))
    report = evaluate_sensitivity(model, family, calibration, heldout, delta,
                                  output_indices=indices if selected else None, skip_first=0, dim_batch=4)
    for split, data in (("calibration", calibration), ("heldout", heldout)):
        dense = torch.stack([dense_prompt_jacobian(model, family, ids) for ids in data.values()])[:, indices]
        for k, direction in enumerate(delta):
            ref = ghost_ratio(dense.numpy(), direction.numpy(), output_basis="final residual",
                              output_scope=report["output_scope"])
            assert report[split]["mean_squared_response"][k] == pytest.approx(
                ref["second_moment_response_energy"], rel=2e-5)
            assert report[split]["mean_lens_energy"][k] == pytest.approx(ref["mean_lens_energy"], rel=2e-5)


@pytest.mark.parametrize("kwargs", [dict(output_basis=""), dict(output_scope="global silence"),
    dict(prompt_weights=[-1.]), dict(prompt_weights=[0.]), dict(relative_cutoffs=[-1.]),
    dict(absolute_cutoffs=[float("nan")])])
def test_invalid_declarations_reject(kwargs):
    options = dict(output_basis="known")
    options.update(kwargs)
    with pytest.raises(ValueError):
        ghost_ratio(np.eye(2)[None], [1., 0.], **options)


def test_reproducible_report_is_finite():
    assert counterexample_report() == counterexample_report()
    json.dumps(counterexample_report(), allow_nan=False)
