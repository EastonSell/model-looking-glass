"""Task #10: deterministic CPU counterexamples, separate from Phase 2 #8.

Analytic values and scalar-loop sums are independent of the dense NumPy oracle.
The LensFit integration also checks the current equal-per-prompt estimator.
"""
import numpy as np
import pytest
import torch

from jacobian_sensitivity_oracles import directional_sensitivity
from looking_glass.jacobian_lens import LensFit


BASIS = "synthetic final-residual coordinates (y1, y2), shared across prompts"


def cancellation_pair():
    return np.array([np.diag([1., 1.]), np.diag([1., -1.])])


def test_exact_cancellation_is_not_local_inactivity():
    report = directional_sensitivity(cancellation_pair(), [0., 1.], output_basis=BASIS)
    np.testing.assert_array_equal(report["mean_jacobian"], np.diag([1., 0.]))
    np.testing.assert_array_equal(report["second_moment"], np.eye(2))
    np.testing.assert_array_equal(report["per_prompt_responses"], [[0., 1.], [0., -1.]])
    assert report["mean_lens_energy"] == 0.
    assert report["mean_squared_response"] == report["second_moment_energy"] == 1.
    assert report["response_variance"] == report["cancellation_fraction"] == 1.
    assert report["classification"] == "averaging_cancellation"
    assert report["cancellation_detected"] is True
    np.testing.assert_array_equal(report["prompt_weights"], [.5, .5])
    assert report["sample_count"] == report["output_count"] == 2
    assert report["output_basis"] == BASIS
    assert "no width normalization" in report["normalization"]
    assert "no semantic or causal-transfer claim" in report["scope"]


def test_existing_mean_lens_loses_the_sign_changing_direction():
    matrices = cancellation_pair()
    fit = LensFit("0" * 64, "gpt2", layer_count=2, width=2)
    # Unequal valid-position counts must not silently change prompt weights.
    fit.add({0: torch.tensor(matrices[0], dtype=torch.float32)}, valid_count=3)
    fit.add({0: torch.tensor(matrices[1], dtype=torch.float32)}, valid_count=9)
    lens = fit.lens()
    delta = torch.tensor([0., 1.])
    report = directional_sensitivity(matrices, delta.numpy(), output_basis=BASIS)
    np.testing.assert_array_equal(lens.matrices[0].numpy(), report["mean_jacobian"])
    assert lens.transport(delta, layer=0).square().sum().item() == report["mean_lens_energy"] == 0.
    assert lens.prompts == 2 and lens.positions == 12
    # Per-prompt transport is nonzero before those signed operators are averaged.
    per_prompt = [torch.tensor(matrix, dtype=torch.float32) @ delta for matrix in matrices]
    assert torch.stack(per_prompt).square().sum(dim=-1).mean().item() == 1.


@pytest.mark.parametrize("weights,mean_energy,response_energy,gap,fraction,classification", [
    ([3., 1.], .25, 1., .75, .5, "partial_averaging_cancellation"),
    ([1., 3.], .25, 1., .75, .5, "partial_averaging_cancellation"),
    ([1., 0.], 1., 1., 0., 0., "local_response"),
    ([0., 1.], 1., 1., 0., 0., "local_response"),
    ([1e300, 1e300], 0., 1., 1., 1., "averaging_cancellation"),
])
def test_unequal_and_zero_prompt_weights(weights, mean_energy, response_energy, gap,
                                       fraction, classification):
    report = directional_sensitivity(cancellation_pair(), [0., 1.], output_basis=BASIS,
                                     prompt_weights=weights)
    assert report["mean_lens_energy"] == pytest.approx(mean_energy)
    assert report["mean_squared_response"] == report["second_moment_energy"] == response_energy
    assert report["response_variance"] == pytest.approx(gap)
    assert report["cancellation_fraction"] == pytest.approx(fraction)
    assert report["classification"] == classification
    assert report["prompt_weights"].sum() == pytest.approx(1.)


def test_genuinely_inactive_direction_is_distinct_from_mean_lens_kernel():
    matrices = np.array([np.diag([1., 1., 0.]), np.diag([1., -1., 0.])])
    basis = "synthetic shared (y1, y2, y3) residual basis; all three outputs"
    inactive = directional_sensitivity(matrices, [0., 0., 1.], output_basis=basis)
    cancelled = directional_sensitivity(matrices, [0., 1., 0.], output_basis=basis)
    # Both are killed by E[J], but only e3 is killed by every sampled J and G.
    assert inactive["mean_lens_energy"] == cancelled["mean_lens_energy"] == 0.
    assert inactive["mean_squared_response"] == inactive["second_moment_energy"] == 0.
    assert inactive["classification"] == "locally_inactive_for_declared_sample"
    assert inactive["cancellation_detected"] is False
    assert inactive["cancellation_fraction"] is None
    assert cancelled["second_moment_energy"] == 1.
    np.testing.assert_array_equal(inactive["second_moment"], np.diag([1., 1., 0.]))


def test_zero_perturbation_has_no_defined_cancellation_fraction():
    report = directional_sensitivity(cancellation_pair(), [0., 0.], output_basis=BASIS)
    assert report["classification"] == "zero_perturbation"
    assert report["mean_lens_energy"] == report["second_moment_energy"] == 0.
    assert report["cancellation_fraction"] is None
    assert report["cancellation_detected"] is False


def test_scalar_loop_oracle_rectangular_outputs_and_weighted_variance_identity():
    rng = np.random.default_rng(10)
    matrices, delta = rng.normal(size=(4, 3, 5)), rng.normal(size=5)
    original_matrices, original_delta = matrices.copy(), delta.copy()
    weights = np.array([1., 2., 0., 5.])
    original_weights = weights.copy()
    report = directional_sensitivity(matrices, delta, output_basis="three declared synthetic outputs",
                                     prompt_weights=weights)
    probabilities = [1 / 8, 2 / 8, 0., 5 / 8]
    responses = [[sum(matrices[p, o, i] * delta[i] for i in range(5))
                  for o in range(3)] for p in range(4)]
    mean = [sum(probabilities[p] * responses[p][o] for p in range(4)) for o in range(3)]
    mean_energy = sum(x * x for x in mean)
    squared_response = sum(probabilities[p] * sum(x * x for x in responses[p]) for p in range(4))
    variance = sum(probabilities[p] * sum((responses[p][o] - mean[o]) ** 2 for o in range(3))
                   for p in range(4))
    assert report["mean_lens_energy"] == pytest.approx(mean_energy)
    assert report["mean_squared_response"] == pytest.approx(squared_response)
    assert report["second_moment_energy"] == pytest.approx(squared_response)
    assert report["response_variance"] == pytest.approx(variance)
    norm_mean = sum(probabilities[p] * sum(x * x for x in responses[p]) ** .5
                    for p in range(4))
    assert report["cancellation_fraction"] == pytest.approx(1. - mean_energy ** .5 / norm_mean)
    np.testing.assert_array_equal(matrices, original_matrices)
    np.testing.assert_array_equal(delta, original_delta)
    np.testing.assert_array_equal(weights, original_weights)


@pytest.mark.parametrize("scale", [1., 1e-6, 1e-9, -1e-9])
def test_classification_is_independent_of_perturbation_scale(scale):
    matrices = np.array([np.diag([1., 1., 0.]), np.diag([1., -1., 0.])])
    for direction, weights, classification, fraction in [
        ([0., 1., 0.], None, "averaging_cancellation", 1.),
        ([0., 1., 0.], [3., 1.], "partial_averaging_cancellation", .5),
        ([1., 0., 0.], None, "local_response", 0.),
        ([0., 0., 1.], None, "locally_inactive_for_declared_sample", None),
    ]:
        report = directional_sensitivity(matrices, np.array(direction) * scale,
                                         output_basis=BASIS, prompt_weights=weights)
        assert report["classification"] == classification
        assert report["cancellation_detected"] == (fraction is not None and fraction > 0.)
        if fraction is None:
            assert report["cancellation_fraction"] is None
        else:
            assert report["cancellation_fraction"] == pytest.approx(fraction)


@pytest.mark.parametrize("scale", [1., 1e-6, 1e-9])
def test_same_sign_magnitude_variation_does_not_imply_cancellation(scale):
    report = directional_sensitivity([[[1.]], [[3.]]], [scale], output_basis="one shared output")
    # Responses are s and 3s: variance s^2, norm deficit zero.
    assert report["response_variance"] == pytest.approx(scale ** 2, rel=1e-12, abs=0.)
    assert report["mean_lens_energy"] == pytest.approx(4. * scale ** 2, rel=1e-12, abs=0.)
    assert report["mean_squared_response"] == pytest.approx(5. * scale ** 2, rel=1e-12, abs=0.)
    assert report["cancellation_fraction"] == pytest.approx(0., abs=1e-15)
    assert report["cancellation_detected"] is False
    assert report["classification"] == "local_response"


@pytest.mark.parametrize("operator_scale", [1., 1e-9, 1e9])
def test_relative_inactivity_and_zero_operator(operator_scale):
    matrices = np.array([np.diag([1., 1e-7, 0.])]) * operator_scale
    report = directional_sensitivity(matrices, [0., 1e-9, 0.], output_basis=BASIS)
    # Nonzero but below the declared operator-relative resolution.
    assert report["classification"] == "locally_inactive_for_declared_sample"
    assert 0. < report["mean_squared_response"] <= report["inactivity_threshold"]
    assert report["cancellation_detected"] is False
    zero = directional_sensitivity(np.zeros((2, 3, 3)), [0., 1e-9, 0.], output_basis=BASIS)
    assert zero["classification"] == "locally_inactive_for_declared_sample"
    assert zero["cancellation_fraction"] is None


def test_orthogonal_responses_have_partial_directional_cancellation():
    report = directional_sensitivity([[[1.], [0.]], [[0.], [1.]]], [1.], output_basis=BASIS)
    assert report["response_variance"] == .5
    assert report["cancellation_fraction"] == pytest.approx(1. - 1. / np.sqrt(2.))
    assert report["classification"] == "partial_averaging_cancellation"


@pytest.mark.parametrize("weights", [[-1., 2.], [0., 0.], [1.], [1., np.nan], [np.inf, 1.]])
def test_invalid_prompt_weights_rejected(weights):
    with pytest.raises(ValueError, match="prompt weights"):
        directional_sensitivity(cancellation_pair(), [0., 1.], output_basis=BASIS,
                                prompt_weights=weights)


@pytest.mark.parametrize("matrices,delta", [
    (np.eye(2), [0., 1.]), (np.empty((0, 2, 2)), [0., 1.]),
    (cancellation_pair(), [1.]), (cancellation_pair(), [0., np.nan]),
    (np.full((2, 2, 2), np.inf), [0., 1.]),
    (cancellation_pair().astype(complex) * 1j, [0., 1.]),
])
def test_invalid_operator_or_direction_rejected(matrices, delta):
    with pytest.raises(ValueError):
        directional_sensitivity(matrices, delta, output_basis=BASIS)


def test_basis_and_energy_tolerances_must_be_declared():
    with pytest.raises(ValueError, match="output basis"):
        directional_sensitivity(cancellation_pair(), [0., 1.], output_basis="")
    for options in ({"atol": -1.}, {"rtol": np.nan}):
        with pytest.raises(ValueError, match="tolerances"):
            directional_sensitivity(cancellation_pair(), [0., 1.], output_basis=BASIS, **options)
