"""Tiny dense CPU reference for Task #10, independent of the production lens.

J[p, output, input] uses column-vector convention in a shared output basis.
This is a measurement oracle, not a production second-moment estimator (#11).
"""
import numpy as np


def directional_sensitivity(jacobians, delta, *, output_basis, prompt_weights=None,
                            atol=1e-12, rtol=1e-10):
    """Compare squared mean response with mean squared response for supplied J's.

    Weights describe prompts, not token counts; they are normalized to sum to
    one. ``atol`` scales the operator/direction energy bound; ``rtol`` applies
    to dimensionless response-norm ratios. A null response means local
    inactivity only for the declared sample, outputs and perturbation.
    """
    if any(np.iscomplexobj(x) for x in (jacobians, delta, prompt_weights)):
        raise ValueError("oracle inputs must be real")
    matrices = np.asarray(jacobians, dtype=np.float64)
    direction = np.asarray(delta, dtype=np.float64)
    if (matrices.ndim != 3 or min(matrices.shape) == 0
            or direction.shape != (matrices.shape[-1],)):
        raise ValueError("expected J[prompt, output, input] and delta[input]")
    if not np.isfinite(matrices).all() or not np.isfinite(direction).all():
        raise ValueError("Jacobian and perturbation must be finite")
    if not isinstance(output_basis, str) or not output_basis.strip():
        raise ValueError("declare a shared output basis")
    if not (np.isfinite(atol) and np.isfinite(rtol) and atol >= 0 and rtol >= 0):
        raise ValueError("tolerances must be finite and nonnegative")
    count = matrices.shape[0]
    weights = (np.ones(count, dtype=np.float64) if prompt_weights is None
               else np.asarray(prompt_weights, dtype=np.float64))
    if (weights.shape != (count,) or not np.isfinite(weights).all()
            or (weights < 0).any() or not (weights > 0).any()):
        raise ValueError("prompt weights must be finite, nonnegative and have positive total")
    # Scaling first avoids overflowing a sum of large but finite weights.
    weights = weights / weights.max()
    weights = weights / weights.sum()

    mean_j = np.einsum("p,poi->oi", weights, matrices)
    second_moment = np.einsum("p,poi,poj->ij", weights, matrices, matrices)
    responses = np.einsum("poi,i->po", matrices, direction)
    per_prompt_energy = np.einsum("po,po->p", responses, responses)
    mean_response = mean_j @ direction
    mean_energy = float(mean_response @ mean_response)
    response_energy = float(weights @ per_prompt_energy)
    quadratic_energy = float(direction @ second_moment @ direction)
    delta_energy = float(direction @ direction)
    energy_scale = float(np.trace(second_moment) * delta_energy)
    mean_norm = float(np.sqrt(mean_energy))
    prompt_norm_mean = float(weights @ np.sqrt(per_prompt_energy))
    if not all(np.isfinite(x).all() for x in (
            mean_j, second_moment, responses, per_prompt_energy, mean_energy,
            response_energy, quadratic_energy, delta_energy, energy_scale,
            mean_norm, prompt_norm_mean)):
        raise ValueError("oracle arithmetic exceeded finite float64 range")
    variance = max(0., response_energy - mean_energy)
    inactivity_threshold = float(atol * energy_scale)
    inactive = response_energy <= inactivity_threshold
    # Variance also captures same-direction magnitude changes, which do not
    # cancel. The triangle-inequality deficit measures directional cancellation.
    fraction = (float(np.clip(1. - mean_norm / prompt_norm_mean, 0., 1.))
                if not inactive and prompt_norm_mean > 0. else None)
    cancellation = fraction is not None and fraction > rtol
    if delta_energy == 0:
        classification = "zero_perturbation"
    elif inactive:
        classification = "locally_inactive_for_declared_sample"
    elif cancellation and mean_norm <= rtol * prompt_norm_mean:
        classification = "averaging_cancellation"
    elif cancellation:
        classification = "partial_averaging_cancellation"
    else:
        classification = "local_response"
    return {
        "mean_jacobian": mean_j,
        "second_moment": second_moment,
        "per_prompt_responses": responses,
        "per_prompt_energy": per_prompt_energy,
        "mean_response": mean_response,
        "mean_lens_energy": mean_energy,
        "mean_squared_response": response_energy,
        "second_moment_energy": quadratic_energy,
        "response_variance": variance,
        "mean_response_norm": mean_norm,
        "mean_prompt_response_norm": prompt_norm_mean,
        "inactivity_energy_scale": energy_scale,
        "inactivity_threshold": inactivity_threshold,
        "cancellation_fraction": fraction,
        "cancellation_detected": bool(cancellation),
        "classification": classification,
        "prompt_weights": weights,
        "sample_count": count,
        "output_basis": output_basis,
        "output_count": matrices.shape[1],
        "normalization": "weighted prompt mean; squared Euclidean output response; no width normalization",
        "atol": float(atol), "rtol": float(rtol),
        "scope": "Local responses for supplied operators and declared outputs; no semantic or causal-transfer claim.",
    }
