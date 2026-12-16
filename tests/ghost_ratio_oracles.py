"""Dense float64 CPU reference for #24; never estimates semantic absence."""
import json

import numpy as np


def ghost_ratio(jacobians, delta, *, output_basis, output_scope="full_output",
                prompt_weights=None, absolute_cutoffs=(0.,), relative_cutoffs=(1e-8,)):
    """Use F=stack(sqrt(w_p)*J_p), so F.T F = E[J.T J].

    The low-sensitivity fraction includes both truncated weak singular modes
    and the exact kernel. A zero perturbation has undefined energy fractions.
    Absolute/relative cutoffs apply to singular values of F, not eigenvalues.
    """
    if any(np.iscomplexobj(x) for x in (jacobians, delta, prompt_weights)):
        raise ValueError("inputs must be real")
    j, d = np.asarray(jacobians, dtype=float), np.asarray(delta, dtype=float)
    if j.ndim != 3 or min(j.shape) < 1 or d.shape != (j.shape[2],):
        raise ValueError("expected J[prompt,output,input] and delta[input]")
    if not np.isfinite(j).all() or not np.isfinite(d).all():
        raise ValueError("inputs must be finite")
    if not isinstance(output_basis, str) or not output_basis.strip():
        raise ValueError("declare output basis")
    if output_scope not in ("full_output", "selected_output_approximation"):
        raise ValueError("declare output scope")
    w = np.ones(len(j)) if prompt_weights is None else np.asarray(prompt_weights, dtype=float)
    if w.shape != (len(j),) or not np.isfinite(w).all() or (w < 0).any() or not (w > 0).any():
        raise ValueError("invalid prompt weights")
    w = w / w.max()
    w /= w.sum()
    aa, rr = list(absolute_cutoffs), list(relative_cutoffs)
    if (not aa or not rr or len(aa) * len(rr) > 128
            or any(type(v) not in (int, float) or not np.isfinite(v) or v < 0 for v in aa + rr)):
        raise ValueError("invalid singular cutoffs")
    f = (j * np.sqrt(w)[:, None, None]).reshape(-1, j.shape[2])
    _, s, vh = np.linalg.svd(f, full_matrices=False)
    energy = float(d @ d)
    response = np.einsum("poi,i->po", j, d)
    points = []
    for absolute in aa:
        for relative in rr:
            threshold = max(absolute, relative * s[0])
            basis = vh[s > threshold]
            active = basis.T @ (basis @ d)
            tail = d - active
            points.append(dict(absolute_singular_cutoff=absolute, relative_singular_cutoff=relative,
                               effective_singular_cutoff=float(threshold), supported_rank=len(basis),
                               active_energy=float(active @ active), tail_energy=float(tail @ tail),
                               active_fraction=float(active @ active) / energy if energy else None,
                               low_sensitivity_fraction=float(tail @ tail) / energy if energy else None))
    mean_response = w @ response
    report = dict(output_basis=output_basis, output_scope=output_scope, prompt_weights=w.tolist(),
                  prompt_count=len(j), output_count=j.shape[1], singular_values=s.tolist(),
                  delta_energy=energy, per_prompt_responses=response.tolist(),
                  mean_lens_energy=float(mean_response @ mean_response),
                  second_moment_response_energy=float(w @ np.sum(response ** 2, axis=1)),
                  curves=points, zero_delta=energy == 0.,
                  warning="Low sensitivity is local to these prompts and outputs; finite edits may respond.")
    json.dumps(report, allow_nan=False)
    return report


def counterexample_report():
    j = np.array([np.diag([3., 1e-5, 0.]), np.diag([3., -1e-5, 0.])])
    return {name: ghost_ratio(j, d, output_basis="synthetic shared outputs",
                             absolute_cutoffs=(0., 1e-4), relative_cutoffs=(0., 1e-3))
            for name, d in dict(row=[1., 0., 0.], near_null=[0., 1., 0.],
                                kernel=[0., 0., 1.], mixed=[1., 2., 2.], zero=[0., 0., 0.]).items()}


if __name__ == "__main__":
    print(json.dumps(counterexample_report(), indent=2, allow_nan=False))
