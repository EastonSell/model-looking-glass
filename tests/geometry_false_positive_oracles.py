"""Task #20 CPU fixtures; diagnostic references, never a transfer decision API.

Rows are paired observations; columns are real hidden coordinates. Support is
the uncentered row span of fit anchors for a linear map with no intercept.
"""
import json

import numpy as np


def _rows(value):
    if np.iscomplexobj(value):
        raise ValueError("expected finite real observation rows")
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 2 or min(result.shape) == 0 or not np.isfinite(result).all():
        raise ValueError("expected finite real observation rows")
    return result


def _centered_gram(rows):
    # Rescaling before centering prevents overflow and preserves linear CKA.
    scale = np.max(np.abs(rows))
    centered = rows / scale if scale else rows.copy()
    centered = centered - centered[:1]  # make every exactly constant column exactly zero
    centered = centered - centered.mean(axis=0)
    return centered @ centered.T


def _u_center(gram):
    """Zero-diagonal U-centering; inner products give unbiased HSIC up to n(n-3)."""
    gram = gram.copy()
    np.fill_diagonal(gram, 0.)
    n = len(gram)
    sums = gram.sum(axis=0)
    result = (gram - (sums[:, None] + sums[None, :]) / (n - 2)
              + sums.sum() / ((n - 1) * (n - 2)))
    np.fill_diagonal(result, 0.)
    return result


def linear_cka(x, y, *, debiased=False):
    """Centered linear CKA, or normalized unbiased HSIC (ratio still biased).

    Negative debiased values remain negative. Undefined zero-variance or
    numerically degenerate denominators return None, never apparent agreement.
    """
    x, y = _rows(x), _rows(y)
    if len(x) != len(y) or len(x) < (4 if debiased else 2):
        raise ValueError("CKA needs paired rows, n>=2 (n>=4 for debiased HSIC)")
    k, l = _centered_gram(x), _centered_gram(y)
    nk, nl = np.linalg.norm(k), np.linalg.norm(l)
    if debiased:
        k, l = _u_center(k), _u_center(l)
    dk, dl = np.linalg.norm(k), np.linalg.norm(l)
    if dk <= 1e-12 * nk or dl <= 1e-12 * nl:
        return None
    return float(np.sum((k / dk) * (l / dl)))


def similarity_baselines(x, y, *, seed=20261215, shuffles=64):
    """Fixed-seed deranged row-pair baselines; descriptive, no significance test."""
    x, y = _rows(x), _rows(y)
    if len(x) != len(y) or len(x) < 4 or type(shuffles) is not int or not 1 <= shuffles <= 256:
        raise ValueError("need >=4 paired rows and 1..256 shuffles")
    rng = np.random.default_rng(seed)
    k, l = _centered_gram(x), _centered_gram(y)
    # Reuse Grams: shuffling observations permutes both Gram axes.
    def alignment(a, b):
        da, db = np.linalg.norm(a), np.linalg.norm(b)
        if da <= 1e-12 * np.linalg.norm(k) or db <= 1e-12 * np.linalg.norm(l):
            return None
        return float(np.sum((a / da) * (b / db)))
    ku, lu = _u_center(k), _u_center(l)
    biased, debiased = [], []
    for _ in range(shuffles):
        permutation = rng.permutation(len(x))
        while np.any(permutation == np.arange(len(x))):
            permutation = rng.permutation(len(x))
        ix = np.ix_(permutation, permutation)
        biased.append(alignment(k, l[ix]))
        debiased.append(alignment(ku, lu[ix]))
    def summary(values):
        if any(v is None for v in values):
            return dict(mean=None, minimum=None, maximum=None)
        return dict(mean=float(np.mean(values)), minimum=min(values), maximum=max(values))
    return dict(biased_cka=linear_cka(x, y), debiased_cka=linear_cka(x, y, debiased=True),
                shuffled_biased=summary(biased), shuffled_debiased=summary(debiased),
                seed=seed, shuffles=shuffles, pairing="deranged observation rows",
                scope="Descriptive synthetic baseline; no p-value or causal-transfer decision.")


def anchor_support(anchors, evaluation, *, atol=0., rtol=1e-10):
    """Numerical/participation ranks and held-out energy on the fit row span."""
    anchors, evaluation = _rows(anchors), _rows(evaluation)
    if anchors.shape[1] != evaluation.shape[1]:
        raise ValueError("anchor and evaluation widths must match")
    if any(type(t) not in (int, float) or not np.isfinite(t) or t < 0 for t in (atol, rtol)):
        raise ValueError("cutoffs must be finite nonnegative scalars")
    _, singular, vh = np.linalg.svd(anchors, full_matrices=False)
    cutoff = max(atol, rtol * float(singular[0]))
    keep = singular > cutoff
    basis = vh[keep].T
    normalized = singular / singular[0] if singular[0] else singular
    eigenvalues = normalized ** 2
    participation = float(eigenvalues.sum() ** 2 / (eigenvalues @ eigenvalues)) if singular[0] else None
    scale = np.max(np.abs(evaluation))
    rows = evaluation / scale if scale else evaluation
    total = float(np.sum(rows ** 2))
    fraction = float(np.sum((rows @ basis) ** 2) / total) if total else None
    warnings = []
    if int(keep.sum()) < anchors.shape[1]:
        warnings.append("fit_does_not_identify_unseen_complement")
    if fraction is None:
        warnings.append("zero_evaluation_energy_fraction_undefined")
    elif fraction < 1. - 1e-10:
        warnings.append("evaluation_contains_unsupported_directions")
    return dict(numerical_anchor_rank=int(keep.sum()), participation_rank=participation,
                width=anchors.shape[1], singular_values=singular.tolist(),
                absolute_cutoff=atol, relative_cutoff=rtol, applied_cutoff=cutoff,
                supported_energy_fraction=fraction, warnings=warnings,
                scope="Uncentered linear anchor span; support does not establish transfer.")


def counterexample_report():
    """Reproduce all three #20 counterexamples without any model execution."""
    rng = np.random.default_rng(20261215)
    hidden = rng.normal(size=(64, 8))
    labels = (hidden[:, 0] > 0).astype(int)
    # Same hidden states and perfect external probe; receiver readout is opposite.
    base = np.column_stack((-hidden[:, 0], hidden[:, 0]))
    adapted = -base
    opposite = dict(similarity=similarity_baselines(hidden, hidden), mean_hidden_cosine=1.,
                    external_probe_accuracy=float(np.mean((hidden[:, 0] > 0) == labels)),
                    receiver_prediction_agreement=float(np.mean(base.argmax(1) == adapted.argmax(1))),
                    receiver_accuracy=float(np.mean(adapted.argmax(1) == labels)))
    wide_rng = np.random.default_rng(20261215)
    x, y = wide_rng.normal(size=(2, 32, 2048))
    wide = dict(rows=32, width=2048, similarity=similarity_baselines(x, y))
    anchors, unseen = np.eye(16)[:8], np.eye(16)[8:]
    map_a, map_b = np.eye(16), np.diag([1.] * 8 + [-1.] * 8)
    complement = dict(fit_max_error=float(np.max(np.abs(anchors @ map_a.T - anchors @ map_b.T))),
                      unseen_mean_cosine=float(np.mean(np.sum((unseen @ map_a.T) * (unseen @ map_b.T), axis=1))),
                      anchors=anchor_support(anchors, anchors), unseen=anchor_support(anchors, unseen),
                      mixed=anchor_support(anchors, np.eye(16)))
    return dict(format="model-looking-glass-geometry-counterexamples-v1", seed=20261215,
                opposite_readouts=opposite, independent_wide_features=wide, unsupported_complement=complement,
                behavioral_evidence="not_supplied", causal_transfer_status="inconclusive",
                scope="Synthetic diagnostic fixtures only; use #18 paired behavioral evidence for transfer.")


if __name__ == "__main__":
    print(json.dumps(counterexample_report(), indent=2, sort_keys=True, allow_nan=False))
