"""Small dense NumPy references for Phase 2 QA, never used by application code.

These deliberately materialize B @ A and full vocabulary distributions. Keep
fixtures tiny; production must use bounded low-rank/chunked computations.
Undefined zero-denominator ratios are None. Subspaces exclude numerical null
vectors, whose arbitrary SVD completion must not count as alignment.
"""
import numpy as np

RATIO_EPS = 1e-12  # Phase 2 contract: near-zero denominators render JSON null.


def _array(value):
    result = np.asarray(value, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError("oracle inputs must be finite")
    return result


def dense_update(a, b, multiplier=1.0):
    a, b = _array(a), _array(b)
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
        raise ValueError("expected A[r, in] and B[out, r]")
    return _array(multiplier) * (b @ a)


def _svd(matrix):
    matrix = _array(matrix)
    u, s, vh = np.linalg.svd(matrix, full_matrices=False)
    tolerance = max(matrix.shape) * np.finfo(np.float64).eps * (s[0] if s.size else 0)
    rank = int(np.count_nonzero(s > tolerance))
    return u, s, vh, rank


def dense_spectrum(matrix, top_k=8):
    _, s, _, rank = _svd(matrix)
    energy = float(s @ s)
    norm = float(np.linalg.norm(matrix))
    probabilities = s[:rank] / s[:rank].sum() if rank else np.array([])
    return {
        "numerical_rank": rank,
        "frobenius_norm": norm,
        "effective_rank": float(np.exp(-sum(probabilities * np.log(probabilities)))) if norm > RATIO_EPS else None,
        "top_singular_values": s[:top_k],
        "energy_top1": float(s[:1] @ s[:1] / energy) if norm > RATIO_EPS else None,
        "energy_top4": float(s[:4] @ s[:4] / energy) if norm > RATIO_EPS else None,
    }


def dense_overlap(first, second):
    first, second = _array(first), _array(second)
    u1, _, v1, r1 = _svd(first)
    u2, _, v2, r2 = _svd(second)
    n1, n2 = np.linalg.norm(first), np.linalg.norm(second)
    # Mean squared canonical correlations over min(r1, r2) directions.
    def overlap(left, right):
        if not min(r1, r2) or min(n1, n2) <= RATIO_EPS:
            return None
        singular = np.linalg.svd(left.T @ right, compute_uv=False)
        return float(sum(singular**2) / min(r1, r2))
    return {
        "frobenius_cosine": float(np.vdot(first, second) / (n1 * n2)) if min(n1, n2) > RATIO_EPS else None,
        "norm_ratio": float(n2 / n1) if n1 > RATIO_EPS else None,
        "subspace_overlap_u": overlap(u1[:, :r1], u2[:, :r2]),
        "subspace_overlap_v": overlap(v1[:r1].T, v2[:r2].T),
    }


def dense_rank_slice(matrix, start, end):
    u, s, vh, _ = _svd(matrix)
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(s):
        raise ValueError("invalid dense SVD slice")
    return (u[:, start:end] * s[start:end]) @ vh[start:end]


def drift_geometry(anchor, teacher, student):
    anchor, teacher, student = map(_array, (anchor, teacher, student))
    teacher, student = (teacher - anchor).reshape(-1), (student - anchor).reshape(-1)
    nt, ns = np.linalg.norm(teacher), np.linalg.norm(student)
    dot = float(np.vdot(teacher, student))
    if nt <= RATIO_EPS:
        return {"alignment_cosine": None, "transfer_ratio": None, "orthogonal_drift_frac": None,
                "projected_norm": None, "orthogonal_norm": None, "student_norm": float(ns)}
    transfer = dot / nt**2
    projected = transfer * teacher
    orthogonal = student - projected
    return {"alignment_cosine": float(dot / (nt * ns)) if ns > RATIO_EPS else None,
            "transfer_ratio": float(transfer) if ns > RATIO_EPS else None,
            "orthogonal_drift_frac": float(np.linalg.norm(orthogonal) / ns) if ns > RATIO_EPS else None,
            "projected_norm": float(np.linalg.norm(projected)),
            "orthogonal_norm": float(np.linalg.norm(orthogonal)), "student_norm": float(ns)}


def distribution_pair(a, b):
    """Full-vocabulary reference using NumPy, independent of Torch logit_shift."""
    a, b = _array(a), _array(b)
    def log_probabilities(logits):
        shifted = logits - max(logits)
        return shifted - np.log(sum(np.exp(shifted)))
    la, lb = log_probabilities(a), log_probabilities(b)
    pa, pb = np.exp(la), np.exp(lb)
    lm = np.logaddexp(la, lb) - np.log(2.0)
    return {"kl_a_to_b": float(sum(pa * (la - lb))),
            "kl_b_to_a": float(sum(pb * (lb - la))),
            "js_divergence": float((sum(pa * (la - lm)) + sum(pb * (lb - lm))) / 2),
            "total_variation": float(sum(abs(pb - pa)) / 2),
            "a_entropy": float(-sum(pa * la)), "b_entropy": float(-sum(pb * lb)),
            "a_prob": pa, "b_prob": pb, "delta_logit": b - a,
            "a_rank": np.array([1 + sum(a > value) for value in a]),
            "b_rank": np.array([1 + sum(b > value) for value in b])}


def raw_dla(delta, unembedding):
    """Raw linear projection, deliberately excluding nonlinear final_norm."""
    return _array(delta) @ _array(unembedding).T


def restoration_pct(before, after):
    return 100 * (1 - after / before) if before > RATIO_EPS else None
