"""JEPA semantic-view dataset audit, protocol, and matched-capacity evaluation (#26).

Constructs and audits bounded datasets of verified paraphrases/translations of
the same underlying problem state while keeping two explicit negative/control
conditions separate:
  1. ``same_answer_different_problem``: shares a final answer by coincidence, NOT
     the same underlying problem state.
  2. ``style_matched_wrong``: surface-style distractor with a different answer.

Scope & caveats:
  - A common final answer is NOT semantic equivalence.
  - Population-optimum / injective-rendering JEPA theory does NOT guarantee
    causal transfer for transformer representations.
  - All downstream evaluators remain frozen; all splits are strictly disjoint
    over concept groups, problem state IDs, and normalized surface renderings.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random

import torch

from .jacobian_lens import require
from . import transfer_evidence as gate

DATASET_FORMAT = "model-looking-glass-jepa-semantic-views-v1"
PROTOCOL_FORMAT = "model-looking-glass-jepa-protocol-v1"
REPORT_FORMAT = "model-looking-glass-jepa-report-v1"

CONDITION_POSITIVE = "same_state_positive"
CONDITION_SAME_ANSWER_DIFF_PROBLEM = "same_answer_different_problem"
CONDITION_STYLE_WRONG = "style_matched_wrong"
CONDITION_KINDS = (
    CONDITION_POSITIVE,
    CONDITION_SAME_ANSWER_DIFF_PROBLEM,
    CONDITION_STYLE_WRONG,
)
SPLITS = ("fit", "calibration", "test")

MAX_PAIRS = 2048
MAX_STEPS = 500
MAX_PARAMS = 2_000_000
MAX_HIDDEN_DIM = 256
EPS = 1e-12

THEORY_CAVEAT = (
    "The JEPA predictor here is low-rank MSE regression on frozen targets, with no learned encoder. "
    "A common final answer is not semantic equivalence. Population-optimum and "
    "injective-rendering JEPA theory does not guarantee causal transfer for "
    "these models; held-out behavioral transfer and off-target damage must be "
    "measured directly against matched-capacity baselines and false-positive controls."
)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _norm_text(text):
    return " ".join(str(text).strip().casefold().split())


def build_synthetic_semantic_view_dataset(*, seed=0, groups_per_split=6):
    """Build a bounded offline synthetic dataset with verified positives and negative controls."""
    require(type(seed) is int and 0 <= seed < 2**31, "seed must be a bounded nonnegative int")
    require(type(groups_per_split) is int and 2 <= groups_per_split <= 64,
            "groups_per_split must be in [2, 64]")

    rng = random.Random(seed)
    pairs = []
    pair_idx = 0
    for split_i, split in enumerate(SPLITS):
        for g_i in range(groups_per_split):
            group_id = f"{split}_concept_{g_i:02d}"
            # Two distinct underlying arithmetic problem states that share the same final answer
            # Split ranges must remain disjoint even at the 64-group cap.
            base_val = 20 + split_i * 1000 + g_i * 7 + rng.randrange(3)
            x1 = 3 + g_i
            y1 = base_val - x1
            x2 = 2
            y2 = base_val + x2
            wrong_val = base_val + 5
            state_a = f"{group_id}_state_add"
            state_b = f"{group_id}_state_sub"
            state_wrong = f"{group_id}_state_wrong"

            # 1. Verified same-state positive: paraphrase/translation of the EXACT same problem state
            pairs.append({
                "pair_id": f"pair_{pair_idx:04d}",
                "group_id": group_id,
                "split": split,
                "condition_kind": CONDITION_POSITIVE,
                "problem_state_id_a": state_a,
                "problem_state_id_b": state_a,
                "view_a": f"Compute the sum of {x1} and {y1}.",
                "view_b": f"What total results from adding {x1} to {y1}?",
                "answer_a": str(base_val),
                "answer_b": str(base_val),
                "style_tag": "formal_arithmetic",
                "equivalence_verified": True,
                "verification_note": "Exact arithmetic paraphrase preserving operands and operation.",
            })
            pair_idx += 1

            # 2. Negative control: SAME final answer, DIFFERENT underlying problem state
            pairs.append({
                "pair_id": f"pair_{pair_idx:04d}",
                "group_id": group_id,
                "split": split,
                "condition_kind": CONDITION_SAME_ANSWER_DIFF_PROBLEM,
                "problem_state_id_a": state_a,
                "problem_state_id_b": state_b,
                "view_a": f"Compute the sum of {x1} and {y1}.",
                "view_b": f"Subtract {x2} from {y2} to find the difference.",
                "answer_a": str(base_val),
                "answer_b": str(base_val),
                "style_tag": "formal_arithmetic",
                "equivalence_verified": False,
                "verification_note": "Coincidental same answer from distinct problem state (addition vs subtraction).",
            })
            pair_idx += 1

            # 3. Negative control: style-matched wrong pair
            pairs.append({
                "pair_id": f"pair_{pair_idx:04d}",
                "group_id": group_id,
                "split": split,
                "condition_kind": CONDITION_STYLE_WRONG,
                "problem_state_id_a": state_a,
                "problem_state_id_b": state_wrong,
                "view_a": f"Compute the sum of {x1} and {y1}.",
                "view_b": f"Compute the sum of {x1} and {y1 + 5}.",
                "answer_a": str(base_val),
                "answer_b": str(wrong_val),
                "style_tag": "formal_arithmetic",
                "equivalence_verified": False,
                "verification_note": "Style-matched distractor yielding a different answer.",
            })
            pair_idx += 1

    dataset = {
        "format": DATASET_FORMAT,
        "seed": seed,
        "pairs": pairs,
    }
    return dataset


def audit_semantic_views(dataset):
    """Audit semantic equivalence rules, split disjointness, and text/state leakage."""
    require(type(dataset) is dict and dataset.get("format") == DATASET_FORMAT,
            f"dataset must declare format={DATASET_FORMAT}")
    pairs = dataset.get("pairs")
    require(type(pairs) is list and 1 <= len(pairs) <= MAX_PAIRS,
            f"dataset.pairs must contain 1 to {MAX_PAIRS} entries")

    required_keys = {
        "pair_id", "group_id", "split", "condition_kind",
        "problem_state_id_a", "problem_state_id_b",
        "view_a", "view_b", "answer_a", "answer_b",
        "style_tag", "equivalence_verified", "verification_note",
    }

    seen_pair_ids = set()
    groups_by_split = {s: set() for s in SPLITS}
    states_by_split = {s: set() for s in SPLITS}
    texts_by_split = {s: set() for s in SPLITS}
    counts = {s: {k: 0 for k in CONDITION_KINDS} for s in SPLITS}

    for idx, row in enumerate(pairs):
        require(type(row) is dict and required_keys <= set(row),
                f"pairs[{idx}] missing required fields")
        pid = row["pair_id"]
        require(type(pid) is str and pid.strip() and pid not in seen_pair_ids,
                f"duplicate or invalid pair_id at pairs[{idx}]")
        seen_pair_ids.add(pid)
        split = row["split"]
        require(split in SPLITS, f"invalid split {split!r}")
        kind = row["condition_kind"]
        require(kind in CONDITION_KINDS, f"invalid condition_kind {kind!r}")
        gid = row["group_id"]
        require(type(gid) is str and bool(gid.strip()), "group_id must be nonempty string")
        sa, sb = row["problem_state_id_a"], row["problem_state_id_b"]
        va, vb = row["view_a"], row["view_b"]
        aa, ab = row["answer_a"], row["answer_b"]
        verified = row["equivalence_verified"]
        require(type(verified) is bool, "equivalence_verified must be boolean")
        require(all(type(x) is str and bool(x.strip()) for x in (sa, sb, va, vb, aa, ab)),
                "state IDs, views, and answers must be nonempty strings")

        if kind == CONDITION_POSITIVE:
            require(verified is True, "same_state_positive requires equivalence_verified=True")
            require(sa == sb, "same_state_positive requires identical underlying problem_state_id; "
                              "a common final answer alone is not semantic equivalence")
            require(_norm_text(aa) == _norm_text(ab), "same_state_positive requires matching canonical answer")
            require(_norm_text(va) != _norm_text(vb), "same_state_positive views must be distinct renderings")
        elif kind == CONDITION_SAME_ANSWER_DIFF_PROBLEM:
            require(verified is False, "same_answer_different_problem must not be marked equivalence_verified=True")
            require(sa != sb, "same_answer_different_problem must have distinct problem_state_ids")
            require(_norm_text(aa) == _norm_text(ab), "same_answer_different_problem must share the same answer")
        elif kind == CONDITION_STYLE_WRONG:
            require(verified is False, "style_matched_wrong must not be marked equivalence_verified=True")
            require(sa != sb, "style_matched_wrong requires distinct problem_state_ids")
            require(_norm_text(aa) != _norm_text(ab), "style_matched_wrong must have different answers")

        groups_by_split[split].add(gid)
        states_by_split[split].update((sa, sb))
        texts_by_split[split].update((_norm_text(va), _norm_text(vb)))
        counts[split][kind] += 1

    # Strict cross-split leakage checks: groups, underlying states, and normalized texts
    for i, s1 in enumerate(SPLITS):
        for s2 in SPLITS[i + 1:]:
            require(not (groups_by_split[s1] & groups_by_split[s2]),
                    f"group leakage detected between {s1} and {s2}")
            require(not (states_by_split[s1] & states_by_split[s2]),
                    f"problem_state_id leakage detected between {s1} and {s2}")
            require(not (texts_by_split[s1] & texts_by_split[s2]),
                    f"normalized view text leakage detected between {s1} and {s2}")

    for split in SPLITS:
        require(counts[split][CONDITION_POSITIVE] >= 1,
                f"split {split!r} requires at least 1 same_state_positive pair")
    require(counts["test"][CONDITION_SAME_ANSWER_DIFF_PROBLEM] >= 1
            and counts["test"][CONDITION_STYLE_WRONG] >= 1,
            "test split must retain both same_answer_different_problem and style_matched_wrong controls")

    audit = {
        "format": DATASET_FORMAT,
        "dataset_fingerprint": _digest(pairs),
        "total_pairs": len(pairs),
        "counts_by_split": counts,
        "groups_by_split": {s: sorted(groups_by_split[s]) for s in SPLITS},
        "leakage_checks": {
            "group_disjoint": True,
            "problem_state_disjoint": True,
            "surface_text_disjoint": True,
            "positive_equivalence_verified": True,
        },
        "caveat": THEORY_CAVEAT,
    }
    return audit


def declare_jepa_protocol(dataset_audit, *, rank=8, max_steps=60, lr=1e-2, max_damage=0.05,
                          min_improvement=0.05, familywise_alpha=0.05, seed=0):
    """Freeze a small-budget, reviewable experimental protocol before any predictor training."""
    require(type(dataset_audit) is dict and "dataset_fingerprint" in dataset_audit,
            "valid dataset_audit is required")
    require(type(rank) is int and 1 <= rank <= MAX_HIDDEN_DIM, "rank must be in [1, 256]")
    require(type(max_steps) is int and 1 <= max_steps <= MAX_STEPS, f"max_steps must be in [1, {MAX_STEPS}]")
    require(type(lr) in (int, float) and math.isfinite(lr) and 0 < lr <= 1.0, "lr must be in (0, 1]")
    require(type(max_damage) in (int, float) and 0.0 <= max_damage <= 1.0, "max_damage must be in [0, 1]")
    require(type(min_improvement) in (int, float) and 0.0 <= min_improvement <= 1.0, "min_improvement must be in [0, 1]")
    require(type(familywise_alpha) in (int, float) and 1e-6 <= familywise_alpha <= 0.2, "invalid alpha")
    require(type(seed) is int and 0 <= seed < 2**31, "invalid seed")

    spec = {
        "dataset_fingerprint": dataset_audit["dataset_fingerprint"],
        "splits": {s: list(dataset_audit["groups_by_split"][s]) for s in SPLITS},
        "budget": {
            "rank": rank,
            "max_steps": max_steps,
            "lr": float(lr),
            "max_params": MAX_PARAMS,
            "frozen_downstream_evaluator": True,
            "backbone_weights_frozen": True,
        },
        "matched_capacity_baseline": "closed_form_low_rank_ridge_and_procrustes",
        "thresholds": {
            "min_improvement": float(min_improvement),
            "max_damage": float(max_damage),
            "familywise_alpha": float(familywise_alpha),
        },
        "seed": seed,
        "caveat": THEORY_CAVEAT,
    }
    return {"format": PROTOCOL_FORMAT, "spec": spec, "fingerprint": _digest(spec)}


def collapse_and_rank_diagnostics(z, *, rtol=1e-6):
    """Float64 collapse, participation rank, effective rank, and numerical rank diagnostics."""
    require(torch.is_tensor(z) and z.ndim == 2 and z.shape[0] >= 2 and z.shape[1] >= 1,
            "representations must be a 2D tensor with >= 2 rows")
    z64 = z.detach().to("cpu", torch.float64)
    require(bool(torch.isfinite(z64).all()), "representations must be finite")
    centered = z64 - z64.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / max(1, z64.shape[0] - 1)
    eigvals = torch.linalg.eigvalsh(cov).clamp(min=0.0).flip(0)
    total = float(eigvals.sum().item())
    sq_sum = float(eigvals.square().sum().item())
    if total <= EPS or sq_sum <= EPS:
        return {
            "ambient_dim": int(z64.shape[1]),
            "participation_rank": None,
            "effective_rank": None,
            "numerical_rank": 0,
            "rank_rtol": float(rtol),
            "total_variance": total,
            "top_eigenvalues": eigvals[:8].tolist(),
            "collapsed": True,
            "undefined_reason": "zero_covariance_matrix",
        }
    p = eigvals / total
    p_pos = p[p > 0]
    eff_rank = float(torch.exp(-(p_pos * p_pos.log()).sum()).item())
    part_rank = float((total * total) / sq_sum)
    num_rank = int((eigvals > float(eigvals[0].item()) * rtol).sum().item())
    return {
        "ambient_dim": int(z64.shape[1]),
        "participation_rank": part_rank,
        "effective_rank": eff_rank,
        "numerical_rank": num_rank,
        "rank_rtol": float(rtol),
        "total_variance": total,
        "top_eigenvalues": eigvals[:8].tolist(),
        "collapsed": num_rank <= 1 or part_rank < 1.5,
        "undefined_reason": None,
    }


def _fit_matched_capacity_linear(x_fit, y_fit, *, rank, ridge=1e-4):
    """Closed-form rank-r linear predictor W = U_r @ V_r^T (matched parameter capacity)."""
    x = x_fit.detach().to("cpu", torch.float64)
    y = y_fit.detach().to("cpu", torch.float64)
    d_in, d_out = x.shape[1], y.shape[1]
    r = min(rank, d_in, d_out)
    # Ridge solution in float64, truncated to exact rank r via SVD
    gram = x.T @ x + ridge * torch.eye(d_in, dtype=torch.float64)
    w_full = torch.linalg.solve(gram, x.T @ y)  # [d_in, d_out]
    u, s, vh = torch.linalg.svd(w_full, full_matrices=False)
    w_low = (u[:, :r] * s[:r]) @ vh[:r, :]
    param_count = d_in * r + r * d_out
    return w_low, param_count


def _fit_jepa_low_rank_predictor(x_fit, y_fit, *, rank, steps, lr, seed, weight_decay=1e-4):
    """Bounded CPU low-rank JEPA predictor P(x) = (x @ A) @ B trained on verified positives only."""
    x = x_fit.detach().to("cpu", torch.float64)
    y = y_fit.detach().to("cpu", torch.float64)
    d_in, d_out = x.shape[1], y.shape[1]
    r = min(rank, d_in, d_out)
    param_count = d_in * r + r * d_out
    require(param_count <= MAX_PARAMS, "predictor exceeds declared parameter budget")

    gen = torch.Generator().manual_seed(int(seed))
    a = (torch.randn(d_in, r, generator=gen, dtype=torch.float64) / math.sqrt(d_in)).requires_grad_(True)
    b = (torch.randn(r, d_out, generator=gen, dtype=torch.float64) / math.sqrt(r)).requires_grad_(True)
    opt = torch.optim.AdamW([a, b], lr=float(lr), weight_decay=float(weight_decay))
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        pred = (x @ a) @ b
        loss = (pred - y).square().mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    with torch.no_grad():
        w = (a @ b).detach()
    return w, param_count, {"initial_loss": losses[0], "final_loss": losses[-1], "steps": steps}


def _geometry_metrics(pred, target):
    p = pred.detach().to("cpu", torch.float64)
    t = target.detach().to("cpu", torch.float64)
    mse = float((p - t).square().mean().item())
    t_energy = float(t.square().mean().item())
    rel_mse = mse / t_energy if t_energy > EPS else None
    p_norm = p.norm(dim=1)
    t_norm = t.norm(dim=1)
    valid = (p_norm > EPS) & (t_norm > EPS)
    if bool(valid.any()):
        cos = ((p[valid] * t[valid]).sum(dim=1) / (p_norm[valid] * t_norm[valid])).clamp(-1.0, 1.0)
        mean_cos = float(cos.mean().item())
    else:
        mean_cos = None
    return {"mse": mse, "relative_mse": rel_mse, "mean_cosine": mean_cos, "count": int(p.shape[0])}


def _paired_group_hoeffding(values, alpha):
    """Conservative bounded [-1, 1] group-mean Hoeffding interval (matches #30 convention)."""
    require(bool(values) and all(math.isfinite(v) and -1 <= v <= 1 for v in values),
            "group contrasts must be finite and in [-1, 1]")
    require(math.isfinite(alpha) and 0 < alpha < 1, "invalid interval alpha")
    n = len(values)
    mean = math.fsum(values) / n
    radius = math.sqrt(2.0 * math.log(2.0 / alpha) / n)
    return {"mean": mean, "interval": [max(-1.0, mean - radius), min(1.0, mean + radius)], "groups": n}


def _score(scorer, vec, row, name):
    value = float(scorer(vec, row))
    require(math.isfinite(value) and 0 <= value <= 1, f"{name} must return finite values in [0, 1]")
    return value


def representation_fingerprint(mapping, pairs):
    """Validate bounded frozen input vectors and bind every pair's exact tensor bytes."""
    require(type(mapping) is dict and set(mapping) == {r['pair_id'] for r in pairs},
            "representations must cover exactly the dataset pair IDs")
    h = hashlib.sha256()
    width = None
    for pid in sorted(mapping):
        value = mapping[pid]
        require(torch.is_tensor(value) and value.ndim == 1 and value.is_floating_point()
                and 1 <= value.numel() <= MAX_HIDDEN_DIM and bool(torch.isfinite(value).all()),
                "representations must be finite bounded 1D floating tensors")
        require(width is None or width == value.numel(), "representation widths must agree")
        width = value.numel()
        h.update(_canonical([pid, str(value.dtype), width]).encode())
        h.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _state_derangement(rows):
    """Rotate state-sorted rows by the largest state multiplicity; reject impossible nulls."""
    ordered = sorted(range(len(rows)), key=lambda i: (rows[i]['problem_state_id_a'], rows[i]['pair_id']))
    counts = {}
    for row in rows:
        state = row['problem_state_id_a']
        counts[state] = counts.get(state, 0) + 1
    shift = max(counts.values())
    require(len(rows) >= 2 and shift * 2 <= len(rows),
            "shuffled null requires a derangement across distinct fit problem states")
    perm = [None] * len(rows)
    for pos, idx in enumerate(ordered):
        perm[idx] = ordered[(pos + shift) % len(rows)]
    require(all(rows[i]['problem_state_id_a'] != rows[j]['problem_state_id_b'] for i, j in enumerate(perm)),
            "shuffled null requires distinct problem states")
    return perm


def evaluate_semantic_view_experiment(protocol, dataset, *, rep_a, rep_b,
                                      target_scorer, off_target_scorer):
    """Run audited semantic-view JEPA vs matched-capacity baseline on frozen representations.

    ``rep_a`` and ``rep_b`` map ``pair_id -> 1D float tensor`` (frozen representations).
    ``target_scorer(pred_vec, pair_row) -> float in [0, 1]`` scores held-out transfer.
    ``off_target_scorer(pred_vec, pair_row) -> float in [0, 1]`` scores unrelated-task preservation.
    """
    require(type(protocol) is dict and protocol.get("format") == PROTOCOL_FORMAT, "invalid protocol")
    audit = audit_semantic_views(dataset)
    spec = protocol["spec"]
    require(protocol.get('fingerprint') == _digest(spec), "protocol fingerprint mismatch")
    budget, thresholds = spec['budget'], spec['thresholds']
    expected = declare_jepa_protocol(audit, rank=budget['rank'], max_steps=budget['max_steps'],
        lr=budget['lr'], max_damage=thresholds['max_damage'], min_improvement=thresholds['min_improvement'],
        familywise_alpha=thresholds['familywise_alpha'], seed=spec['seed'])
    require(protocol == expected, "protocol does not match canonical declaration")
    require(audit["dataset_fingerprint"] == spec["dataset_fingerprint"],
            "dataset fingerprint does not match declared protocol")

    pairs = dataset["pairs"]
    rep_fingerprints = {"rep_a": representation_fingerprint(rep_a, pairs),
                        "rep_b": representation_fingerprint(rep_b, pairs)}
    fit_pos = [r for r in pairs if r["split"] == "fit" and r["condition_kind"] == CONDITION_POSITIVE]
    test_by_kind = {
        k: [r for r in pairs if r["split"] == "test" and r["condition_kind"] == k]
        for k in CONDITION_KINDS
    }

    def _stack(rows, mapping):
        return torch.stack([mapping[r["pair_id"]].detach().to("cpu", torch.float64) for r in rows])

    perm = _state_derangement(fit_pos)
    x_fit = _stack(fit_pos, rep_a)
    y_fit = _stack(fit_pos, rep_b)

    budget = spec["budget"]
    w_base, params_base = _fit_matched_capacity_linear(x_fit, y_fit, rank=budget["rank"])
    w_jepa, params_jepa, train_log = _fit_jepa_low_rank_predictor(
        x_fit, y_fit, rank=budget["rank"], steps=budget["max_steps"], lr=budget["lr"], seed=spec["seed"]
    )
    require(params_base == params_jepa, "baseline and JEPA predictor must have matched parameter capacity")

    # Shuffled-pair negative baseline on fit positives (deranged permutation)
    y_shuf = y_fit[torch.tensor(perm, dtype=torch.long)]
    w_shuf, _ = _fit_matched_capacity_linear(x_fit, y_shuf, rank=budget["rank"])

    models = {
        "jepa_predictor": w_jepa,
        "matched_capacity_linear": w_base,
        "shuffled_pair_null": w_shuf,
    }

    # Evaluate geometry & collapse on strictly held-out test split, separately by condition_kind
    test_pos = test_by_kind[CONDITION_POSITIVE]
    test_groups = sorted({r["group_id"] for r in test_pos})
    interval_count = len(models) * 2 + 2
    alpha_per = spec["thresholds"]["familywise_alpha"] / interval_count

    results, scores_by_model = {}, {}
    for name, w in models.items():
        geom_by_condition = {}
        for kind in CONDITION_KINDS:
            rows_k = test_by_kind[kind]
            xk, yk = _stack(rows_k, rep_a), _stack(rows_k, rep_b)
            pred_k = xk @ w
            geom_by_condition[kind] = _geometry_metrics(pred_k, yk)

        x_pos_test = _stack(test_pos, rep_a)
        pred_pos_test = x_pos_test @ w
        collapse = collapse_and_rank_diagnostics(pred_pos_test)

        # Frozen downstream transfer & unrelated-task damage grouped by test concept family
        target_by_g = {g: [] for g in test_groups}
        damage_by_g = {g: [] for g in test_groups}
        base_target_by_g = {g: [] for g in test_groups}
        for row, p_vec, raw_x in zip(test_pos, pred_pos_test, x_pos_test):
            g = row["group_id"]
            sc_pred = _score(target_scorer, p_vec, row, 'target_scorer')
            sc_raw = _score(target_scorer, raw_x, row, 'target_scorer')
            dmg = _score(off_target_scorer, raw_x, row, 'off_target_scorer') - _score(off_target_scorer, p_vec, row, 'off_target_scorer')
            target_by_g[g].append(sc_pred - sc_raw)
            base_target_by_g[g].append(sc_pred)
            damage_by_g[g].append(dmg)

        gain_groups = [math.fsum(target_by_g[g]) / len(target_by_g[g]) for g in test_groups]
        dmg_groups = [math.fsum(damage_by_g[g]) / len(damage_by_g[g]) for g in test_groups]
        gain_iv = _paired_group_hoeffding(gain_groups, alpha_per)
        gain_iv['clears_threshold'] = gain_iv['interval'][0] > thresholds['min_improvement']
        gain_iv['min_improvement'] = thresholds['min_improvement']
        dmg_iv = _paired_group_hoeffding(dmg_groups, alpha_per)
        dmg_iv["budget"] = spec["thresholds"]["max_damage"]
        dmg_iv["observed_breach"] = dmg_iv["mean"] > spec["thresholds"]["max_damage"]
        dmg_iv["upper_bound_within_budget"] = dmg_iv["interval"][1] <= spec["thresholds"]["max_damage"]

        results[name] = {
            "param_count": params_jepa,
            "collapse_and_rank": collapse,
            "heldout_geometry_by_condition": geom_by_condition,
            "heldout_behavioral_transfer_vs_unmapped": gain_iv,
            "unrelated_task_damage": dmg_iv,
        }
        scores_by_model[name] = {g: math.fsum(base_target_by_g[g]) / len(base_target_by_g[g]) for g in test_groups}

    comparisons = {}
    for other in ('matched_capacity_linear', 'shuffled_pair_null'):
        iv = _paired_group_hoeffding([scores_by_model['jepa_predictor'][g] - scores_by_model[other][g]
                                      for g in test_groups], alpha_per)
        iv.update(min_improvement=thresholds['min_improvement'],
                  clears_threshold=iv['interval'][0] > thresholds['min_improvement'])
        comparisons['jepa_minus_' + other] = iv
    damage = results['jepa_predictor']['unrelated_task_damage']
    established = (all(iv['clears_threshold'] for iv in comparisons.values())
        and results['jepa_predictor']['heldout_behavioral_transfer_vs_unmapped']['clears_threshold']
        and damage['upper_bound_within_budget'] and not results['jepa_predictor']['collapse_and_rank']['collapsed'])

    report = {
        "format": REPORT_FORMAT,
        "protocol_fingerprint": protocol["fingerprint"],
        "dataset_fingerprint": audit["dataset_fingerprint"],
        "audit": audit,
        "train_log": train_log,
        "models": results,
        "representation_fingerprints": rep_fingerprints,
        "fit_null_permutation": [fit_pos[i]['pair_id'] for i in perm],
        "paired_comparisons": comparisons,
        "uncertainty": {"method": "bonferroni_group_hoeffding", "interval_count": interval_count,
                        "familywise_alpha": thresholds['familywise_alpha'], "per_bound_alpha": alpha_per},
        "status": 'fail' if damage['observed_breach'] else ('pass' if established else 'inconclusive'),
        "caveat": THEORY_CAVEAT,
    }
    report["fingerprint"] = _digest(report)
    return report
