"""Controlled JEPA regularizer ablation: plain, whitening, SIGReg, and PolarReg (#27).

Compares four learning objectives on identical verified semantic views (#26),
identical low-rank projector architecture, identical AdamW optimizer budget, and
identical random seeds:
  - ``plain``: pure MSE alignment without collapse regularizer
  - ``whitening``: alignment + covariance whitening ``||Cov(z) - I||_F^2 / d``
  - ``sigreg``: alignment + Sketched Isotropic Gaussian Regularization
    (Epps-Pulley 1D characteristic-function test along random unit directions)
  - ``polarreg``: alignment + radial-norm stabilization + hyperspherical angular
    uniformity repulsion

All hyperparameter tuning occurs strictly on calibration groups; failed or
nonfinite runs are retained and reported explicitly.  This learning-objective
experiment is strictly separate from post-hoc subspace-whitened Procrustes; no
method is treated as an automatic upgrade.
"""
from __future__ import annotations

import hashlib
import json
import math

import torch

from .jacobian_lens import require
from . import jepa_semantic_views as jsv

REPORT_FORMAT = "model-looking-glass-jepa-regularizer-ablation-v1"
METHODS = ("plain", "whitening", "sigreg", "polarreg")
MAX_SEEDS = 8
MAX_STEPS = 300
EPS = 1e-12

THEORY_MISMATCHES = {
    "plain": (
        "No collapse regularizer; relies solely on frozen target variance to prevent "
        "dimensional collapse."
    ),
    "whitening": (
        "Penalizes ||Cov(z) - I||_F^2 / d (VICReg/whitening). Assumes full-rank "
        "well-conditioned batch covariances; finite mini-batches where N <= d produce "
        "rank-deficient empirical covariances and anisotropic transformer residuals "
        "need not be isotropic."
    ),
    "sigreg": (
        "Discrete normalized CF surrogate; omits the paper's sample-count-scaled trapezoidal integral. "
        "Sketched Isotropic Gaussian Regularization (Epps-Pulley characteristic-function "
        "test on random 1D unit projections against N(0, 1)). Cramér-Wold isotropic "
        "Gaussianity assumes continuous i.i.d. samples matching an isotropic standard "
        "Gaussian target, whereas finite frozen transformer activations are discrete "
        "and anisotropic; enforcing isotropy can distort task-relevant principal axes."
    ),
    "polarreg": (
        "Radial/angular surrogate, not the paper's quantile-matched, normalized-step PolarReg implementation. "
        "Decomposes regularization into radial norm concentration around sqrt(d) and "
        "angular hyperspherical uniformity log E[exp(-2 ||u_i - u_j||^2)]. Assumes "
        "target concept states should spread uniformly on the hypersphere, which can "
        "conflict with naturally clustered semantic families."
    ),
    "general_scope": (
        "Predictor-only MSE regression on frozen inputs/targets, with no learned encoder. "
        "Learning-objective ablation strictly separate from post-hoc subspace-whitened "
        "Procrustes. No regularizer is an automatic upgrade; held-out causal response "
        "and off-target damage determine utility."
    ),
}


def declare_regularizer_protocol(dataset_audit, *, rank=4, steps=60, lr=0.05,
                                reg_weight_grid=(0.01, 0.1, 0.5), seeds=(0, 1),
                                max_damage=0.05, familywise_alpha=0.05):
    require(type(rank) is int and 1 <= rank <= jsv.MAX_HIDDEN_DIM, 'invalid rank')
    require(type(steps) is int and 1 <= steps <= MAX_STEPS, 'invalid steps')
    require(type(lr) in (int, float) and math.isfinite(lr) and lr > 0, 'invalid lr')
    require(type(max_damage) in (int, float) and math.isfinite(max_damage) and 0 <= max_damage <= 1, 'invalid max_damage')
    require(type(familywise_alpha) in (int, float) and math.isfinite(familywise_alpha)
            and 1e-6 <= familywise_alpha <= .2, 'invalid familywise_alpha')
    require(type(reg_weight_grid) in (list, tuple) and 1 <= len(reg_weight_grid) <= 8
            and all(type(w) in (int, float) and math.isfinite(w) and w >= 0 for w in reg_weight_grid), 'invalid reg_weight_grid')
    require(type(seeds) in (list, tuple) and 1 <= len(seeds) <= MAX_SEEDS and len(set(seeds)) == len(seeds)
            and all(type(s) is int and 0 <= s < 2**31 for s in seeds), 'invalid seeds')
    spec = dict(dataset_fingerprint=dataset_audit['dataset_fingerprint'], rank=rank, steps=steps, lr=float(lr),
                reg_weight_grid=list(reg_weight_grid), seeds=list(seeds), max_damage=float(max_damage),
                familywise_alpha=float(familywise_alpha), methods=list(METHODS))
    return dict(format='model-looking-glass-jepa-regularizer-protocol-v1', spec=spec, fingerprint=_digest(spec))


def _digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def whitening_loss(z):
    """Empirical covariance whitening penalty ||Cov(z) - I||_F^2 / d."""
    n, d = z.shape
    if n < 2:
        return z.new_tensor(0.0)
    centered = z - z.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / (n - 1)
    eye = torch.eye(d, dtype=z.dtype, device=z.device)
    return (cov - eye).square().sum() / float(d)


def sigreg_loss(z, *, num_slices=16, num_knots=9, t_max=3.0, generator=None):
    """Sketched Isotropic Gaussian Regularization via 1D Epps-Pulley CF test."""
    n, d = z.shape
    if n < 2:
        return z.new_tensor(0.0)
    dirs = torch.randn(d, num_slices, generator=generator, dtype=z.dtype, device=z.device)
    dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp(min=EPS)
    proj = z @ dirs  # [N, S]
    t = torch.linspace(-t_max, t_max, num_knots, dtype=z.dtype, device=z.device)  # [K]
    # Standard normal CF: phi_0(t) = exp(-t^2 / 2)
    phi0 = torch.exp(-0.5 * t.square())  # [K]
    weights = torch.exp(-0.5 * t.square())  # Epps-Pulley Gaussian weight
    weights = weights / weights.sum()
    angles = proj.unsqueeze(-1) * t.view(1, 1, -1)  # [N, S, K]
    cos_mean = torch.cos(angles).mean(dim=0)  # [S, K]
    sin_mean = torch.sin(angles).mean(dim=0)  # [S, K]
    sq_err = (cos_mean - phi0.view(1, -1)).square() + sin_mean.square()
    return (sq_err * weights.view(1, -1)).sum(dim=-1).mean()


def polarreg_loss(z, *, angular_temp=2.0):
    """PolarReg: radial concentration around sqrt(d) + angular uniformity on S^{d-1}."""
    n, d = z.shape
    if n < 2:
        return z.new_tensor(0.0)
    norms = z.norm(dim=1).clamp(min=EPS)
    target_r = math.sqrt(float(d))
    radial = ((norms - target_r) / target_r).square().mean()
    unit = z / norms.unsqueeze(1)
    sq_dists = torch.cdist(unit, unit, p=2).square()
    mask = ~torch.eye(n, dtype=torch.bool, device=z.device)
    # log-mean-exp over off-diagonal pairs (Wang & Isola hyperspherical uniformity)
    off = -angular_temp * sq_dists[mask]
    angular = torch.logsumexp(off, dim=0) - math.log(float(n * (n - 1)))
    return radial + angular


def radial_angular_diagnostics(z):
    """Exact float64 radial norm distribution and angular uniformity diagnostics."""
    require(torch.is_tensor(z) and z.ndim == 2 and z.shape[0] >= 2 and z.shape[1] >= 1,
            "z must be a 2D tensor with >= 2 rows")
    z64 = z.detach().to("cpu", torch.float64)
    require(bool(torch.isfinite(z64).all()), "z must be finite")
    n = z64.shape[0]
    norms = z64.norm(dim=1)
    mean_norm = float(norms.mean().item())
    std_norm = float(norms.std(unbiased=True).item()) if n > 1 else 0.0
    radial_cv = float(std_norm / mean_norm) if mean_norm > EPS else None

    valid = norms > EPS
    valid_count = int(valid.sum().item())
    if valid_count < 2:
        return {
            "mean_norm": mean_norm,
            "std_norm": std_norm,
            "min_norm": float(norms.min().item()),
            "max_norm": float(norms.max().item()),
            "radial_cv": radial_cv,
            "mean_pairwise_cosine": None,
            "std_pairwise_cosine": None,
            "angular_uniformity_energy": None,
            "valid_unit_count": valid_count,
        }
    unit = z64[valid] / norms[valid].unsqueeze(1)
    gram = (unit @ unit.T).clamp(-1.0, 1.0)
    mask = ~torch.eye(valid_count, dtype=torch.bool)
    off_cos = gram[mask]
    sq_dists = (2.0 - 2.0 * off_cos).clamp(min=0.0)
    uniformity = float(
        (torch.logsumexp(-2.0 * sq_dists, dim=0) - math.log(float(off_cos.numel()))).item()
    )
    return {
        "mean_norm": mean_norm,
        "std_norm": std_norm,
        "min_norm": float(norms.min().item()),
        "max_norm": float(norms.max().item()),
        "radial_cv": radial_cv,
        "mean_pairwise_cosine": float(off_cos.mean().item()),
        "std_pairwise_cosine": float(off_cos.std(unbiased=True).item()) if off_cos.numel() > 1 else 0.0,
        "angular_uniformity_energy": uniformity,
        "valid_unit_count": valid_count,
    }


def _train_one(method, x_fit, y_fit, *, rank, reg_weight, steps, lr, seed, weight_decay=1e-4):
    """Train one matched low-rank predictor under ``method``. Reports failures explicitly."""
    d_in, d_out = x_fit.shape[1], y_fit.shape[1]
    r = min(rank, d_in, d_out)
    param_count = d_in * r + r * d_out
    gen = torch.Generator().manual_seed(int(seed))
    a = (torch.randn(d_in, r, generator=gen, dtype=torch.float64) / math.sqrt(d_in)).requires_grad_(True)
    b = (torch.randn(r, d_out, generator=gen, dtype=torch.float64) / math.sqrt(r)).requires_grad_(True)
    opt = torch.optim.AdamW([a, b], lr=float(lr), weight_decay=float(weight_decay))
    slice_gen = torch.Generator().manual_seed(int(seed) + 17)

    init_loss, final_loss = None, None
    for step in range(steps):
        opt.zero_grad()
        pred = (x_fit @ a) @ b
        align = (pred - y_fit).square().mean()
        if method == "plain" or reg_weight == 0.0:
            reg = pred.new_tensor(0.0)
        elif method == "whitening":
            reg = whitening_loss(pred)
        elif method == "sigreg":
            reg = sigreg_loss(pred, generator=slice_gen)
        elif method == "polarreg":
            reg = polarreg_loss(pred)
        else:
            raise ValueError(f"unsupported method {method!r}")
        loss = align + float(reg_weight) * reg
        if not bool(torch.isfinite(loss)):
            return {
                "status": "failed_nonfinite",
                "failure_step": step,
                "param_count": param_count,
                "weight": None,
                "initial_loss": init_loss,
                "final_loss": None,
            }
        loss.backward()
        opt.step()
        val = float(loss.item())
        if init_loss is None:
            init_loss = val
        final_loss = val

    with torch.no_grad():
        w = (a @ b).detach()
    if not bool(torch.isfinite(w).all()):
        return {
            "status": "failed_nonfinite",
            "failure_step": steps - 1,
            "param_count": param_count,
            "weight": None,
            "initial_loss": init_loss,
            "final_loss": final_loss,
        }
    return {
        "status": "ok",
        "failure_step": None,
        "param_count": param_count,
        "weight": w,
        "initial_loss": init_loss,
        "final_loss": final_loss,
    }


def run_regularizer_ablation(dataset, *, rep_a, rep_b, target_scorer, off_target_scorer,
                             rank=4, steps=60, lr=0.05, reg_weight_grid=(0.01, 0.1, 0.5),
                             seeds=(0, 1), max_damage=0.05, familywise_alpha=0.05, protocol=None):
    """Run controlled calibration-tuned ablation across plain, whitening, SIGReg, and PolarReg.

    Hyperparameter tuning uses ONLY ``calibration`` groups. ``test`` groups are
    evaluated once per selected configuration. Failed runs are retained and
    reported explicitly rather than dropped.
    """
    audit = jsv.audit_semantic_views(dataset)
    declaration = declare_regularizer_protocol(audit, rank=rank, steps=steps, lr=lr,
        reg_weight_grid=reg_weight_grid, seeds=seeds, max_damage=max_damage, familywise_alpha=familywise_alpha)
    if protocol is not None:
        require(protocol == declaration, 'protocol fingerprint or declared configuration mismatch')
    protocol = declaration
    require(type(rank) is int and 1 <= rank <= jsv.MAX_HIDDEN_DIM, "invalid rank")
    require(type(steps) is int and 1 <= steps <= MAX_STEPS, f"steps must be in [1, {MAX_STEPS}]")
    require(type(lr) in (int, float) and math.isfinite(lr) and lr > 0, "lr must be positive")
    require(type(reg_weight_grid) in (list, tuple) and 1 <= len(reg_weight_grid) <= 8
            and all(type(w) in (int, float) and math.isfinite(w) and w >= 0 for w in reg_weight_grid),
            "invalid reg_weight_grid")
    require(type(seeds) in (list, tuple) and 1 <= len(seeds) <= MAX_SEEDS
            and all(type(s) is int and s >= 0 for s in seeds), "invalid seeds")

    pairs = dataset["pairs"]
    rep_fingerprints = {'rep_a': jsv.representation_fingerprint(rep_a, pairs),
                        'rep_b': jsv.representation_fingerprint(rep_b, pairs)}
    fit_pos = [r for r in pairs if r["split"] == "fit" and r["condition_kind"] == jsv.CONDITION_POSITIVE]
    cal_pos = [r for r in pairs if r["split"] == "calibration" and r["condition_kind"] == jsv.CONDITION_POSITIVE]
    test_pos = [r for r in pairs if r["split"] == "test" and r["condition_kind"] == jsv.CONDITION_POSITIVE]
    test_groups = sorted({r["group_id"] for r in test_pos})

    def _stack(rows, mapping):
        return torch.stack([mapping[r["pair_id"]].detach().to("cpu", torch.float64) for r in rows])

    x_fit, y_fit = _stack(fit_pos, rep_a), _stack(fit_pos, rep_b)
    x_cal, y_cal = _stack(cal_pos, rep_a), _stack(cal_pos, rep_b)
    x_test, y_test = _stack(test_pos, rep_a), _stack(test_pos, rep_b)

    # Four gain/damage pairs plus three regularizer-vs-plain gain/damage pairs.
    interval_count = len(METHODS) * 2 + (len(METHODS) - 1) * 2
    alpha_per = float(familywise_alpha) / interval_count
    ablation = {}
    failed_runs = []
    seed_group_scores = {method: {} for method in METHODS}

    for method in METHODS:
        grid = [0.0] if method == "plain" else [float(w) for w in reg_weight_grid]
        calibration_trials = []
        best_weight = None
        best_cal_score = -float("inf")

        # Strict calibration-only tuning: test split is never accessed here!
        for rw in grid:
            cal_scores = []
            trial_failures = 0
            for sd in seeds:
                trained = _train_one(method, x_fit, y_fit, rank=rank, reg_weight=rw,
                                     steps=steps, lr=lr, seed=sd)
                if trained["status"] != "ok":
                    trial_failures += 1
                    failed_runs.append({
                        "phase": "calibration",
                        "method": method,
                        "reg_weight": rw,
                        "seed": sd,
                        "status": trained["status"],
                        "failure_step": trained["failure_step"],
                    })
                    continue
                pred_cal = x_cal @ trained["weight"]
                col_cal = jsv.collapse_and_rank_diagnostics(pred_cal)
                # Calibration selection score: mean target score on calibration positives (penalize collapse)
                try:
                    scores_c = [jsv._score(target_scorer, pv, row, 'target_scorer') for pv, row in zip(pred_cal, cal_pos)]
                except (ValueError, TypeError, OverflowError):
                    trial_failures += 1
                    failed_runs.append(dict(phase='calibration', method=method, reg_weight=rw, seed=sd,
                                            status='failed_scoring', failure_step=None))
                    continue
                mean_c = math.fsum(scores_c) / len(scores_c)
                cal_scores.append(mean_c - (0.5 if col_cal["collapsed"] else 0.0))
            mean_cal = (math.fsum(cal_scores) / len(cal_scores)) if cal_scores else None
            calibration_trials.append({
                "reg_weight": rw,
                "successful_seeds": len(cal_scores),
                "failed_seeds": trial_failures,
                "calibration_score": mean_cal,
            })
            if mean_cal is not None and mean_cal > best_cal_score:
                best_cal_score = mean_cal
                best_weight = rw

        # Evaluate selected weight on strictly held-out test split across all seeds
        if best_weight is None:
            ablation[method] = {
                "status": "all_runs_failed",
                "selected_reg_weight": None,
                "calibration_trials": calibration_trials,
                "theory_mismatch": THEORY_MISMATCHES[method],
                "seed_runs": [],
                "aggregate_test": None,
            }
            continue

        seed_runs = []
        gain_by_group_accum = {g: [] for g in test_groups}
        dmg_by_group_accum = {g: [] for g in test_groups}
        for sd in seeds:
            trained = _train_one(method, x_fit, y_fit, rank=rank, reg_weight=best_weight,
                                 steps=steps, lr=lr, seed=sd)
            if trained["status"] != "ok":
                failed_runs.append({
                    "phase": "test",
                    "method": method,
                    "reg_weight": best_weight,
                    "seed": sd,
                    "status": trained["status"],
                    "failure_step": trained["failure_step"],
                })
                seed_runs.append({"seed": sd, "status": trained["status"], "failure_step": trained["failure_step"]})
                continue
            pred_test = x_test @ trained["weight"]
            col = jsv.collapse_and_rank_diagnostics(pred_test)
            rad_ang = radial_angular_diagnostics(pred_test)
            geom = jsv._geometry_metrics(pred_test, y_test)
            # Stage every score before committing a seed: a late invalid score cannot
            # contaminate aggregates with a partial seed.
            staged = {g: [] for g in test_groups}
            try:
                for row, pv, rx in zip(test_pos, pred_test, x_test):
                    sc_p = jsv._score(target_scorer, pv, row, 'target_scorer')
                    sc_r = jsv._score(target_scorer, rx, row, 'target_scorer')
                    dmg = jsv._score(off_target_scorer, rx, row, 'off_target_scorer') - jsv._score(off_target_scorer, pv, row, 'off_target_scorer')
                    staged[row['group_id']].append((sc_p - sc_r, dmg))
            except (ValueError, TypeError, OverflowError):
                failed_runs.append(dict(phase='test', method=method, reg_weight=best_weight, seed=sd,
                                        status='failed_scoring', failure_step=None))
                seed_runs.append(dict(seed=sd, status='failed_scoring', failure_step=None))
                continue
            seed_group_scores[method][sd] = {g: [math.fsum(v[i] for v in staged[g]) / len(staged[g])
                                                   for i in (0, 1)] for g in test_groups}
            for g in test_groups:
                gain_by_group_accum[g].extend(v[0] for v in staged[g])
                dmg_by_group_accum[g].extend(v[1] for v in staged[g])
            seed_runs.append({
                "seed": sd,
                "status": "collapsed" if col["collapsed"] else "ok",
                "param_count": trained["param_count"],
                "steps": steps,
                "initial_loss": trained["initial_loss"],
                "final_loss": trained["final_loss"],
                "collapse_and_rank": col,
                "radial_angular": rad_ang,
                "heldout_geometry": geom,
            })

        ok_runs = [r for r in seed_runs if r["status"] in ("ok", "collapsed")]
        if ok_runs:
            gain_groups = [math.fsum(gain_by_group_accum[g]) / len(gain_by_group_accum[g]) for g in test_groups]
            dmg_groups = [math.fsum(dmg_by_group_accum[g]) / len(dmg_by_group_accum[g]) for g in test_groups]
            gain_iv = jsv._paired_group_hoeffding(gain_groups, alpha_per)
            dmg_iv = jsv._paired_group_hoeffding(dmg_groups, alpha_per)
            dmg_iv["budget"] = float(max_damage)
            dmg_iv["observed_breach"] = dmg_iv["mean"] > float(max_damage)
            dmg_iv["upper_bound_within_budget"] = dmg_iv["interval"][1] <= float(max_damage)
            agg_test = {
                "completed_seeds": len(ok_runs),
                "collapsed_seeds": sum(1 for r in ok_runs if r["status"] == "collapsed"),
                "heldout_causal_response": gain_iv,
                "off_target_damage": dmg_iv,
                "mean_effective_rank": math.fsum(
                    r["collapse_and_rank"]["effective_rank"] for r in ok_runs
                    if r["collapse_and_rank"]["effective_rank"] is not None
                ) / max(1, sum(1 for r in ok_runs if r["collapse_and_rank"]["effective_rank"] is not None)),
            }
        else:
            agg_test = None

        ablation[method] = {
            "status": ("ok" if len(ok_runs) == len(seeds) else "partial") if ok_runs else "all_runs_failed",
            "selected_reg_weight": best_weight,
            "calibration_trials": calibration_trials,
            "theory_mismatch": THEORY_MISMATCHES[method],
            "seed_runs": seed_runs,
            "aggregate_test": agg_test,
        }

    comparisons = {}
    for method in METHODS[1:]:
        common = sorted(set(seed_group_scores[method]) & set(seed_group_scores['plain']))
        pair = dict(status='complete' if len(common) == len(seeds) else 'incomplete', paired_seeds=common)
        for metric_index, metric in enumerate(('gain_minus_plain', 'damage_minus_plain')):
            pair[metric] = jsv._paired_group_hoeffding([
                math.fsum(seed_group_scores[method][sd][g][metric_index] - seed_group_scores['plain'][sd][g][metric_index]
                          for sd in common) / len(common) for g in test_groups], alpha_per) if common else None
        comparisons[method] = pair
    d_out = y_fit.shape[1]
    covariance_rank_cap = min(rank, x_fit.shape[1], d_out, len(fit_pos) - 1)
    report = {
        "format": REPORT_FORMAT,
        "protocol": protocol,
        "protocol_fingerprint": protocol['fingerprint'],
        "representation_fingerprints": rep_fingerprints,
        "paired_vs_plain": comparisons,
        "uncertainty": dict(method='bonferroni_group_hoeffding', interval_count=interval_count,
                            familywise_alpha=familywise_alpha, per_bound_alpha=alpha_per),
        "capacity_limits": dict(output_dim=d_out, covariance_rank_cap=covariance_rank_cap,
                                whitening_loss_floor=(d_out - covariance_rank_cap) / d_out,
                                note='Rank-r predictor cannot produce full-dimensional identity covariance; SIGReg also operates on this restricted support.'),
        "method_implementations": dict(plain='frozen_target_low_rank_mse', whitening='covariance_identity_penalty',
                                       sigreg='normalized_discrete_cf_surrogate', polarreg='radial_angular_surrogate'),
        "dataset_fingerprint": audit["dataset_fingerprint"],
        "matched_compute": {
            "rank": rank,
            "steps": steps,
            "lr": float(lr),
            "seeds": list(seeds),
            "optimizer": "AdamW",
            "separate_from_posthoc_procrustes": True,
        },
        "calibration_only_tuning": True,
        "methods": ablation,
        "failed_runs": failed_runs,
        "scope_note": THEORY_MISMATCHES["general_scope"],
    }
    report["fingerprint"] = _digest(report)
    return report
