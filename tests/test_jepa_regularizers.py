"""Controlled JEPA regularizer ablation tests (#27)."""
from __future__ import annotations

import copy
import json
import math
import pytest
import torch

from looking_glass import jepa_regularizers as jr
from looking_glass import jepa_semantic_views as jsv


@pytest.mark.parametrize('which', ['target', 'off_target'])
@pytest.mark.parametrize('bad', [60., -.1, float('nan'), float('inf')])
def test_invalid_scorers_retained_as_failed_runs(which, bad):
    ds, a, b, target, off = _make_synthetic_problem(groups_per_split=2)
    r = jr.run_regularizer_ablation(ds, rep_a=a, rep_b=b,
        target_scorer=(lambda *_:bad) if which=='target' else target,
        off_target_scorer=(lambda *_:bad) if which=='off_target' else off,
        steps=1, seeds=(0,), reg_weight_grid=(.1,))
    assert r['failed_runs'] and all(f['status']=='failed_scoring' for f in r['failed_runs'])
    assert all(m['aggregate_test'] is None for m in r['methods'].values())
    json.dumps(r, allow_nan=False)


def test_regularizer_paired_oracle_protocol_and_rank_floor(monkeypatch):
    ds, a, b, target, off = _make_synthetic_problem(groups_per_split=4)
    target = lambda vec, row: 1 / (1 + float(vec.norm()))
    scales = dict(plain=.2, whitening=.6, sigreg=.8, polarreg=1.2)
    def trained(method, *args, **kw):
        return dict(status='ok', weight=torch.eye(8,dtype=torch.float64)*scales[method],
                    param_count=64, initial_loss=1., final_loss=.5, failure_step=None)
    monkeypatch.setattr(jr, '_train_one', trained)
    kwargs = dict(rank=4, steps=1, seeds=(0,1), reg_weight_grid=(.1,))
    p = jr.declare_regularizer_protocol(jsv.audit_semantic_views(ds), **kwargs)
    bad = copy.deepcopy(p); bad['spec']['max_damage']=1.
    with pytest.raises(ValueError, match='protocol'):
        jr.run_regularizer_ablation(ds, rep_a=a, rep_b=b, target_scorer=target, off_target_scorer=off, protocol=bad, **kwargs)
    r = jr.run_regularizer_ablation(ds, rep_a=a, rep_b=b, target_scorer=target, off_target_scorer=off, protocol=p, **kwargs)
    assert r['uncertainty']['interval_count'] == 14
    assert r['uncertainty']['per_bound_alpha'] == .05/14
    assert r['capacity_limits']['whitening_loss_floor'] == .625  # 4 fit rows => centered rank <=3
    rows = [row for row in ds['pairs'] if row['split']=='test' and row['condition_kind']==jsv.CONDITION_POSITIVE]
    radius = math.sqrt(2*math.log(2/(.05/14))/4)
    for method in jr.METHODS[1:]:
        # Same row and seed paired before group averaging, with no new test scoring.
        gains = [target(a[row['pair_id']]*scales[method],row)-target(a[row['pair_id']]*scales['plain'],row) for row in rows]
        damages = [off(a[row['pair_id']]*scales['plain'],row)-off(a[row['pair_id']]*scales[method],row) for row in rows]
        pair = r['paired_vs_plain'][method]
        assert pair['status']=='complete' and pair['paired_seeds']==[0,1]
        for name, values in [('gain_minus_plain',gains), ('damage_minus_plain',damages)]:
            mean=sum(values)/len(values)
            assert pair[name]['mean']==pytest.approx(mean)
            assert pair[name]['interval']==pytest.approx([max(-1,mean-radius),min(1,mean+radius)])
    z = torch.cat((torch.eye(4,dtype=torch.float64), -torch.eye(4,dtype=torch.float64)))
    z = z * math.sqrt(7/2)
    z = torch.cat((z, torch.zeros(8,4,dtype=torch.float64)),dim=1)
    assert jr.whitening_loss(z).item()==pytest.approx(.5)  # attained rank-4/d=8 floor


def test_late_bad_test_score_discards_whole_seed_and_marks_pairs_incomplete(monkeypatch):
    ds, a, b, target, off = _make_synthetic_problem(groups_per_split=3)
    current = {}
    real_train = jr._train_one
    def train(method, *args, **kwargs):
        current.update(method=method, seed=kwargs['seed'])
        return real_train(method, *args, **kwargs)
    monkeypatch.setattr(jr, '_train_one', train)
    last = [r for r in ds['pairs'] if r['split']=='test' and r['condition_kind']==jsv.CONDITION_POSITIVE][-1]['pair_id']
    def bad_last(vec, row):
        if current == dict(method='whitening', seed=1) and row['pair_id']==last:
            return float('nan')
        return off(vec,row)
    r = jr.run_regularizer_ablation(ds, rep_a=a, rep_b=b, target_scorer=target,
        off_target_scorer=bad_last, steps=2, seeds=(0,1), reg_weight_grid=(.1,))
    assert r['methods']['whitening']['status']=='partial'
    assert r['methods']['whitening']['aggregate_test']['completed_seeds']==1
    assert r['paired_vs_plain']['whitening']['paired_seeds']==[0]
    assert r['paired_vs_plain']['whitening']['status']=='incomplete'
    assert any(f['phase']=='test' and f['status']=='failed_scoring' for f in r['failed_runs'])
    json.dumps(r, allow_nan=False)


def _make_synthetic_problem(seed=13, groups_per_split=5, d=8):
    ds = jsv.build_synthetic_semantic_view_dataset(seed=seed, groups_per_split=groups_per_split)
    gen = torch.Generator().manual_seed(seed + 500)
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=gen, dtype=torch.float64))
    rep_a, rep_b, state_vecs = {}, {}, {}
    for row in ds["pairs"]:
        for sid in (row["problem_state_id_a"], row["problem_state_id_b"]):
            if sid not in state_vecs:
                state_vecs[sid] = torch.randn(d, generator=gen, dtype=torch.float64)
        rep_a[row["pair_id"]] = state_vecs[row["problem_state_id_a"]]
        rep_b[row["pair_id"]] = state_vecs[row["problem_state_id_b"]] @ q

    def target_scorer(pred_vec, row):
        tb = rep_b[row["pair_id"]]
        cos = float(torch.dot(pred_vec, tb) / (pred_vec.norm() * tb.norm() + 1e-12))
        return max(0.0, min(1.0, 0.5 * (cos + 1.0)))

    def off_target_scorer(vec, row):
        err = abs(float(vec.norm()) - (d ** 0.5)) / (d ** 0.5)
        return max(0.0, min(1.0, 1.0 - err))

    return ds, rep_a, rep_b, target_scorer, off_target_scorer


def test_regularizer_losses_and_radial_angular_diagnostics():
    gen = torch.Generator().manual_seed(42)
    z_iso = torch.randn(64, 6, generator=gen, dtype=torch.float64)
    z_col = torch.ones(64, 6, dtype=torch.float64)

    assert float(jr.whitening_loss(z_iso)) < float(jr.whitening_loss(z_col))
    assert float(jr.sigreg_loss(z_iso, generator=torch.Generator().manual_seed(1))) < float(
        jr.sigreg_loss(z_col, generator=torch.Generator().manual_seed(1))
    )
    assert float(jr.polarreg_loss(z_iso)) < float(jr.polarreg_loss(z_col))

    diag_iso = jr.radial_angular_diagnostics(z_iso)
    assert diag_iso["mean_norm"] > 0 and diag_iso["radial_cv"] is not None
    assert abs(diag_iso["mean_pairwise_cosine"]) < 0.25

    # Exact zeros handle gracefully without NaN
    diag_zero = jr.radial_angular_diagnostics(torch.zeros(8, 4, dtype=torch.float64))
    assert diag_zero["radial_cv"] is None
    assert diag_zero["mean_pairwise_cosine"] is None
    assert diag_zero["angular_uniformity_energy"] is None


def test_controlled_ablation_matched_compute_calibration_only_and_failed_run_reporting():
    ds, rep_a, rep_b, target_scorer, off_target_scorer = _make_synthetic_problem()

    # Guard test-split isolation during calibration tuning
    test_ids = {r["pair_id"] for r in ds["pairs"] if r["split"] == "test"}
    cal_ids = {r["pair_id"] for r in ds["pairs"] if r["split"] == "calibration"}
    seen_test_calls = []

    def tracking_target_scorer(vec, row):
        if row["pair_id"] in test_ids:
            seen_test_calls.append(row["pair_id"])
        return target_scorer(vec, row)

    report = jr.run_regularizer_ablation(
        ds,
        rep_a=rep_a,
        rep_b=rep_b,
        target_scorer=tracking_target_scorer,
        off_target_scorer=off_target_scorer,
        rank=4,
        steps=40,
        lr=0.05,
        reg_weight_grid=(0.01, 0.1),
        seeds=(0, 1),
        max_damage=0.2,
    )
    assert report["format"] == jr.REPORT_FORMAT
    assert report["matched_compute"]["separate_from_posthoc_procrustes"] is True
    assert report["calibration_only_tuning"] is True
    assert set(report["methods"].keys()) == {"plain", "whitening", "sigreg", "polarreg"}

    # Every method has matched parameter count, radial/angular diagnostics, rank/collapse, and theory mismatch note
    param_counts = set()
    for method in jr.METHODS:
        m = report["methods"][method]
        assert m["status"] == "ok"
        assert m["theory_mismatch"]
        assert m["aggregate_test"] is not None
        assert len(m["seed_runs"]) == 2
        for sr in m["seed_runs"]:
            param_counts.add(sr["param_count"])
            assert "radial_cv" in sr["radial_angular"]
            assert "angular_uniformity_energy" in sr["radial_angular"]
            assert "effective_rank" in sr["collapse_and_rank"]
            assert "numerical_rank" in sr["collapse_and_rank"]
    assert len(param_counts) == 1  # exact matched capacity across all 4 methods!

    # Test rows scored ONLY during final test eval (paired pred + raw per method x seed), NEVER during calibration grid!
    n_test_pos = sum(1 for r in ds["pairs"] if r["split"] == "test" and r["condition_kind"] == jsv.CONDITION_POSITIVE)
    assert len(seen_test_calls) == 2 * 4 * 2 * n_test_pos

    # Explicit failed-run reporting when learning rate explodes to NaN/Inf
    fail_report = jr.run_regularizer_ablation(
        ds,
        rep_a=rep_a,
        rep_b=rep_b,
        target_scorer=target_scorer,
        off_target_scorer=off_target_scorer,
        rank=4,
        steps=20,
        lr=1e12,
        reg_weight_grid=(1e6,),
        seeds=(0,),
    )
    assert len(fail_report["failed_runs"]) > 0
    assert any(f["status"] == "failed_nonfinite" for f in fail_report["failed_runs"])
