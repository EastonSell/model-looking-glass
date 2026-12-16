"""JEPA semantic-view audit, leakage, collapse, and matched-capacity control tests (#26)."""
from __future__ import annotations

import copy
import math
import pytest
import torch

from looking_glass import jepa_semantic_views as jsv


@pytest.mark.parametrize('field,value', [('max_damage', 1.), ('max_steps', 2)])
def test_frozen_protocol_tampering_rejected_before_training(field, value, monkeypatch):
    from test_jepa_regularizers import _make_synthetic_problem
    ds, a, b, target, off = _make_synthetic_problem()
    p = jsv.declare_jepa_protocol(jsv.audit_semantic_views(ds))
    p['spec']['thresholds' if field == 'max_damage' else 'budget'][field] = value
    monkeypatch.setattr(jsv, '_fit_jepa_low_rank_predictor', lambda *a, **k: pytest.fail('trained tampered protocol'))
    with pytest.raises(ValueError, match='fingerprint'):
        jsv.evaluate_semantic_view_experiment(p, ds, rep_a=a, rep_b=b, target_scorer=target, off_target_scorer=off)


def test_state_derangement_and_style_wrong_contract():
    ds = jsv.build_synthetic_semantic_view_dataset(groups_per_split=2)
    wrong = next(r for r in ds['pairs'] if r['condition_kind'] == jsv.CONDITION_STYLE_WRONG)
    wrong['problem_state_id_b'] = wrong['problem_state_id_a']
    with pytest.raises(ValueError, match='distinct problem_state'):
        jsv.audit_semantic_views(ds)
    rows = [{'pair_id':str(i), 'problem_state_id_a':s, 'problem_state_id_b':s}
            for i, s in enumerate(['a','a','b','b'])]
    perm = jsv._state_derangement(rows)
    assert sorted(perm) == list(range(4))
    assert all(rows[i]['problem_state_id_a'] != rows[j]['problem_state_id_b'] for i,j in enumerate(perm))
    with pytest.raises(ValueError, match='derangement'):
        jsv._state_derangement(rows[:1])


@pytest.mark.parametrize('bad', [-.1, 1.1, float('nan'), float('inf')])
def test_semantic_view_off_target_scores_rejected_without_clamping(bad):
    from test_jepa_regularizers import _make_synthetic_problem
    ds, a, b, target, _ = _make_synthetic_problem()
    p = jsv.declare_jepa_protocol(jsv.audit_semantic_views(ds), max_steps=1)
    with pytest.raises(ValueError, match='off_target_scorer'):
        jsv.evaluate_semantic_view_experiment(p, ds, rep_a=a, rep_b=b, target_scorer=target,
                                             off_target_scorer=lambda *_: bad)


def test_paired_comparisons_multiplicity_and_representation_binding(monkeypatch):
    from test_jepa_regularizers import _make_synthetic_problem
    ds, a, b, target, off = _make_synthetic_problem(groups_per_split=6, d=3)
    target = lambda vec, row: 1 / (1 + float(vec.norm()))
    ident = torch.eye(3, dtype=torch.float64)
    base_weights = iter([ident * .2, ident * -.5])
    monkeypatch.setattr(jsv, '_fit_matched_capacity_linear', lambda *a, **k: (next(base_weights), 18))
    monkeypatch.setattr(jsv, '_fit_jepa_low_rank_predictor', lambda *a, **k: (ident * 1.2, 18, {}))
    p = jsv.declare_jepa_protocol(jsv.audit_semantic_views(ds), rank=3)
    r = jsv.evaluate_semantic_view_experiment(p, ds, rep_a=a, rep_b=b, target_scorer=target, off_target_scorer=off)
    assert r['uncertainty']['interval_count'] == 8
    assert r['uncertainty']['per_bound_alpha'] == .05 / 8
    radius = math.sqrt(2 * math.log(2 / (.05 / 8)) / 6)
    rows = [row for row in ds['pairs'] if row['split']=='test' and row['condition_kind']==jsv.CONDITION_POSITIVE]
    for name, scale in [('matched_capacity_linear', .2), ('shuffled_pair_null', -.5)]:
        mean = sum(target(a[row['pair_id']] @ (1.2*ident), row) - target(a[row['pair_id']] @ (scale*ident), row) for row in rows) / len(rows)
        iv = r['paired_comparisons']['jepa_minus_' + name]
        assert iv['mean'] == pytest.approx(mean)
        assert iv['interval'] == pytest.approx([max(-1,mean-radius), min(1,mean+radius)])
        assert iv['clears_threshold'] == (iv['interval'][0] > p['spec']['thresholds']['min_improvement'])
    assert r['representation_fingerprints']['rep_a'] == jsv.representation_fingerprint(a, ds['pairs'])
    original = r['representation_fingerprints']['rep_b']
    b[next(iter(b))] = b[next(iter(b))] + .01
    assert jsv.representation_fingerprint(b, ds['pairs']) != original
    assert 'no learned encoder' in r['caveat']


def test_declared_minimum_changes_decision_with_identical_frozen_inputs(monkeypatch):
    from test_jepa_regularizers import _make_synthetic_problem
    ds, a, b, _, _ = _make_synthetic_problem(groups_per_split=64)
    a = {pid: vec / vec.norm() for pid, vec in a.items()}
    identity = torch.eye(8, dtype=torch.float64)
    monkeypatch.setattr(jsv, '_fit_matched_capacity_linear', lambda *a, **k: (.1*identity, 128))
    monkeypatch.setattr(jsv, '_fit_jepa_low_rank_predictor', lambda *a, **k: (2*identity, 128, {}))
    outputs = []
    for threshold in (.05, .5):
        p = jsv.declare_jepa_protocol(jsv.audit_semantic_views(ds), rank=8, min_improvement=threshold, max_damage=1.)
        outputs.append(jsv.evaluate_semantic_view_experiment(p, ds, rep_a=a, rep_b=b,
            target_scorer=lambda vec,row: .9 if float(vec.norm())>1.5 else .1,
            off_target_scorer=lambda *_:.9))
    assert [r['status'] for r in outputs] == ['pass', 'inconclusive']
    assert outputs[0]['representation_fingerprints'] == outputs[1]['representation_fingerprints']
    assert outputs[0]['paired_comparisons']['jepa_minus_matched_capacity_linear']['mean'] == pytest.approx(.8)


def test_audit_rejects_same_answer_as_positive_and_cross_split_leakage():
    ds = jsv.build_synthetic_semantic_view_dataset(seed=7, groups_per_split=4)
    audit = jsv.audit_semantic_views(ds)
    assert audit["leakage_checks"] == {
        "group_disjoint": True,
        "problem_state_disjoint": True,
        "surface_text_disjoint": True,
        "positive_equivalence_verified": True,
    }
    assert "not semantic equivalence" in audit["caveat"].lower()

    # 1. Reject labeling a same-answer/different-problem pair as a semantic positive!
    bad_pos = copy.deepcopy(ds)
    for row in bad_pos["pairs"]:
        if row["condition_kind"] == jsv.CONDITION_SAME_ANSWER_DIFF_PROBLEM:
            row["condition_kind"] = jsv.CONDITION_POSITIVE
            row["equivalence_verified"] = True
            break
    with pytest.raises(ValueError, match="not semantic equivalence"):
        jsv.audit_semantic_views(bad_pos)

    # 2. Reject group leakage across fit and test
    bad_group = copy.deepcopy(ds)
    fit_gid = next(r["group_id"] for r in bad_group["pairs"] if r["split"] == "fit")
    for row in bad_group["pairs"]:
        if row["split"] == "test":
            row["group_id"] = fit_gid
            break
    with pytest.raises(ValueError, match="group leakage"):
        jsv.audit_semantic_views(bad_group)

    # 3. Reject surface text leakage across calibration and test
    bad_text = copy.deepcopy(ds)
    cal_text = next(r["view_a"] for r in bad_text["pairs"] if r["split"] == "calibration")
    for row in bad_text["pairs"]:
        if row["split"] == "test":
            row["view_a"] = cal_text
            break
    with pytest.raises(ValueError, match="text leakage"):
        jsv.audit_semantic_views(bad_text)


def test_collapse_and_rank_diagnostics_full_rank_collapsed_and_zero():
    g = torch.Generator().manual_seed(11)
    # Full rank isotropic cloud
    full = torch.randn(128, 6, generator=g, dtype=torch.float64)
    d_full = jsv.collapse_and_rank_diagnostics(full)
    assert d_full["numerical_rank"] == 6
    assert d_full["participation_rank"] > 4.5
    assert d_full["collapsed"] is False

    # Collapsed rank-1 cloud
    base = torch.randn(64, 1, generator=g, dtype=torch.float64)
    collapsed = base @ torch.tensor([[1.0, 2.0, -1.0, 0.5]], dtype=torch.float64)
    d_col = jsv.collapse_and_rank_diagnostics(collapsed)
    assert d_col["numerical_rank"] == 1
    assert d_col["collapsed"] is True

    # Exact zero / constant matrix -> explicit None, no divide-by-zero
    zeros = torch.ones(16, 4, dtype=torch.float64) * 3.0
    d_zero = jsv.collapse_and_rank_diagnostics(zeros)
    assert d_zero["numerical_rank"] == 0
    assert d_zero["participation_rank"] is None
    assert d_zero["effective_rank"] is None
    assert d_zero["collapsed"] is True


def test_semantic_view_experiment_separates_positives_from_false_positive_controls():
    ds = jsv.build_synthetic_semantic_view_dataset(seed=3, groups_per_split=6)
    audit = jsv.audit_semantic_views(ds)
    protocol = jsv.declare_jepa_protocol(audit, rank=4, max_steps=80, lr=0.05, seed=5)

    # Synthetic representations: true orthogonal rotation between view_a and view_b on same_state_positive,
    # unrelated noise on same_answer_different_problem and style_matched_wrong!
    gen = torch.Generator().manual_seed(101)
    d = 8
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=gen, dtype=torch.float64))
    rep_a, rep_b = {}, {}
    state_vecs = {}
    for row in ds["pairs"]:
        sa, sb = row["problem_state_id_a"], row["problem_state_id_b"]
        if sa not in state_vecs:
            state_vecs[sa] = torch.randn(d, generator=gen, dtype=torch.float64)
        if sb not in state_vecs:
            state_vecs[sb] = torch.randn(d, generator=gen, dtype=torch.float64)
        va = state_vecs[sa]
        vb = state_vecs[sb] @ q
        rep_a[row["pair_id"]] = va
        rep_b[row["pair_id"]] = vb

    def target_scorer(pred_vec, row):
        true_b = rep_b[row["pair_id"]]
        cos = float(torch.dot(pred_vec, true_b) / (pred_vec.norm() * true_b.norm() + 1e-12))
        return max(0.0, min(1.0, 0.5 * (cos + 1.0)))

    def off_target_scorer(vec, row):
        # Unrelated task preserves norm near sqrt(d)
        err = abs(float(vec.norm()) - (d ** 0.5)) / (d ** 0.5)
        return max(0.0, min(1.0, 1.0 - err))

    report = jsv.evaluate_semantic_view_experiment(
        protocol, ds, rep_a=rep_a, rep_b=rep_b,
        target_scorer=target_scorer, off_target_scorer=off_target_scorer,
    )
    assert report["format"] == jsv.REPORT_FORMAT
    assert len(report["fingerprint"]) == 64

    jepa = report["models"]["jepa_predictor"]
    lin = report["models"]["matched_capacity_linear"]
    shuf = report["models"]["shuffled_pair_null"]
    assert jepa["param_count"] == lin["param_count"]

    # Verified same-state positives should have much better held-out geometry than false-positive controls
    pos_cos = jepa["heldout_geometry_by_condition"][jsv.CONDITION_POSITIVE]["mean_cosine"]
    ctrl_same_ans_cos = jepa["heldout_geometry_by_condition"][jsv.CONDITION_SAME_ANSWER_DIFF_PROBLEM]["mean_cosine"]
    ctrl_wrong_cos = jepa["heldout_geometry_by_condition"][jsv.CONDITION_STYLE_WRONG]["mean_cosine"]
    assert pos_cos > ctrl_same_ans_cos + 0.2
    assert pos_cos > ctrl_wrong_cos + 0.2
    assert jepa["collapse_and_rank"]["collapsed"] is False
    assert jepa["heldout_behavioral_transfer_vs_unmapped"]["mean"] > shuf["heldout_behavioral_transfer_vs_unmapped"]["mean"]
