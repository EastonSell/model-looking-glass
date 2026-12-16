"""Text-to-ViT and Qwen2.5-VL multimodal J-space bridge falsification pilot tests (#32)."""
from __future__ import annotations

import math

import pytest
import torch
import transformers as hf

from conftest import assert_no_hooks
from looking_glass import multimodal_bridge_pilot as mbp
from looking_glass.qwen_trace import trace_decoder_causal_lm


def _make_splits_and_cases(n_fit=4, n_cal=2, n_test=16):
    splits = {
        "fit": [f"fit_g{i}" for i in range(n_fit)],
        "calibration": [f"cal_g{i}" for i in range(n_cal)],
        "test": [f"test_g{i}" for i in range(n_test)],
    }
    cases = []
    for i, g in enumerate(splits["fit"]):
        cases.append({
            "case_id": f"fit_c{i}", "group_id": g, "split": "fit", "kind": "target",
            "underlying_state_id": f"state_fit_{i}",
            "text_token_indices": [0, 1], "visual_patch_indices": [1, 2],
            "damage_modality": "both",
        })
    for i, g in enumerate(splits["test"]):
        cases.append({
            "case_id": f"test_tgt_{i}", "group_id": g, "split": "test", "kind": "target",
            "underlying_state_id": f"state_test_tgt_{i}",
            "text_token_indices": [0, 1], "visual_patch_indices": [2, 3],
            "damage_modality": "image",
        })
        cases.append({
            "case_id": f"test_off_{i}", "group_id": g, "split": "test", "kind": "off_target",
            "underlying_state_id": f"state_test_off_{i}",
            "text_token_indices": [0, 1], "visual_patch_indices": [4, 5],
            "damage_modality": "image" if i % 2 == 0 else "text",
        })
    return splits, cases


def test_standalone_vit_to_text_decoder_pilot_and_similarity_falsification():
    # Explicitly distinguishes standalone ViT from Qwen2.5-VL vision pathway
    with pytest.raises(ValueError, match="standalone_vit"):
        mbp.declare_modality_site(
            pathway=mbp.PATHWAY_STANDALONE_VIT, family="qwen2_5_vl",
            model_fingerprint="a" * 64, site="cls_token_block", layer=0, width=16,
            tokenizer_or_processor_fingerprint="b" * 64,
        )

    donor_site = mbp.declare_modality_site(
        pathway=mbp.PATHWAY_TEXT_DECODER, family="qwen3",
        model_fingerprint="1" * 64, site="block", layer=1, width=12,
        tokenizer_or_processor_fingerprint="2" * 64,
    )
    receiver_site = mbp.declare_modality_site(
        pathway=mbp.PATHWAY_STANDALONE_VIT, family="vit",
        model_fingerprint="3" * 64, site="cls_token_block", layer=0, width=16,
        tokenizer_or_processor_fingerprint="4" * 64,
    )

    splits, cases = _make_splits_and_cases(n_fit=16, n_cal=2, n_test=240)
    gen = torch.Generator().manual_seed(77)
    # True rectangular map [16, 12] of rank 4
    u_true, _ = torch.linalg.qr(torch.randn(16, 4, generator=gen, dtype=torch.float64))
    v_true, _ = torch.linalg.qr(torch.randn(12, 4, generator=gen, dtype=torch.float64))
    m_true = u_true @ v_true.T

    donor_states, receiver_states, targets = {}, {}, {}
    for c in cases:
        hd = torch.randn(12, generator=gen, dtype=torch.float64)
        hr_goal = m_true @ hd
        # Fit split holds matched underlying states; test target starts at opposite/distractor state,
        # test off-target starts at goal state so off-target damage is near 0 under the true bridge.
        if c["split"] == "fit" or c["kind"] == "off_target":
            hr_clean = hr_goal.clone()
        else:
            hr_clean = -hr_goal.clone()
        donor_states[c["case_id"]] = hd
        receiver_states[c["case_id"]] = hr_clean
        targets[c["case_id"]] = hr_goal

    def score_pass(vec, case):
        goal = targets[case["case_id"]]
        cos = float((vec @ goal) / (vec.norm() * goal.norm() + 1e-12))
        return max(0.0, min(1.0, 0.5 * (cos + 1.0)))

    # Nonlinear receiver forward + exact JVP for local linearization error check
    w_lin = torch.randn(8, 16, generator=gen, dtype=torch.float64) * 0.3
    def fwd(h):
        return torch.tanh(w_lin @ h)
    def jvp(h, dh):
        z = w_lin @ h
        return (1.0 - torch.tanh(z).square()) * (w_lin @ dh)

    report, artifact = mbp.run_multimodal_bridge_pilot(
        donor_site=donor_site, receiver_site=receiver_site,
        cases=cases, splits=splits,
        donor_states=donor_states, receiver_states=receiver_states,
        endpoint_name="vit_class_concept_alignment_v1",
        receiver_score_fn=score_pass,
        text_only_pilot_reviewed=True,
        receiver_forward_fn=fwd, receiver_jvp_fn=jvp,
        rank=4, min_improvement=0.05, max_damage=0.35, seed=5,
    )
    assert report["format"] == mbp.PILOT_FORMAT
    assert report["donor_site"]["pathway"] == mbp.PATHWAY_TEXT_DECODER
    assert report["receiver_site"]["pathway"] == mbp.PATHWAY_STANDALONE_VIT
    assert report["artifact_fingerprint"] == artifact.fingerprint
    assert report["matched_budget"]["fit_rank"] == 4
    assert report["off_target_damage_by_modality"]["image_count"] == 120
    assert report["off_target_damage_by_modality"]["text_count"] == 120
    assert len(report["local_linearization_error"]) == 240
    assert report["evidence_gate_decision"]["status"] == "pass"

    # Falsification check: high cosine similarity does NOT pass when receiver endpoint fails or breaches damage!
    def score_falsified(vec, case):
        if case["kind"] == "target":
            return 0.2  # constant: bridge causes zero behavioral gain despite high cosine!
        # Off-target: any shift away from receiver_states causes severe damage!
        base = receiver_states[case["case_id"]]
        return 1.0 if torch.allclose(vec, base, atol=1e-9) else 0.1

    falsified_report, _ = mbp.run_multimodal_bridge_pilot(
        donor_site=donor_site, receiver_site=receiver_site,
        cases=cases, splits=splits,
        donor_states=donor_states, receiver_states=receiver_states,
        endpoint_name="vit_class_concept_alignment_v1",
        receiver_score_fn=score_falsified,
        text_only_pilot_reviewed=True,
        rank=4, min_improvement=0.05, max_damage=0.05, seed=5,
    )
    assert falsified_report["evidence_gate_decision"]["status"] == "fail"
    assert falsified_report["evidence_gate_decision"]["damage"]["observed_breach"] is True


def test_qwen2_5_vl_vision_merger_to_text_decoder_saved_capture_pilot(model_factory):
    # Extract tiny real saved captures from Qwen2.5-VL vision_merger and text_decoder (#42 hooks)
    model = model_factory("qwen2_5_vl")
    before = {k: v.clone() for k, v in model.state_dict().items()}
    splits, cases = _make_splits_and_cases(n_fit=3, n_cal=1, n_test=4)

    gen = torch.Generator().manual_seed(19)
    donor_states, receiver_states = {}, {}
    image_grid_thw = torch.tensor([[1, 4, 4]], dtype=torch.int64)
    input_ids = torch.tensor([[4, 62, 60, 60, 60, 60, 63, 5]], dtype=torch.int64)
    mask = torch.ones_like(input_ids)

    for idx, c in enumerate(cases):
        px = torch.randn(16, 12, generator=gen)
        tr = trace_decoder_causal_lm(
            model, "qwen2_5_vl", input_ids, mask, run_id=f"mm-pilot-{idx}",
            layers=(1,), modules=("block",),
            pixel_values=px, image_grid_thw=image_grid_thw,
            capture_vision_merger=True,
        )
        assert tr.modality == "image_text"
        c["visual_patch_indices"] = tr.token_spans["visual_patch_indices"]
        c["text_token_indices"] = tr.token_spans["text_token_indices"]
        merger = next(ev.value for ev in tr.events if ev.event.module_kind == "qwen2_5_vl_vision_merger")
        dec = next(ev.value for ev in tr.events if ev.event.module_kind == "qwen2_5_vl_block")
        donor_states[c["case_id"]] = merger.mean(dim=0)         # [32]
        receiver_states[c["case_id"]] = dec[0, -1]              # [32]

    assert_no_hooks(model)
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, before[k], rtol=0, atol=0)

    donor_site = mbp.declare_modality_site(
        pathway=mbp.PATHWAY_QWEN25_VL_VISION, family="qwen2_5_vl",
        model_fingerprint="a" * 64, site="vision_merger", layer=0, width=32,
        tokenizer_or_processor_fingerprint="b" * 64,
    )
    receiver_site = mbp.declare_modality_site(
        pathway=mbp.PATHWAY_QWEN25_VL_TEXT, family="qwen2_5_vl",
        model_fingerprint="a" * 64, site="block", layer=1, width=32,
        tokenizer_or_processor_fingerprint="b" * 64,
    )
    report, artifact = mbp.run_multimodal_bridge_pilot(
        donor_site=donor_site, receiver_site=receiver_site,
        cases=cases, splits=splits,
        donor_states=donor_states, receiver_states=receiver_states,
        endpoint_name="qwen25vl_next_token_prob_v1",
        receiver_score_fn=lambda vec, c: float(torch.sigmoid(vec.mean()).item()),
        text_only_pilot_reviewed=True,
        rank=2, min_improvement=0.05, max_damage=0.05, seed=0,
    )
    assert report["donor_site"]["pathway"] == mbp.PATHWAY_QWEN25_VL_VISION
    assert report["receiver_site"]["pathway"] == mbp.PATHWAY_QWEN25_VL_TEXT
    assert report["evidence_gate_decision"]["status"] in ("inconclusive", "fail")  # small N=4 random weights cannot spuriously pass!
    assert len(report["token_patch_correspondence"]) == len([c for c in cases if c["split"] == "test"])
    assert "do NOT establish causal cross-modal transfer" in report["caveat"]


def _saved_pilot_inputs(n_test=8):
    splits, cases = _make_splits_and_cases(n_fit=12, n_test=n_test)
    donor_site = mbp.declare_modality_site(
        pathway=mbp.PATHWAY_TEXT_DECODER, family='qwen3', model_fingerprint='1'*64,
        site='block', layer=0, width=6, tokenizer_or_processor_fingerprint='2'*64)
    receiver_site = mbp.declare_modality_site(
        pathway=mbp.PATHWAY_STANDALONE_VIT, family='vit', model_fingerprint='3'*64,
        site='cls_token_block', layer=0, width=8, tokenizer_or_processor_fingerprint='4'*64)
    gen = torch.Generator().manual_seed(901)
    true_map = torch.randn(8, 6, generator=gen, dtype=torch.float64)
    donor, receiver, goals = {}, {}, {}
    for c in cases:
        cid = c['case_id']
        donor[cid] = torch.randn(6, generator=gen, dtype=torch.float64)
        goals[cid] = true_map @ donor[cid]
        receiver[cid] = goals[cid].clone() if c['split'] == 'fit' else -goals[cid]
    def score(vec, case):
        goal = goals[case['case_id']]
        mapped = torch.allclose(vec, goal, atol=.005, rtol=.005)
        if case['kind'] == 'target':
            return 1. if mapped else 0.
        return .5  # No off-target damage by default.
    return dict(donor_site=donor_site, receiver_site=receiver_site, cases=cases, splits=splits,
                donor_states=donor, receiver_states=receiver, receiver_score_fn=score,
                endpoint_name='synthetic_bounded_score', text_only_pilot_reviewed=True,
                rank=6, max_damage=.3), goals


@pytest.mark.parametrize('split', ['fit', 'calibration', 'test'])
def test_underlying_state_cannot_span_concept_groups_in_any_split(split):
    splits, cases = _make_splits_and_cases()
    for i, group in enumerate(splits['calibration']):
        cases.append(dict(cases[0], case_id=f'cal_c{i}', group_id=group,
                          split='calibration', underlying_state_id=f'state_cal_{i}'))
    first, second = splits[split][:2]
    for case in cases:
        if case['group_id'] in (first, second):
            case['underlying_state_id'] = 'reused-state'
    with pytest.raises(ValueError, match='underlying_state_id.*multiple concept groups'):
        mbp.validate_multimodal_cases(cases, splits)


@pytest.mark.parametrize('split', ['fit', 'calibration', 'test'])
def test_underlying_state_can_repeat_within_one_concept_group(split):
    splits, cases = _make_splits_and_cases()
    original = dict(cases[0], case_id='same-state-view', group_id=splits[split][0],
                    split=split, underlying_state_id='repeated-within-group')
    cases.extend([original, dict(original, case_id='another-same-state-view')])
    assert mbp.validate_multimodal_cases(cases, splits) == mbp._digest(cases)


def test_repeated_test_state_cannot_count_as_512_independent_groups():
    kwargs, _ = _saved_pilot_inputs(n_test=512)
    for case in kwargs['cases']:
        if case['split'] == 'test':
            case['underlying_state_id'] = 'one-repeated-test-state'
    scored = []
    score = kwargs['receiver_score_fn']
    def record(vec, case):
        scored.append(case['case_id'])
        return score(vec, case)
    kwargs['receiver_score_fn'] = record
    with pytest.raises(ValueError, match='underlying_state_id.*multiple concept groups'):
        mbp.run_multimodal_bridge_pilot(**kwargs)
    assert scored == []


@pytest.mark.parametrize('alpha', [.25, .3, .200001, .0000005, 0., float('nan'),
                                 float('inf'), True, '0.05'])
def test_familywise_alpha_is_validated_before_scaling_or_fitting(alpha, monkeypatch):
    kwargs, _ = _saved_pilot_inputs()
    kwargs['familywise_alpha'] = alpha
    def unexpected_fit(*args, **options):
        pytest.fail('invalid original alpha reached bridge fitting')
    monkeypatch.setattr(mbp, 'fit_cross_modal_bridge', unexpected_fit)
    with pytest.raises(ValueError, match='familywise_alpha.*0.000001.*0.2'):
        mbp.run_multimodal_bridge_pilot(**kwargs)


@pytest.mark.parametrize('alpha', [.0000015, .2])
def test_valid_familywise_alpha_keeps_six_interval_correction(alpha):
    kwargs, _ = _saved_pilot_inputs()
    report, _ = mbp.run_multimodal_bridge_pilot(**kwargs, familywise_alpha=alpha)
    assert report['declaration']['familywise_alpha'] == alpha
    assert report['pooled_protocol']['spec']['familywise_alpha'] == pytest.approx(alpha * 4 / 6)
    assert report['evidence_gate_decision']['uncertainty']['per_bound_alpha'] == pytest.approx(alpha / 6)
    assert report['pooled_gate_decision']['uncertainty']['per_bound_alpha'] == pytest.approx(alpha / 6)


def test_per_modality_damage_cannot_cancel_and_bounds_use_full_correction():
    kwargs, goals = _saved_pilot_inputs(n_test=512)
    target_score = kwargs['receiver_score_fn']
    def score(vec, case):
        if case['kind'] == 'target':
            return target_score(vec, case)
        mapped = torch.allclose(vec, goals[case['case_id']], atol=.005, rtol=.005)
        return (.9 if case['damage_modality'] == 'image' else .1) if mapped else .5
    kwargs.update(receiver_score_fn=score, max_damage=.2)
    report, _ = mbp.run_multimodal_bridge_pilot(**kwargs)
    decision = report['evidence_gate_decision']
    assert report['pooled_gate_decision']['status'] == 'pass'  # Reproduces the false pass.
    assert decision['damage']['mean'] == pytest.approx(0)
    assert decision['status'] == 'fail'
    assert decision['damage_by_modality']['image']['mean'] == pytest.approx(-.4)
    assert decision['damage_by_modality']['text']['mean'] == pytest.approx(.4)
    assert 'text_observed_damage_budget_breach' in decision['issues']
    assert decision['uncertainty']['simultaneous_bounds'] == 6
    assert decision['uncertainty']['per_bound_alpha'] == pytest.approx(.05/6)
    assert decision['damage_by_modality']['text']['radius'] == pytest.approx(math.sqrt(2*math.log(240)/256))
    assert report['pooled_gate_decision']['uncertainty']['per_bound_alpha'] == pytest.approx(.05/6)


def test_missing_modality_and_insufficient_precision_cannot_pass():
    kwargs, _ = _saved_pilot_inputs(n_test=512)
    report, _ = mbp.run_multimodal_bridge_pilot(**kwargs)
    assert report['evidence_gate_decision']['status'] == 'pass'
    kwargs['max_damage'] = .01
    uncertain, _ = mbp.run_multimodal_bridge_pilot(**kwargs)
    assert uncertain['evidence_gate_decision']['status'] == 'inconclusive'
    assert not uncertain['evidence_gate_decision']['damage_by_modality']['text']['upper_bound_within_budget']
    for case in kwargs['cases']:
        case['damage_modality'] = 'image'
    kwargs['max_damage'] = .3
    missing, _ = mbp.run_multimodal_bridge_pilot(**kwargs)
    assert missing['evidence_gate_decision']['status'] == 'inconclusive'
    assert missing['evidence_gate_decision']['damage_by_modality']['text'] is None
    assert 'text_damage_evidence_missing' in missing['evidence_gate_decision']['issues']


def test_group_shuffle_uses_declared_groups_for_every_case_in_arbitrary_order(monkeypatch):
    kwargs, _ = _saved_pilot_inputs()
    fit_cases = [c for c in kwargs['cases'] if c['split'] == 'fit'][:4]
    kwargs['splits']['fit'] = [c['group_id'] for c in fit_cases]
    expanded = []
    for c in fit_cases:
        for j in range(3):
            row = dict(c, case_id=f"{c['case_id']}_variant{j}")
            expanded.append(row)
            for key in ('donor_states', 'receiver_states'):
                kwargs[key][row['case_id']] = kwargs[key][c['case_id']].clone() * (1+j*.1)
    # Interleaved and reversed input order differs from declared split order.
    kwargs['cases'] = expanded[::-1] + [c for c in kwargs['cases'] if c['split'] != 'fit']
    for key in ('donor_states', 'receiver_states'):
        kwargs[key] = {c['case_id']: kwargs[key][c['case_id']] for c in kwargs['cases']}
    calls = []
    original = mbp.fit_cross_modal_bridge
    def record(x, y, **options):
        calls.append((x.clone(), y.clone()))
        return original(x, y, **options)
    monkeypatch.setattr(mbp, 'fit_cross_modal_bridge', record)
    report, _ = mbp.run_multimodal_bridge_pilot(**kwargs)
    declaration = report['declaration']
    declared = dict(zip(kwargs['splits']['fit'], declaration['anchor_permutation']))
    by_id = {c['case_id']: c for c in kwargs['cases']}
    pairs = report['shuffled_case_pairs']
    assert len(pairs) == 12 and len({p['target_case_id'] for p in pairs}) == 12
    for i, p in enumerate(pairs):
        source, target = by_id[p['source_case_id']], by_id[p['target_case_id']]
        assert source['group_id'] != target['group_id']
        assert source['underlying_state_id'] != target['underlying_state_id']
        assert declared[source['group_id']] == target['group_id']
        torch.testing.assert_close(calls[1][1][i], kwargs['receiver_states'][target['case_id']], rtol=0, atol=0)


def test_unequal_fit_group_sizes_fail_explicitly_instead_of_reusing_own_state():
    kwargs, _ = _saved_pilot_inputs()
    row = dict(kwargs['cases'][0], case_id='extra-fit-view')
    kwargs['cases'].append(row)
    for key in ('donor_states', 'receiver_states'):
        kwargs[key][row['case_id']] = kwargs[key][kwargs['cases'][0]['case_id']].clone()
    with pytest.raises(ValueError, match='equal target case counts'):
        mbp.run_multimodal_bridge_pilot(**kwargs)


def test_modality_damage_averages_within_groups_before_bounding():
    kwargs, _ = _saved_pilot_inputs(n_test=4)
    # Nine repeated off-target views in group 0 must still count as one group.
    original = next(c for c in kwargs['cases'] if c['case_id'] == 'test_off_0')
    for i in range(8):
        row = dict(original, case_id=f'repeated-off-{i}')
        kwargs['cases'].append(row)
        for key in ('donor_states', 'receiver_states'):
            kwargs[key][row['case_id']] = kwargs[key][original['case_id']].clone()
    for case in kwargs['cases']:
        case['damage_modality'] = 'both'
    receiver = kwargs['receiver_states']
    def score(vec, case):
        base = torch.equal(vec, receiver[case['case_id']])
        if case['kind'] == 'off_target':
            return .5 if base else (.1 if case['group_id'] == 'test_g0' else .5)
        return .5
    kwargs['receiver_score_fn'] = score
    report, _ = mbp.run_multimodal_bridge_pilot(**kwargs)
    for estimate in report['evidence_gate_decision']['damage_by_modality'].values():
        assert estimate['mean'] == pytest.approx(.1)  # (.4 + 0 + 0 + 0) / 4
        assert estimate['group_count'] == 4
        assert estimate['radius'] == pytest.approx(math.sqrt(2*math.log(240)/4))


def test_scoring_uses_roundtripped_artifact_and_effective_hash(tmp_path):
    kwargs, _ = _saved_pilot_inputs()
    kwargs['scale'] = .7
    observed = {}
    def score(vec, case):
        observed.setdefault(case['case_id'], []).append(vec.clone())
        return .5
    kwargs['receiver_score_fn'] = score
    report, artifact = mbp.run_multimodal_bridge_pilot(**kwargs)
    path = tmp_path / 'bridge.safetensors'
    artifact.save(path)
    saved = mbp.ba.BridgeArtifact.load(path)
    matrix = saved.manifest['scale'] * (saved.tensors['left'].double() @ saved.tensors['right'].double().T)
    assert report['effective_hashes']['effect'] == mbp.ba._tensor_hash(matrix)
    for case in kwargs['cases']:
        if case['split'] != 'test':
            continue
        cid = case['case_id']
        expected = saved.apply(kwargs['donor_states'][cid].unsqueeze(0))[0]
        torch.testing.assert_close(observed[cid][3], expected, rtol=0, atol=0)


@pytest.mark.parametrize('side', ['donor_states', 'receiver_states'])
@pytest.mark.parametrize('split', ['fit', 'test'])
def test_capture_bytes_bind_dataset_protocol_and_fit_when_applicable(side, split):
    kwargs, _ = _saved_pilot_inputs()
    first, artifact = mbp.run_multimodal_bridge_pilot(**kwargs)
    cid = next(c['case_id'] for c in kwargs['cases'] if c['split'] == split)
    kwargs[side][cid] = kwargs[side][cid].clone()
    kwargs[side][cid][0] += .01
    second, changed = mbp.run_multimodal_bridge_pilot(**kwargs)
    assert first['input_fingerprints'] != second['input_fingerprints']
    assert first['dataset_fingerprint'] != second['dataset_fingerprint']
    assert first['protocol_fingerprint'] != second['protocol_fingerprint']
    if split == 'fit':
        assert artifact.manifest['fit']['fit_hash'] != changed.manifest['fit']['fit_hash']
    else:
        assert artifact.manifest['fit']['fit_hash'] == changed.manifest['fit']['fit_hash']


def test_text_only_review_is_required_and_unchanged_controls_are_labeled():
    kwargs, _ = _saved_pilot_inputs(n_test=512)
    del kwargs['text_only_pilot_reviewed']
    with pytest.raises(TypeError, match='text_only_pilot_reviewed'):
        mbp.run_multimodal_bridge_pilot(**kwargs)
    with pytest.raises(ValueError, match='explicit boolean'):
        mbp.run_multimodal_bridge_pilot(**kwargs, text_only_pilot_reviewed='yes')
    report, _ = mbp.run_multimodal_bridge_pilot(**kwargs, text_only_pilot_reviewed=False)
    assert report['text_only_pilot_reviewed'] is False
    assert report['evidence_gate_decision']['status'] == 'inconclusive'
    assert 'text_only_pilot_not_reviewed' in report['evidence_gate_decision']['issues']
    assert 'scorer determinism only' in report['control_scope']
    assert 'no live no-op, self-transfer or restoration executed' in report['control_scope']
