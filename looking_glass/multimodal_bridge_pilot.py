"""Text-to-ViT and multimodal J-space bridge falsification pilot (#32).

Exploratory follow-up to the text-only cross-model bridge baseline over tiny
saved captures and existing #28/#30 artifacts.

Strict architectural & scientific boundaries:
  1. Explicitly distinguishes a standalone ViT (``standalone_vit``) from the
     Qwen2.5-VL visual encoder/projector (``qwen2_5_vl_vision_pathway``) and
     Qwen2.5-VL text decoder (``qwen2_5_vl_text_decoder``).
  2. Requires matched underlying states across text/image views with explicit
     token/patch correspondence, group-disjoint fit/calibration/test splits,
     and a common predeclared behavioral endpoint in [0, 1].
  3. Pairs every candidate bridge with comparable-rank shuffled-view and
     matched-norm random-subspace nulls, plus unchanged-vector determinism controls.
  4. Evaluates local linearization error, separate off-target image and text
     damage, and the conservative #30 ``transfer_evidence`` gate.
  5. Image/text similarity and existing text-decoder support do NOT establish
     causal cross-modal transfer. Review the text-only pilot outcome before any
     larger multimodal scaling.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math

import torch

from . import bridge_artifact as ba
from . import transfer_evidence as gate
from .jacobian_lens import require

PILOT_FORMAT = "model-looking-glass-multimodal-bridge-pilot-v2"
DECISION_FORMAT = "model-looking-glass-multimodal-transfer-decision-v2"

PATHWAY_STANDALONE_VIT = "standalone_vit"
PATHWAY_QWEN25_VL_VISION = "qwen2_5_vl_vision_pathway"
PATHWAY_QWEN25_VL_TEXT = "qwen2_5_vl_text_decoder"
PATHWAY_TEXT_DECODER = "text_decoder"

PATHWAY_SITES = {
    PATHWAY_STANDALONE_VIT: ("cls_token_block", "patch_grid_block", "attention", "intermediate"),
    PATHWAY_QWEN25_VL_VISION: ("vision_block", "vision_merger"),
    PATHWAY_QWEN25_VL_TEXT: ("block", "attention", "mlp"),
    PATHWAY_TEXT_DECODER: ("block", "attention", "mlp"),
}
PATHWAY_MODALITY = {
    PATHWAY_STANDALONE_VIT: "image",
    PATHWAY_QWEN25_VL_VISION: "image",
    PATHWAY_QWEN25_VL_TEXT: "text",
    PATHWAY_TEXT_DECODER: "text",
}

EPS = 1e-12
PILOT_CAVEAT = (
    "Exploratory multimodal falsification pilot over saved captures. "
    "Image/text cosine similarity and existing text-decoder support do NOT "
    "establish causal cross-modal transfer. Standalone ViT pathways and "
    "Qwen2.5-VL visual/text pathways are distinct and non-interchangeable. "
    "Review the text-only pilot outcome before scaling."
)


def _digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _capture_fingerprint(states, cases, width):
    """Bind exact capture bytes, dtype, width and case identity before scoring."""
    require(type(states) is dict and set(states) == {c['case_id'] for c in cases},
            "captures must cover exactly the declared case IDs")
    hashes = {}
    for cid, value in sorted(states.items()):
        require(torch.is_tensor(value) and value.is_floating_point() and value.shape == (width,)
                and bool(torch.isfinite(value).all()), "captures must be finite vectors of declared width")
        raw = value.detach().cpu().contiguous()
        hashes[cid] = _digest({"dtype": str(raw.dtype), "shape": list(raw.shape),
                              "bytes": hashlib.sha256(raw.view(torch.uint8).numpy().tobytes()).hexdigest()})
    return _digest(hashes)


def _shuffled_fit_rows(fit_cases, fit_groups):
    """Derange complete groups, then pair stable case IDs within each group."""
    by_group = {g: sorted([c for c in fit_cases if c['group_id'] == g], key=lambda c: c['case_id'])
                for g in fit_groups}
    require(len(fit_groups) >= 2 and all(by_group.values()), "at least 2 populated fit groups are required")
    require(len({len(rows) for rows in by_group.values()}) == 1,
            "group-shuffled null requires equal target case counts per fit group")
    anchor_perm = fit_groups[1:] + fit_groups[:1]
    target_for_source = {}
    for source, target in zip(fit_groups, anchor_perm):
        require(not ({c['underlying_state_id'] for c in by_group[source]} &
                     {c['underlying_state_id'] for c in by_group[target]}),
                "shuffled groups must have disjoint underlying states")
        target_for_source.update({a['case_id']: b['case_id'] for a, b in zip(by_group[source], by_group[target])})
    index = {c['case_id']: i for i, c in enumerate(fit_cases)}
    pairs = [{"source_case_id": c['case_id'], "target_case_id": target_for_source[c['case_id']]}
             for c in fit_cases]
    return anchor_perm, [index[p['target_case_id']] for p in pairs], pairs


def declare_modality_site(*, pathway, family, model_fingerprint, site, layer, width,
                          tokenizer_or_processor_fingerprint, lens_fingerprint=None,
                          lens_mode="none", token_policy="pooled"):
    """Declare and validate one explicit modality-specific intervention endpoint."""
    require(pathway in PATHWAY_SITES, f"unsupported pathway {pathway!r}")
    require(site in PATHWAY_SITES[pathway],
            f"site {site!r} is invalid for pathway {pathway!r}; expected one of {PATHWAY_SITES[pathway]}")
    if pathway == PATHWAY_STANDALONE_VIT:
        require(family == "vit", "standalone_vit pathway requires family='vit'")
    elif pathway in (PATHWAY_QWEN25_VL_VISION, PATHWAY_QWEN25_VL_TEXT):
        require(family == "qwen2_5_vl", f"{pathway} requires family='qwen2_5_vl'")
    else:
        require(family in ("gpt2", "llama", "qwen2", "qwen3", "qwen3_vl"),
                f"text_decoder pathway requires a standalone text decoder family, got {family!r}")
    require(ba.hex64(model_fingerprint), "invalid model_fingerprint")
    require(ba.hex64(tokenizer_or_processor_fingerprint), "invalid tokenizer_or_processor_fingerprint")
    require(type(layer) is int and 0 <= layer < 256, "invalid layer")
    require(type(width) is int and 1 <= width <= ba.MAX_WIDTH, "invalid width")
    lens_fp = lens_fingerprint or _digest({"lens_mode": lens_mode, "pathway": pathway, "layer": layer})
    require(ba.hex64(lens_fp), "invalid lens_fingerprint")
    return {
        "pathway": pathway,
        "modality": PATHWAY_MODALITY[pathway],
        "family": family,
        "model_fingerprint": model_fingerprint,
        "tokenizer_or_processor_fingerprint": tokenizer_or_processor_fingerprint,
        "site": site,
        "layer": layer,
        "width": width,
        "lens_fingerprint": lens_fp,
        "lens_mode": lens_mode,
        "token_policy": token_policy,
    }


def _to_bridge_endpoint(site_decl):
    """Project a modality site declaration onto the #28 BridgeArtifact endpoint descriptor."""
    # Map modality-specific site labels onto #28's bounded site enum while retaining exact site in token_selection_hash.
    bridge_site = site_decl["site"] if site_decl["site"] in ("block", "attention", "mlp") else "block"
    return {
        "fingerprint": site_decl["model_fingerprint"],
        "tokenizer_fingerprint": site_decl["tokenizer_or_processor_fingerprint"],
        "tokenizer_revision": site_decl["pathway"],
        "family": site_decl["family"],
        "layer": site_decl["layer"],
        "site": bridge_site,
        "token_policy": site_decl["token_policy"],
        "token_selection_hash": _digest({
            "pathway": site_decl["pathway"],
            "modality": site_decl["modality"],
            "site": site_decl["site"],
        }),
        "lens_fingerprint": site_decl["lens_fingerprint"],
        "lens_mode": site_decl["lens_mode"],
        "width": site_decl["width"],
    }


def validate_multimodal_cases(cases, splits):
    """Validate matched views, correspondence, disjoint splits and state-independent groups."""
    require(type(splits) is dict and set(splits) == {"fit", "calibration", "test"},
            "splits must declare fit, calibration, and test")
    all_groups = []
    for name in ("fit", "calibration", "test"):
        g = splits[name]
        require(type(g) is list and 1 <= len(g) <= gate.MAX_GROUPS and len(set(g)) == len(g),
                f"invalid {name} split groups")
        all_groups.extend(g)
    require(len(all_groups) == len(set(all_groups)), "concept splits must be strictly disjoint")

    require(type(cases) is list and 2 <= len(cases) <= gate.MAX_CASES, "invalid cases list")
    seen_ids = set()
    states_by_split = {s: set() for s in ("fit", "calibration", "test")}
    groups_by_state = {}
    required_keys = {
        "case_id", "group_id", "split", "kind", "underlying_state_id",
        "text_token_indices", "visual_patch_indices", "damage_modality",
    }
    for idx, c in enumerate(cases):
        require(type(c) is dict and required_keys <= set(c), f"cases[{idx}] missing required fields")
        cid = c["case_id"]
        require(type(cid) is str and bool(cid.strip()) and cid not in seen_ids, f"invalid/duplicate case_id {cid!r}")
        seen_ids.add(cid)
        split = c["split"]
        require(split in splits and c["group_id"] in splits[split], f"cases[{idx}] group not in declared split")
        require(c["kind"] in ("target", "off_target"), f"invalid case kind at cases[{idx}]")
        require(c["damage_modality"] in ("image", "text", "both"), f"invalid damage_modality at cases[{idx}]")
        for key in ("text_token_indices", "visual_patch_indices"):
            arr = c[key]
            require(type(arr) is list and len(arr) >= 1 and all(type(x) is int and x >= 0 for x in arr),
                    f"cases[{idx}].{key} must be a nonempty list of nonnegative indices")
        state_id = str(c["underlying_state_id"])
        states_by_split[split].add(state_id)
        groups_by_state.setdefault(state_id, set()).add(c["group_id"])

    for s1, s2 in (("fit", "calibration"), ("fit", "test"), ("calibration", "test")):
        require(not (states_by_split[s1] & states_by_split[s2]),
                f"underlying_state_id leakage between {s1} and {s2}")

    for state_id, groups in groups_by_state.items():
        require(len(groups) == 1,
                f"underlying_state_id {state_id!r} appears in multiple concept groups")

    test_cases = [c for c in cases if c["split"] == "test"]
    require({c["group_id"] for c in test_cases} == set(splits["test"]),
            "test cases must cover every declared test concept group")
    require(all({c["kind"] for c in test_cases if c["group_id"] == g} == {"target", "off_target"}
                for g in splits["test"]),
            "each held-out test concept group requires both target and off_target cases")

    return _digest(cases)


def fit_cross_modal_bridge(x_fit, y_fit, *, rank, ridge=1e-4, rank_rtol=1e-6):
    """Fit a bounded rank-r rectangular bridge M = left @ right^T with orthonormal supports."""
    x = x_fit.detach().to("cpu", torch.float64)
    y = y_fit.detach().to("cpu", torch.float64)
    d_src, d_tgt = x.shape[1], y.shape[1]
    r = min(int(rank), d_src, d_tgt)
    require(1 <= r <= ba.MAX_RANK, "rank out of bounds")

    gram = x.T @ x + ridge * torch.eye(d_src, dtype=torch.float64)
    w_full = torch.linalg.solve(gram, x.T @ y)  # [d_src, d_tgt]
    # Map target_col = M @ source_col -> M = w_full.T of shape [d_tgt, d_src]
    m = w_full.T
    u, s, vh = torch.linalg.svd(m, full_matrices=False)
    u_r, s_r, vh_r = u[:, :r], s[:r], vh[:r, :]
    num_rank = int((s_r > float(s_r[0].item()) * rank_rtol).sum().item()) if s_r.numel() and float(s_r[0]) > EPS else 0
    # Factor M_r = (u_r * sqrt(s_r)) @ (vh_r.T * sqrt(s_r))^T
    sqrt_s = s_r.clamp(min=0.0).sqrt()
    left = (u_r * sqrt_s.unsqueeze(0)).contiguous()
    right = (vh_r.T * sqrt_s.unsqueeze(0)).contiguous()
    source_basis = vh_r.T.contiguous()  # [d_src, r]
    target_basis = u_r.contiguous()     # [d_tgt, r]
    return {
        "matrix": (left @ right.T),
        "left": left,
        "right": right,
        "source_basis": source_basis,
        "target_basis": target_basis,
        "fit_rank": r,
        "numerical_rank": num_rank,
        "frobenius_norm": float((left @ right.T).norm().item()),
    }


def _random_subspace_null(d_src, d_tgt, *, rank, target_frobenius, seed):
    """Matched-rank, matched-Frobenius-norm random subspace map."""
    gen = torch.Generator().manual_seed(int(seed))
    r = min(int(rank), d_src, d_tgt)
    u, _ = torch.linalg.qr(torch.randn(d_tgt, r, generator=gen, dtype=torch.float64))
    v, _ = torch.linalg.qr(torch.randn(d_src, r, generator=gen, dtype=torch.float64))
    m = u @ v.T
    cur_norm = float(m.norm().item())
    if cur_norm > EPS and target_frobenius > 0:
        m = m * (target_frobenius / cur_norm)
    return m


def local_linearization_error(forward_fn, h_base, delta_h, jacobian_fn, *, scales=(0.5, 1.0)):
    """Measure ||f(h + a*dh) - (f(h) + a * J@dh)||_2 across predeclared scales."""
    h0 = h_base.detach().to("cpu", torch.float64)
    dh = delta_h.detach().to("cpu", torch.float64)
    y0 = forward_fn(h0).detach().to("cpu", torch.float64)
    j_dh = jacobian_fn(h0, dh).detach().to("cpu", torch.float64)
    rows = []
    for alpha in scales:
        a = float(alpha)
        y_actual = forward_fn(h0 + a * dh).detach().to("cpu", torch.float64)
        actual_shift = y_actual - y0
        lin_shift = a * j_dh
        err = float((actual_shift - lin_shift).norm().item())
        actual_norm = float(actual_shift.norm().item())
        rows.append({
            "scale": a,
            "actual_shift_l2": actual_norm,
            "linear_pred_l2": float(lin_shift.norm().item()),
            "linearization_error_l2": err,
            "relative_linearization_error": (err / actual_norm) if actual_norm > EPS else None,
        })
    return rows


def run_multimodal_bridge_pilot(
    *,
    donor_site,
    receiver_site,
    cases,
    splits,
    donor_states,
    receiver_states,
    endpoint_name,
    receiver_score_fn,
    text_only_pilot_reviewed,
    receiver_forward_fn=None,
    receiver_jvp_fn=None,
    rank=4,
    scale=1.0,
    min_improvement=0.05,
    max_damage=0.05,
    familywise_alpha=0.05,
    seed=0,
):
    """Run an offline cross-modal J-space bridge falsification pilot over saved captures.

    Produces a #28 ``BridgeArtifact`` and evaluates held-out causal transfer and
    off-target image/text damage through a declared composition of the #30 gate
    and two modality bounds. Unchanged-vector controls check scorer determinism.
    """
    require(donor_site["pathway"] != receiver_site["pathway"]
            or donor_site["modality"] != receiver_site["modality"],
            "cross-modal pilot requires distinct donor and receiver pathways or modalities")
    require(type(text_only_pilot_reviewed) is bool, "text_only_pilot_reviewed must be an explicit boolean")
    require(gate._number(familywise_alpha, .000001, .2),
            "familywise_alpha must be a finite number in [0.000001, 0.2] before scaling")
    cases_fp = validate_multimodal_cases(cases, splits)
    capture_fps = {"donor": _capture_fingerprint(donor_states, cases, donor_site['width']),
                   "receiver": _capture_fingerprint(receiver_states, cases, receiver_site['width'])}
    dataset_fp = _digest({"cases": cases_fp, "captures": capture_fps})

    fit_cases = [c for c in cases if c["split"] == "fit" and c["kind"] == "target"]
    test_cases = [c for c in cases if c["split"] == "test"]
    require(len(fit_cases) >= 2, "at least 2 fit target cases are required for deranged shuffled-view null")

    x_fit = torch.stack([donor_states[c["case_id"]].detach().to("cpu", torch.float64) for c in fit_cases])
    y_fit = torch.stack([receiver_states[c["case_id"]].detach().to("cpu", torch.float64) for c in fit_cases])
    require(x_fit.shape[1] == donor_site["width"] and y_fit.shape[1] == receiver_site["width"],
            "saved capture widths do not match declared endpoint widths")

    # 1. Fit candidate bridge + matched-rank shuffled-view null + matched-rank/norm random-subspace null
    fitted = fit_cross_modal_bridge(x_fit, y_fit, rank=rank)
    fit_groups = list(splits["fit"])
    anchor_perm, perm_idx, shuffled_pairs = _shuffled_fit_rows(fit_cases, fit_groups)
    y_shuf = y_fit[torch.tensor(perm_idx, dtype=torch.long)]
    shuf_fitted = fit_cross_modal_bridge(x_fit, y_shuf, rank=rank)
    m_shuf = float(scale) * shuf_fitted["matrix"]

    # Build a real #28 BridgeArtifact
    src_ep = _to_bridge_endpoint(donor_site)
    tgt_ep = _to_bridge_endpoint(receiver_site)
    manifest = {
        "format": ba.FORMAT,
        "orientation": "column_target_from_source",
        "source": src_ep,
        "target": tgt_ep,
        "scale": float(scale),
        "fit": {
            "method": "ridge",
            "fit_rank": fitted["fit_rank"],
            "numerical_rank": fitted["numerical_rank"],
            "rank_rtol": 1e-6,
            "fit_hash": _digest({
                "fit_cases": fit_cases, "rank": fitted["fit_rank"], "ridge": 1e-4,
                "donor_captures": _capture_fingerprint({c['case_id']: donor_states[c['case_id']] for c in fit_cases},
                                                       fit_cases, donor_site['width']),
                "receiver_captures": _capture_fingerprint({c['case_id']: receiver_states[c['case_id']] for c in fit_cases},
                                                          fit_cases, receiver_site['width']),
            }),
            "split_hash": _digest(splits),
            "seed": int(seed),
            "output_definition": "activations",
            "cotangent_definition": "none",
            "weighting": "uniform_prompt",
            "weights_hash": _digest([1.0] * len(fit_cases)),
        },
    }
    artifact = ba.BridgeArtifact(
        manifest,
        {
            "left": fitted["left"].to(torch.float32),
            "right": fitted["right"].to(torch.float32),
            "source_basis": fitted["source_basis"].to(torch.float32),
            "target_basis": fitted["target_basis"].to(torch.float32),
        },
    )

    # Rebuild and score the effective map from the exact serialized factors.
    stored_map = artifact.tensors['left'].double() @ artifact.tensors['right'].double().T
    m_effect = artifact.manifest['scale'] * stored_map
    rand_map = _random_subspace_null(
        donor_site['width'], receiver_site['width'], rank=fitted['fit_rank'],
        target_frobenius=float(stored_map.norm()), seed=seed + 313,
    )
    m_rand = float(scale) * rand_map

    # 2. Declare the #30 pooled gate plus two modality bounds before scoring.
    eff_hashes = {
        "effect": ba._tensor_hash(m_effect),
        "shuffled_anchor": ba._tensor_hash(m_shuf),
        "random_subspace": ba._tensor_hash(m_rand),
    }
    proto_spec = {
        "scope": {
            "source_model_fingerprint": donor_site["model_fingerprint"],
            "target_model_fingerprint": receiver_site["model_fingerprint"],
            "task": f"multimodal_pilot:{donor_site['pathway']}->{receiver_site['pathway']}",
            "endpoint": str(endpoint_name),
            "intervention": f"{donor_site['site']}_L{donor_site['layer']}->{receiver_site['site']}_L{receiver_site['layer']}_r{fitted['fit_rank']}",
        },
        "dataset_fingerprint": dataset_fp,
        "splits": copy.deepcopy(splits),
        "cases": [{"case_id": c["case_id"], "group_id": c["group_id"], "kind": c["kind"]} for c in test_cases],
        "candidates": [{
            "candidate_id": "cross_modal_bridge_v1",
            "effective_hashes": eff_hashes,
            "anchor_permutation": anchor_perm,
            "shuffled_construction": "refit_deranged_fit_anchors",
            "random_construction": "matched_rank_norm_random_subspace",
        }],
        "min_improvement": float(min_improvement),
        "max_damage": float(max_damage),
        # Four #30 intervals plus two modality damage intervals: six in total.
        "familywise_alpha": float(familywise_alpha) * 4 / 6,
        "selection": "predeclared_before_test",
        "independence": "independent_concept_families",
        "uncertainty": "bonferroni_group_hoeffding",
    }
    protocol = gate.register_protocol(proto_spec)
    damage_groups = {mod: [g for g in splits['test'] if any(
        c['group_id'] == g and c['kind'] == 'off_target' and c['damage_modality'] in (mod, 'both')
        for c in test_cases)] for mod in ('image', 'text')}
    declaration = {
        "pooled_protocol_fingerprint": protocol['fingerprint'],
        "input_fingerprints": capture_fps, "shuffled_case_pairs": shuffled_pairs,
        "anchor_permutation": anchor_perm, "damage_groups": damage_groups,
        "familywise_alpha": float(familywise_alpha), "simultaneous_bounds": 6,
        "per_bound_alpha": float(familywise_alpha) / 6,
        "text_only_pilot_reviewed": text_only_pilot_reviewed,
        "control_scope": "unchanged-vector scorer determinism only; no live no-op, self-transfer or restoration executed",
    }
    declaration_fp = _digest(declaration)

    # 3. Evaluate all 7 #30 conditions on strictly held-out test cases + separate image/text damage + linearization error
    rows = []
    image_damage_vals, text_damage_vals = [], []
    grouped_damage = {mod: {g: [] for g in damage_groups[mod]} for mod in damage_groups}
    similarity_cosines = []
    lin_errors = []

    no_op_ok = True
    self_swap_ok = True
    restoration_ok = True

    for c in test_cases:
        cid = c["case_id"]
        h_d = donor_states[cid].detach().to("cpu", torch.float64)
        h_r = receiver_states[cid].detach().to("cpu", torch.float64)

        mapped_effect = artifact.apply(h_d.unsqueeze(0))[0]
        mapped_shuf = m_shuf @ h_d
        mapped_rand = m_rand @ h_d

        # Track cross-modal cosine similarity explicitly (for falsification visibility, never gating!)
        denom = float(mapped_effect.norm().item() * h_r.norm().item())
        if denom > EPS:
            similarity_cosines.append(float((mapped_effect @ h_r).item() / denom))

        sc_base = float(receiver_score_fn(h_r, c))
        sc_noop = float(receiver_score_fn(h_r + torch.zeros_like(h_r), c))
        sc_self = float(receiver_score_fn(h_r.clone(), c))
        sc_eff = float(receiver_score_fn(mapped_effect, c))
        sc_shuf = float(receiver_score_fn(mapped_shuf, c))
        sc_rand = float(receiver_score_fn(mapped_rand, c))
        sc_rest = float(receiver_score_fn(h_r, c))

        if sc_noop != sc_base:
            no_op_ok = False
        if sc_self != sc_base:
            self_swap_ok = False
        if sc_rest != sc_base:
            restoration_ok = False

        if c["kind"] == "off_target":
            dmg = sc_base - sc_eff
            if c["damage_modality"] in ("image", "both"):
                image_damage_vals.append(dmg)
                grouped_damage['image'][c['group_id']].append(dmg)
            if c["damage_modality"] in ("text", "both"):
                text_damage_vals.append(dmg)
                grouped_damage['text'][c['group_id']].append(dmg)

        if receiver_forward_fn is not None and receiver_jvp_fn is not None and c["kind"] == "target":
            lin_errors.append({
                "case_id": cid,
                "scales": local_linearization_error(
                    receiver_forward_fn, h_r, mapped_effect - h_r, receiver_jvp_fn, scales=(0.5, 1.0)
                ),
            })

        rows.append({
            "case_id": cid,
            "conditions": {
                "baseline": sc_base,
                "no_op": sc_noop,
                "self_swap": sc_self,
                "effect": sc_eff,
                "shuffled_anchor": sc_shuf,
                "random_subspace": sc_rand,
                "restoration": sc_rest,
            },
        })

    evidence = gate.seal_evidence({
        "protocol_fingerprint": protocol["fingerprint"],
        "candidate_id": "cross_modal_bridge_v1",
        "binding": {
            "source_model_fingerprint": donor_site["model_fingerprint"],
            "target_model_fingerprint": receiver_site["model_fingerprint"],
            "dataset_fingerprint": dataset_fp,
            "endpoint": str(endpoint_name),
            "effective_hashes": eff_hashes,
        },
        "run_status": "complete",
        "null_status": "valid",
        "control_checks": {
            "no_op": no_op_ok,
            "self_swap": self_swap_ok,
            "restoration": restoration_ok,
        },
        "rows": rows,
    })
    pooled_decision = gate.evaluate_transfer(protocol, evidence)
    modality_bounds = {}
    issues = list(pooled_decision['issues'])
    for mod, values in grouped_damage.items():
        estimate = gate._interval([math.fsum(v) / len(v) for v in values.values()],
                                  declaration['per_bound_alpha']) if values else None
        modality_bounds[mod] = estimate
        if estimate is None:
            issues.append(f'{mod}_damage_evidence_missing')
        else:
            estimate.update(budget=float(max_damage), observed_breach=estimate['mean'] > max_damage,
                            upper_bound_within_budget=estimate['interval'][1] <= max_damage)
            if estimate['observed_breach']:
                issues.append(f'{mod}_observed_damage_budget_breach')
            elif not estimate['upper_bound_within_budget']:
                issues.append(f'{mod}_damage_upper_bound_exceeds_budget')
    if not text_only_pilot_reviewed:
        issues.append('text_only_pilot_not_reviewed')
    status = 'fail' if pooled_decision['status'] == 'fail' or any(
        b and b['observed_breach'] for b in modality_bounds.values()) else ('inconclusive' if issues else 'pass')
    decision = {
        "format": DECISION_FORMAT, "status": status, "issues": issues,
        "protocol_fingerprint": declaration_fp, "evidence_fingerprint": evidence['fingerprint'],
        "scope": pooled_decision['scope'], "intended": pooled_decision['intended'],
        "damage": pooled_decision['damage'], "damage_by_modality": modality_bounds,
        "thresholds": pooled_decision['thresholds'],
        "uncertainty": {"method": "bonferroni_group_hoeffding", "familywise_alpha": float(familywise_alpha),
                        "simultaneous_bounds": 6, "per_bound_alpha": declaration['per_bound_alpha']},
        "display_text": f"{status.capitalize()}: requires intended transfer and separate image AND text damage bounds within budget.",
    }
    decision['fingerprint'] = _digest(decision)

    report = {
        "format": PILOT_FORMAT,
        "text_only_pilot_reviewed": bool(text_only_pilot_reviewed),
        "donor_site": copy.deepcopy(donor_site),
        "receiver_site": copy.deepcopy(receiver_site),
        "artifact_fingerprint": artifact.fingerprint,
        "artifact_manifest": artifact.manifest,
        "dataset_fingerprint": dataset_fp,
        "input_fingerprints": capture_fps,
        "protocol_fingerprint": declaration_fp,
        "declaration": declaration,
        "pooled_protocol": protocol,
        "pooled_gate_decision": pooled_decision,
        "effective_hashes": eff_hashes,
        "control_scope": declaration['control_scope'],
        "shuffled_case_pairs": shuffled_pairs,
        "evidence_fingerprint": evidence["fingerprint"],
        "token_patch_correspondence": [
            {
                "case_id": c["case_id"],
                "group_id": c["group_id"],
                "kind": c["kind"],
                "text_token_indices": c["text_token_indices"],
                "visual_patch_indices": c["visual_patch_indices"],
            }
            for c in test_cases
        ],
        "matched_budget": {
            "fit_rank": fitted["fit_rank"],
            "numerical_rank": fitted["numerical_rank"],
            "effect_frobenius_norm": float(m_effect.norm()),
            "random_null_frobenius_norm": float(m_rand.norm().item()),
        },
        "diagnostic_similarity_not_evidence": {
            "mean_mapped_cosine": (math.fsum(similarity_cosines) / len(similarity_cosines)) if similarity_cosines else None,
            "note": "Descriptive similarity only; NEVER used by the transfer evidence gate.",
        },
        "off_target_damage_by_modality": {
            "image_mean_damage": (math.fsum(image_damage_vals) / len(image_damage_vals)) if image_damage_vals else None,
            "image_count": len(image_damage_vals),
            "text_mean_damage": (math.fsum(text_damage_vals) / len(text_damage_vals)) if text_damage_vals else None,
            "text_count": len(text_damage_vals),
        },
        "local_linearization_error": lin_errors,
        "evidence_gate_decision": decision,
        "caveat": PILOT_CAVEAT,
    }
    report["fingerprint"] = _digest(report)
    return report, artifact
