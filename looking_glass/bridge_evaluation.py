"""Explicit bounded CPU Bridge execution and credential-free saved replay bundles.

CLI: python -m looking_glass.bridge_evaluation --help. No application execution route.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import torch

from . import receiver_scoring as scoring
from . import transfer_evidence as gate
from .bridge_artifact import BridgeArtifact, _tensor_hash, digest
from .bridge_analysis import BridgeCapture, CAPTURE_FORMAT
from .contrastive_steering import steering_model_fingerprint
from .jacobian_lens import require, reject_visual_tokens
from .model_ownership import ModelLease
from .qwen_trace import count_forward_hooks, decoder_layout
from .transfer_protocol import compile_gate, evaluate_protocol, validate_protocol, serialize_result

FORMAT = "model-looking-glass-bridge-evaluation-v1"
MAX_STATE_BYTES = 64 * 1024**2
MAX_REPLAY_BYTES = 16 * 1024**2
MAX_REPORT_BYTES = 8 * 1024**2
MAX_FORWARDS = 1024
MAP_NAMES = ("effect", "shuffled_anchor", "random_subspace")


def case_fingerprint(cases):
    """Bind prompts, exact answer declarations, pairing and grouping before execution."""
    return gate._hash(cases)


def endpoint_name(cases):
    return "receiver_score:" + digest([c["answers"]["fingerprint"] for c in cases])


def intervention_name(bridge, strength):
    return "supported_replace:" + digest({"source": bridge.manifest["source"], "target": bridge.manifest["target"], "strength": strength})


def effective_hashes(bridges, strength):
    """Hash effective map/projector bytes, not arbitrary artifact metadata.

    Runner restricts widths to 256, allowing this independent dense degeneracy check.
    """
    result = {}
    for name in MAP_NAMES:
        b = bridges[name].validate()
        require(max(b.manifest[e]["width"] for e in ("source", "target")) <= 256, "runner width exceeds 256")
        w = b.manifest["scale"] * b.tensors["left"].double() @ b.tensors["right"].double().T * strength
        q = b.tensors["target_basis"].double()
        projector = (q @ q.T) * strength
        w[w == 0] = 0  # Canonical signed zero.
        projector[projector == 0] = 0
        result[name] = digest({"map": _tensor_hash(w), "projector": _tensor_hash(projector),
                               "source": b.manifest["source"], "target": b.manifest["target"]})
    return result


def _module(model, endpoint):
    layout = decoder_layout(model, endpoint["family"])
    require(endpoint["width"] == layout.hidden_size and endpoint["layer"] < len(layout.blocks)
            and endpoint["token_policy"] == "last", "runner requires compatible last-prefix-token endpoint")
    return dict(model.named_modules())[layout.path(endpoint["layer"], endpoint["site"])], layout


def _tensor(output):
    value = output[0] if isinstance(output, tuple) else output
    require(torch.is_tensor(value) and value.ndim == 3 and value.shape[0] == 1, "unexpected decoder activation")
    return value


def _replace(output, value):
    return (value,) + output[1:] if isinstance(output, tuple) else value


def _state_bytes(model):
    state = list(model.parameters()) + list(model.buffers())
    require(state and all(t.device.type == "cpu" for t in state), "runner is CPU-only; no implicit GPU placement")
    size = sum(t.numel() * t.element_size() for t in state)
    require(size <= MAX_STATE_BYTES and not any(m.training for m in model.modules())
            and not any(p.requires_grad for p in model.parameters()), "requires frozen eval model within state cap")
    require(count_forward_hooks(model) == 0, "runner requires hook-free materialized model state")
    return size


@dataclass
class EvaluationRun:
    report: dict
    replay: dict
    source: BridgeCapture | None
    target: BridgeCapture | None

    def validate(self):
        r = self.report
        fields = {"format", "run_status", "failure", "result", "artifact_fingerprint", "source_capture_fingerprint", "target_capture_fingerprint",
                  "evaluation", "protocol", "evidence", "replay_index", "replay_hashes", "controls", "budgets", "scope", "fingerprint", "endpoints", "strength"}
        require(type(r) is dict and set(r) == fields and r.get("format") == FORMAT
                and r.get("fingerprint") == gate._hash({k: v for k, v in r.items() if k != "fingerprint"}), "evaluation report fingerprint mismatch")
        require(r["run_status"] in ("complete", "failed") and gate._hex(r["artifact_fingerprint"])
                and (r["failure"] is None if r["run_status"] == "complete" else gate._text(r["failure"], 128)), "invalid evaluation status")
        require(type(self.replay) is dict and len(self.replay) <= 2048
                and all(type(k) is str and torch.is_tensor(v) and v.device.type == "cpu" and v.dtype == torch.float64
                        and v.ndim == 1 and v.numel() <= 256 and bool(torch.isfinite(v).all()) for k, v in self.replay.items())
                and sum(v.numel() * v.element_size() for v in self.replay.values()) <= MAX_REPLAY_BYTES, "invalid replay schema/budget")
        require(r["replay_hashes"] == {k: _tensor_hash(v) for k, v in sorted(self.replay.items())}, "replay fingerprint mismatch")
        serialize_result(r["result"])
        require(r["result"] == evaluate_protocol(r["protocol"], r["evidence"])
                and r["evidence"]["payload"]["run_status"] == r["run_status"], "evaluation decision/evidence mismatch")
        if self.source is not None and self.target is not None:
            require(r["run_status"] == "complete" and r["evaluation"] == dict(artifact_fingerprint=r["artifact_fingerprint"],
                    source_capture_fingerprint=self.source.fingerprint, target_capture_fingerprint=self.target.fingerprint,
                    protocol=r["protocol"], evidence=r["evidence"]), "evaluation link mismatch")
        else:
            require(r["run_status"] == "failed" and self.source is self.target is None and r["evaluation"] is None, "invalid failed evaluation captures")
        for name, obj in (("source", self.source), ("target", self.target)):
            require((obj.fingerprint if obj else None) == r[name + "_capture_fingerprint"], "evaluation capture mismatch")
            if obj: obj.validate(obj.fingerprint)
        return self

    def field_replay(self, case_id):
        """Direct #33 JSON view of saved logit-lens readouts; no model access."""
        self.validate()
        require(self.report["run_status"] == "complete", "failed runs do not have complete Field replays")
        tracks = {}
        aliases = {"baseline": "baseline", "no_op": "no_op", "shuffled_anchor": "shuffled_anchor", "random_subspace": "random_subspace", "effect": "bridged_edit"}
        selected = {p["condition"]: p for p in self.report["replay_index"] if p["case_id"] == case_id}
        require(set(aliases) <= set(selected), "missing replay case/conditions")
        baseline = selected["baseline"]["layer_readouts"]
        for condition, alias in aliases.items():
            tracks[alias] = [dict(layer_index=i, top=p["top"], entropy=p["entropy"], target_answer_prob=p["preferred_first_token_mass"],
                                  effect_size=p["preferred_first_token_mass"] - baseline[i]["preferred_first_token_mass"])
                             for i, p in enumerate(selected[condition]["layer_readouts"])]
        endpoint = self.report["endpoints"]["target"]
        decision = self.report["result"]["gate"]
        damage = decision["damage"] or {}
        payload = {"format": "model-looking-glass-donor-replay-v1", "run_fingerprint": self.report["fingerprint"],
                   "case_id": case_id, "receiver": dict(model_fingerprint=endpoint["fingerprint"], family=endpoint["family"],
                                                        site=endpoint["site"], layer=endpoint["layer"], scale=self.report["strength"]),
                   "operational_endpoint": "Logit-lens preferred first-token mass (descriptive proxy). Separate behavioral gate: " + decision["scope"]["endpoint"],
                   "measurement": "final_norm_plus_lm_head_on_intermediate_block; first-token proxy, not sequence success or per-layer causal effect",
                   "vocabulary_size": selected["baseline"]["scores"]["vocab_size"], "layers": list(range(len(baseline))), "replays": tracks,
                   "evidence_link": dict(gate_status=decision["status"], evidence_fingerprint=decision["evidence_fingerprint"],
                                         off_target_damage_mean=damage.get("mean"), off_target_damage_budget=decision["thresholds"]["max_damage"],
                                         observed_damage_breach=damage.get("observed_breach"), display_text=decision["display_text"]),
                   "live_gpu_injection": False}
        payload["fingerprint"] = gate._hash(payload)
        return payload

    def save(self, root):
        from safetensors.torch import save
        self.validate()
        raw = gate._json(self.report).encode()
        replay = save(self.replay, metadata={"format": FORMAT, "report_fingerprint": self.report["fingerprint"]})
        require(len(raw) <= MAX_REPORT_BYTES and len(replay) <= MAX_REPLAY_BYTES, "evaluation disk budget exceeded")
        root = Path(root)
        root.mkdir(exist_ok=False)
        # New directory only; no existing artifact is overwritten.
        (root / "report.json").write_bytes(raw)
        (root / "replay.safetensors").write_bytes(replay)
        if self.source: self.source.save(root / "source.safetensors")
        if self.target: self.target.save(root / "target.safetensors")
        if self.source:
            for i, case_id in enumerate(self.source.metadata["row_ids"]):
                (root / f"field-{i:03d}.json").write_text(gate._json(self.field_replay(case_id)), encoding="utf-8")
        return root

    @classmethod
    def load(cls, root):
        from safetensors.torch import load
        root = Path(root)
        def read(name, cap):
            with (root / name).open("rb") as stream: raw = stream.read(cap + 1)
            require(len(raw) <= cap, "evaluation file exceeds cap")
            return raw
        report = json.loads(read("report.json", MAX_REPORT_BYTES))
        replay = load(read("replay.safetensors", MAX_REPLAY_BYTES))
        captures = [None if report[k + "_capture_fingerprint"] is None else BridgeCapture.load(root / (k + ".safetensors"), expected_fingerprint=report[k + "_capture_fingerprint"]) for k in ("source", "target")]
        return cls(report, replay, *captures).validate()


@torch.inference_mode()
def evaluate_bridge(source_model, target_model, source_tokenizer, target_tokenizer,
                    bridges, protocol, cases, *, candidate_id, max_seconds=30., max_forwards=MAX_FORWARDS):
    """Opt-in fixed, supplied-map intervention. No fitting, generation or downloads.

    Replaces only the receiver's declared supported component at the final prompt
    position. This is a behavioral endpoint, not a decoder-independent truth score.
    """
    require(type(bridges) is dict and set(bridges) == set(MAP_NAMES), "supply effect and both independently fitted null bridges")
    require(type(max_seconds) in (int, float) and math.isfinite(max_seconds) and 0 < max_seconds <= 60
            and type(max_forwards) is int and 1 <= max_forwards <= MAX_FORWARDS, "invalid execution budget")
    shared = validate_protocol(protocol)
    compiled = compile_gate(shared)
    spec = compiled["spec"]
    plan = next((p for p in shared["spec"]["candidate_plans"] if p["candidate_id"] == candidate_id), None)
    candidate = next((p for p in spec["candidates"] if p["candidate_id"] == candidate_id), None)
    require(plan is not None and candidate is not None, "unregistered candidate")
    effect = bridges["effect"].validate()
    require(plan["artifact_fingerprint"] == effect.fingerprint, "stale candidate artifact")
    src, tgt = effect.manifest["source"], effect.manifest["target"]
    for b in bridges.values():
        b.validate(expected_source=src, expected_target=tgt)
        require(b.manifest["fit"]["split_hash"] == digest(spec["splits"]), "bridge fit/split binding mismatch")
    hashes = effective_hashes(bridges, plan["strength"])
    require(hashes == candidate["effective_hashes"], "stale effective intervention hashes")
    require(spec["scope"]["source_model_fingerprint"] == src["fingerprint"]
            and spec["scope"]["target_model_fingerprint"] == tgt["fingerprint"], "protocol/model binding mismatch")
    require(type(cases) is list and 2 <= len(cases) <= 32, "runner case cap exceeded")
    for case in cases:
        require(type(case) is dict and set(case) == {"case_id", "group_id", "kind", "source_prompt", "target_prompt", "answers"}, "invalid execution case")
    require([{k: c[k] for k in ("case_id", "group_id", "kind")} for c in cases] == spec["cases"], "execution cases must exactly match predeclared order/pairing")
    require(case_fingerprint(cases) == spec["dataset_fingerprint"] and endpoint_name(cases) == spec["scope"]["endpoint"]
            and intervention_name(effect, plan["strength"]) == spec["scope"]["intervention"], "execution dataset/endpoint/intervention binding mismatch")
    state_bytes = _state_bytes(source_model) + _state_bytes(target_model)
    source_module, sl = _module(source_model, src)
    target_module, tl = _module(target_model, tgt)
    require(len(sl.blocks) <= 8 and len(tl.blocks) <= 8 and max(sl.vocab_size, tl.vocab_size) <= 4096, "runner depth/vocabulary budget exceeded")
    require(scoring.tokenizer_fingerprint(source_tokenizer) == src["tokenizer_fingerprint"]
            and scoring.tokenizer_fingerprint(target_tokenizer) == tgt["tokenizer_fingerprint"], "stale runtime tokenizer")
    prepared = []
    upper = 0
    for c in cases:
        require(gate._text(c["source_prompt"], 8192), "invalid source prompt")
        ids = source_tokenizer.encode(c["source_prompt"], add_special_tokens=False)
        require(type(ids) is list and 1 <= len(ids) <= min(scoring.MAX_TOKENS, sl.max_positions)
                and all(type(i) is int and 0 <= i < sl.vocab_size for i in ids), "invalid bounded donor tokens")
        answer_spec = scoring.validate_answers(c["answers"])
        require(answer_spec["spec"]["receiver_fingerprint"] == tgt["fingerprint"], "stale scoring receiver")
        p = scoring.prepare_answers(target_tokenizer, c["target_prompt"], c["answers"])
        for seq in p["sequences"]:
            require(len(seq["input_ids"]) <= tl.max_positions and max(seq["input_ids"]) < tl.vocab_size, "receiver context/vocabulary bound exceeded")
        reject_visual_tokens(source_model, src["family"], torch.tensor(ids))
        for seq in p["sequences"]: reject_visual_tokens(target_model, tgt["family"], torch.tensor(seq["input_ids"]))
        upper += 1 + len(gate.CONDITIONS) * len(p["sequences"])
        prepared.append((ids, p))
    require(upper <= max_forwards, "forward count exceeds predeclared budget")
    # Verify matched rank/Frobenius norm independently of artifact metadata.
    norms, operators = {}, {}
    for name, b in bridges.items():
        matrix = b.manifest["scale"] * b.tensors["left"].double() @ b.tensors["right"].double().T
        norms[name] = float(matrix.norm())
        q = b.tensors["target_basis"].double()
        operators[name] = torch.cat((matrix * plan["strength"], (q @ q.T) * plan["strength"]), dim=1)
        require(all(b.manifest["fit"][k] == effect.manifest["fit"][k] for k in ("numerical_rank", "fit_rank")), "null rank mismatch")
    require(all(abs(n - norms["effect"]) <= 1e-6 * max(norms["effect"], 1e-12) for n in norms.values()), "null norm mismatch")
    distinct_operators = all(float((operators[a] - operators[b]).norm()) > 1e-10 * max(float(operators[a].norm()), float(operators[b].norm()), 1e-12)
                             for i, a in enumerate(MAP_NAMES) for b in MAP_NAMES[i + 1:])
    replay, replay_index, rows, source_rows, target_rows = {}, [], [], [], []
    controls = dict.fromkeys(gate.CONTROLS, True)
    forward_count = 0
    projection_count = 0
    started = time.monotonic()
    run_status, failure = "complete", None
    def budget():
        require(time.monotonic() - started <= max_seconds, "runtime budget exhausted")
        require(forward_count < max_forwards, "forward budget exhausted")
    def forward(model, ids):
        nonlocal forward_count
        budget()
        forward_count += 1
        logits = model(input_ids=torch.tensor([ids]), attention_mask=torch.ones(1, len(ids), dtype=torch.int64), use_cache=False, return_dict=True).logits[0]
        require(time.monotonic() - started <= max_seconds, "runtime budget exhausted")
        return logits
    def store(key, value):
        clean = value.detach().double().clone().contiguous()
        require(bool(torch.isfinite(clean).all()), "nonfinite replay")
        require(sum(t.numel() * t.element_size() for t in replay.values()) + clean.numel() * 8 <= MAX_REPLAY_BYTES - 65536, "replay byte budget exhausted")
        replay[key] = clean
    def capture_hook(bucket, position):
        def hook(module, args, output): bucket.append(_tensor(output)[0, position].detach().double().clone())
        return hook
    with ExitStack() as leases:
        for model in dict.fromkeys((source_model, target_model)):
            lease = ModelLease(model)
            leases.callback(lease.release)
            lease.acquire()
        before_source = steering_model_fingerprint(source_model, src["family"])
        before_target = steering_model_fingerprint(target_model, tgt["family"])
        require(before_source == src["fingerprint"] and before_target == tgt["fingerprint"], "stale runtime model fingerprint")
        try:
            for ci, (case, (donor_ids, p)) in enumerate(zip(cases, prepared)):
                donor = []
                handle = source_module.register_forward_hook(capture_hook(donor, len(donor_ids) - 1))
                try: forward(source_model, donor_ids)
                finally: handle.remove()
                require(len(donor) == 1, "donor site invocation mismatch")
                source_rows.append(donor[0])
                store(f"c{ci}_donor", donor[0])
                condition_scores, raw_baseline = {}, []
                receiver_position = p["sequences"][0]["answer_start"] - 1
                baseline_site = []
                preferred_tokens = {seq["input_ids"][seq["answer_start"]] for seq in p["sequences"]
                                    if seq["answer_id"] in case["answers"]["spec"]["preferred_ids"]}
                for condition in gate.CONDITIONS:
                    answer_call = 0
                    traces = []
                    raw = []
                    def callback(ids):
                        nonlocal answer_call
                        handles = []
                        try:
                            if condition not in ("baseline", "restoration"):
                                def edit(module, args, output):
                                    value = _tensor(output)
                                    h = value[0, receiver_position]
                                    if condition in ("no_op", "self_swap"):
                                        delta = h - h if condition == "self_swap" else torch.zeros_like(h)
                                    else:
                                        b = bridges[condition]
                                        q = b.tensors["target_basis"].double()
                                        desired = b.apply(donor[0][None])[0]
                                        delta = (desired - q @ (q.T @ h.double())) * plan["strength"]
                                    changed = value.clone()
                                    changed[0, receiver_position] = h + delta.to(h.dtype)
                                    return _replace(output, changed)
                                handles.append(target_module.register_forward_hook(edit))
                            if answer_call == 0:
                                for layer, block in enumerate(tl.blocks):
                                    handles.append(block.register_forward_hook(capture_hook(traces, receiver_position)))
                                if condition == "baseline": handles.append(target_module.register_forward_hook(capture_hook(baseline_site, receiver_position)))
                            logits = forward(target_model, ids)
                            raw.append(logits.detach().clone())
                            answer_call += 1
                            return logits
                        finally:
                            for h in reversed(handles): h.remove()
                    scores = scoring.score_answers(callback, p, case["answers"], receiver_fingerprint=tgt["fingerprint"])
                    condition_scores[condition] = scores["score"]
                    if condition == "baseline": raw_baseline = raw
                    elif condition in gate.CONTROLS:
                        controls[condition] &= len(raw) == len(raw_baseline) and all(torch.equal(x, y) for x, y in zip(raw, raw_baseline))
                    for layer, vector in enumerate(traces): store(f"c{ci}_{condition}_l{layer}", vector)
                    layer_readouts = []
                    for vector in traces:
                        h = vector.to(tl.lm_head.weight.dtype).reshape(1, 1, -1)
                        values = tl.lm_head(tl.final_norm(h))[0, 0].double()
                        require(bool(torch.isfinite(values).all()), "nonfinite layer readout")
                        lp = values.log_softmax(-1)
                        probs = lp.exp()
                        tp, ti = probs.topk(min(8, len(probs)))
                        layer_readouts.append({"entropy": float(-(probs * lp).sum()),
                            "preferred_first_token_mass": min(1., max(0., math.fsum(float(probs[t]) for t in preferred_tokens))),
                            "top": [{"token_id": int(i), "text": target_tokenizer.decode([int(i)]), "probability": float(v)} for i, v in zip(ti, tp)]})
                        projection_count += 1
                        require(time.monotonic() - started <= max_seconds, "runtime budget exhausted")
                    prompt_logp = raw[0][receiver_position].double().log_softmax(-1)
                    prompt_probs = prompt_logp.exp()
                    top_probs, top_ids = prompt_probs.topk(min(8, len(prompt_probs)))
                    replay_index.append({"case_id": case["case_id"], "condition": condition, "position": receiver_position,
                                         "layers": [f"c{ci}_{condition}_l{layer}" for layer in range(len(traces))],
                                         "scores": scores, "layer_readouts": layer_readouts, "next_token_entropy": float(-(prompt_probs * prompt_logp).sum()),
                                         "next_token_top": [{"token_id": int(i), "probability": float(v)} for i, v in zip(top_ids, top_probs)]})
                require(len(baseline_site) == 1, "receiver site invocation mismatch")
                target_rows.append(baseline_site[0])
                rows.append({"case_id": case["case_id"], "conditions": condition_scores})
        except Exception as exc:
            run_status, failure = "failed", type(exc).__name__
        finally:
            clean = count_forward_hooks(source_model) == count_forward_hooks(target_model) == 0
            unchanged = steering_model_fingerprint(source_model, src["family"]) == before_source and steering_model_fingerprint(target_model, tgt["family"]) == before_target
            if not clean or not unchanged:
                run_status, failure = "failed", "hook_or_model_invariant_failed"
                controls = dict.fromkeys(gate.CONTROLS, False)
    binding = {k: spec["scope"][k] for k in ("source_model_fingerprint", "target_model_fingerprint", "endpoint")}
    binding.update(dataset_fingerprint=spec["dataset_fingerprint"], effective_hashes=hashes)
    null_status = "valid" if distinct_operators and len(set(hashes.values())) == 3 and norms["effect"] > 1e-12 and plan["strength"] != 0 else "degenerate"
    evidence = gate.seal_evidence(dict(protocol_fingerprint=compiled["fingerprint"], candidate_id=candidate_id, binding=binding,
                                    run_status=run_status, null_status=null_status, control_checks=controls, rows=rows))
    result = evaluate_protocol(shared, evidence)
    source_capture = target_capture = None
    if run_status == "complete":
        def capture(endpoint, values):
            return BridgeCapture(dict(format=CAPTURE_FORMAT, endpoint=endpoint, dataset_fingerprint=spec["dataset_fingerprint"],
                                      row_ids=[c["case_id"] for c in cases], group_ids=[c["group_id"] for c in cases],
                                      weights=[1. / sum(x["group_id"] == c["group_id"] for x in cases) for c in cases]), torch.stack(values))
        source_capture, target_capture = capture(src, source_rows), capture(tgt, target_rows)
    link = None if source_capture is None else dict(artifact_fingerprint=effect.fingerprint,
                source_capture_fingerprint=source_capture.fingerprint, target_capture_fingerprint=target_capture.fingerprint,
                protocol=shared, evidence=evidence)
    report = {"format": FORMAT, "run_status": run_status, "failure": failure, "result": result,
              "endpoints": {"source": src, "target": tgt}, "strength": plan["strength"],
              "artifact_fingerprint": effect.fingerprint, "source_capture_fingerprint": source_capture.fingerprint if source_capture else None,
              "target_capture_fingerprint": target_capture.fingerprint if target_capture else None,
              "evaluation": link, "protocol": shared, "evidence": evidence, "replay_index": replay_index,
              "replay_hashes": {k: _tensor_hash(v) for k, v in sorted(replay.items())},
              "controls": {"zero_hooks": clean, "model_state_unchanged": unchanged, "raw_equal": controls, "null_norms": norms},
              "budgets": {"device": "cpu", "vram_bytes": 0, "state_bytes": state_bytes, "forward_count": forward_count,
                          "forward_upper_bound": upper, "max_forwards": max_forwards, "max_seconds": max_seconds,
                          "replay_bytes": sum(t.numel() * t.element_size() for t in replay.values()), "readout_projections": projection_count},
              "scope": "Explicit CPU text-only supported-component replacement at last prompt token. Supplied null construction provenance is consistency-checked, not independently attested."}
    report["fingerprint"] = gate._hash(report)
    return EvaluationRun(report, replay, source_capture, target_capture).validate()


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Explicit CPU-only Bridge evaluation from local safetensors models; no downloads")
    parser.add_argument("--spec", required=True, type=Path, help="JSON with local source/target model directories, effect/shuffled/random artifact paths, protocol, cases, candidate_id")
    parser.add_argument("--output", required=True, type=Path, help="New bundle directory")
    args = parser.parse_args(argv)
    require(not args.output.exists(), "output bundle already exists")
    with args.spec.open("rb") as stream: raw = stream.read(MAX_REPORT_BYTES + 1)
    require(len(raw) <= MAX_REPORT_BYTES, "job specification exceeds cap")
    job = json.loads(raw)
    require(type(job) is dict and set(job) == {"source_model", "target_model", "bridges", "protocol", "cases", "candidate_id"}, "invalid CLI job fields")
    bridges = {k: BridgeArtifact.load(v) for k, v in job["bridges"].items()}
    from transformers import AutoModelForCausalLM, AutoTokenizer
    models, tokenizers = [], []
    for key in ("source_model", "target_model"):
        root = Path(job[key]).resolve(strict=True)
        require(root.is_dir() and sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) <= MAX_STATE_BYTES, "local model directory exceeds CPU runner cap")
        tokenizers.append(AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False))
        models.append(AutoModelForCausalLM.from_pretrained(root, local_files_only=True, trust_remote_code=False, use_safetensors=True, attn_implementation="eager").eval().requires_grad_(False))
    run = evaluate_bridge(*models, *tokenizers, bridges, job["protocol"], job["cases"], candidate_id=job["candidate_id"])
    run.save(args.output)
    print(json.dumps({"run_status": run.report["run_status"], "decision": run.report["result"]["gate"]["status"], "fingerprint": run.report["fingerprint"]}))
    return 0 if run.report["run_status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
