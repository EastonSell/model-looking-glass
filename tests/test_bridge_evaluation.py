import copy
import json
from pathlib import Path
import subprocess

import pytest
import torch

from looking_glass import bridge_evaluation as runner
from looking_glass.bridge_artifact import BridgeArtifact, digest
from looking_glass.bridge_analysis import analyze_bridge, run_saved_analysis
from looking_glass.contrastive_steering import steering_model_fingerprint
from looking_glass.receiver_scoring import tokenizer_fingerprint
from looking_glass.transfer_protocol import register_protocol
from test_bridge_artifact import artifact
from test_transfer_protocol import shared_spec
from test_receiver_scoring import declaration
from conftest import assert_no_hooks


def job(source, target, tokenizer, source_family="gpt2", target_family="qwen3", source_width=32):
    s = shared_spec(2)
    b = artifact(source_width, 32, 2, 1)
    m = copy.deepcopy(b.manifest)
    for ep, model, family in (("source", source, source_family), ("target", target, target_family)):
        m[ep].update(fingerprint=steering_model_fingerprint(model, family), family=family,
                     tokenizer_fingerprint=tokenizer_fingerprint(tokenizer))
    m["fit"]["split_hash"] = digest(s["gate_spec"]["splits"])
    b = BridgeArtifact(m, b.tensors)
    tensors = {k: v.clone() for k, v in b.tensors.items()}
    tensors["left"] = tensors["left"][:, [1, 0]]
    shuffled = BridgeArtifact(m, tensors)
    tensors = {k: v.clone() for k, v in b.tensors.items()}
    tensors["left"] *= -1
    random = BridgeArtifact(m, tensors)
    bridges = dict(effect=b, shuffled_anchor=shuffled, random_subspace=random)
    d = declaration(tokenizer, receiver_fingerprint=m["target"]["fingerprint"], length_normalization="mean")
    cases = [dict(c, source_prompt="hello world", target_prompt="hello", answers=d) for c in s["gate_spec"]["cases"]]
    s["candidate_plans"][0].update(artifact_fingerprint=b.fingerprint, strength=.5)
    base = s["gate_spec"]
    base["dataset_fingerprint"] = runner.case_fingerprint(cases)
    base["scope"].update(source_model_fingerprint=m["source"]["fingerprint"], target_model_fingerprint=m["target"]["fingerprint"],
                         endpoint=runner.endpoint_name(cases), intervention=runner.intervention_name(b, .5))
    base["candidates"][0]["effective_hashes"] = runner.effective_hashes(bridges, .5)
    return bridges, register_protocol(s), cases


def execute(source, target, tokenizer, job_args, **kw):
    return runner.evaluate_bridge(source, target, tokenizer, tokenizer, *job_args, candidate_id="candidate-0", **kw)


def test_rectangular_end_to_end_report_replay_and_saved_analysis(model_factory, tokenizer, tmp_path):
    import transformers as hf
    config = hf.GPT2Config(vocab_size=64, n_positions=64, n_embd=24, n_layer=2, n_head=4,
                          resid_pdrop=0., embd_pdrop=0., attn_pdrop=0.)
    config._attn_implementation = "eager"
    with torch.random.fork_rng():
        torch.manual_seed(78)
        source = hf.GPT2LMHeadModel(config).eval().requires_grad_(False)
    target = model_factory("qwen3")
    args = job(source, target, tokenizer, source_width=24)
    original = [{k: v.clone() for k, v in m.state_dict().items()} for m in (source, target)]
    run = execute(source, target, tokenizer, args)
    r = run.report
    assert r["run_status"] == "complete" and r["result"]["gate"]["status"] == "inconclusive"
    assert r["controls"]["zero_hooks"] and r["controls"]["model_state_unchanged"]
    assert all(r["controls"]["raw_equal"].values())
    assert r["budgets"]["forward_count"] == r["budgets"]["forward_upper_bound"] == 60
    assert r["budgets"]["vram_bytes"] == 0
    assert len(r["replay_index"]) == 28
    assert r["budgets"]["readout_projections"] == 56
    assert r["replay_index"][0]["layer_readouts"][-1]["entropy"] == pytest.approx(r["replay_index"][0]["next_token_entropy"], abs=2e-6)
    b = args[0]["effect"]
    donor = run.replay["c0_donor"]
    baseline = run.replay["c0_baseline_l0"]
    q = b.tensors["target_basis"]
    expected = baseline + .5 * (b.apply(donor[None])[0] - q @ q.T @ baseline)
    assert torch.allclose(run.replay["c0_effect_l0"], expected, atol=1e-7, rtol=1e-6)
    root = run.save(tmp_path / "bundle")
    loaded = runner.EvaluationRun.load(root)
    assert loaded.report == run.report
    assert all(torch.equal(v, loaded.replay[k]) for k, v in run.replay.items())
    b.save(tmp_path / "bridge")
    analysis = run_saved_analysis(dict(artifact_path=str(tmp_path / "bridge"), source_capture_path=str(root / "source.safetensors"),
                target_capture_path=str(root / "target.safetensors"), expected_source=b.manifest["source"], expected_target=b.manifest["target"],
                source_capture_fingerprint=run.source.fingerprint, target_capture_fingerprint=run.target.fingerprint, evaluation=r["evaluation"]))
    assert analysis["behavior"]["decision"] == r["result"]
    field_path = root / "field-000.json"
    assert json.loads(field_path.read_text(encoding="utf-8")) == run.field_replay(args[2][0]["case_id"])
    ui_root = Path(__file__).resolve().parents[1] / "looking_glass" / "app_static"
    script = f"""const field=require({json.dumps(str(ui_root / 'app_field.js'))});
      const bridge=require({json.dumps(str(ui_root / 'app_bridge.js'))});
      const input=JSON.parse(require('fs').readFileSync(0,'utf8'));
      const replay=field.validateDonorReplay(input.field);
      const snap=field.sampleReplayAtDepth(replay,1);
      const card=bridge.buildBridgeViewModel(input.analysis,null);
      process.stdout.write(JSON.stringify({{case:replay.case_id,status:card.gateStatus,drift:snap.diagnostics.no_op_drift}}));"""
    parsed = subprocess.run(["node", "-e", script], input=json.dumps(dict(field=run.field_replay(args[2][0]["case_id"]), analysis=analysis)),
                            text=True, capture_output=True, timeout=15, check=True)
    actual = json.loads(parsed.stdout)
    assert actual == {"case": args[2][0]["case_id"], "status": "inconclusive", "drift": 0}
    for model, state in zip((source, target), original):
        assert_no_hooks(model)
        assert all(torch.equal(v, state[k]) for k, v in model.state_dict().items())
    with pytest.raises(FileExistsError): run.save(root)


@pytest.mark.parametrize("family", ["gpt2", "llama", "qwen2", "qwen3", "qwen2_5_vl"])
def test_all_tiny_receiver_families(model_factory, tokenizer, family):
    source, target = model_factory("gpt2"), model_factory(family)
    run = execute(source, target, tokenizer, job(source, target, tokenizer, target_family=family))
    assert run.report["run_status"] == "complete"
    assert all(run.report["controls"]["raw_equal"].values())


@pytest.mark.parametrize("fail_at", [1, 2, 4, 8, 12, 14])
def test_failure_at_donor_or_each_condition_cleans_hooks_and_serializes(model_factory, tokenizer, tmp_path, monkeypatch, fail_at):
    source, target = model_factory("gpt2"), model_factory("qwen3")
    args = job(source, target, tokenizer)
    n = 0
    for model in (source, target):
        original = model.forward
        def wrapped(*a, _original=original, **kw):
            nonlocal n
            n += 1
            if n == fail_at: raise RuntimeError("synthetic failure including private path not to be serialized")
            return _original(*a, **kw)
        monkeypatch.setattr(model, "forward", wrapped)
    run = execute(source, target, tokenizer, args)
    assert run.report["run_status"] == "failed"
    assert run.report["failure"] == "RuntimeError"
    assert run.report["result"]["gate"]["status"] == "inconclusive"
    assert run.report["evaluation"] is None
    assert "private path" not in str(run.report)
    assert_no_hooks(source)
    assert_no_hooks(target)
    loaded = runner.EvaluationRun.load(run.save(tmp_path / "failed"))
    assert loaded.report == run.report


@pytest.mark.parametrize("defect", ["model", "tokenizer", "artifact", "cases", "effective", "split", "rank", "norm", "budget", "time"])
def test_strict_preflight_rejections(model_factory, tokenizer, defect):
    source, target = model_factory("gpt2"), model_factory("qwen3")
    bridges, p, cases = job(source, target, tokenizer)
    s = copy.deepcopy(p["spec"])
    kw = {}
    if defect == "model":
        with torch.no_grad(): next(target.parameters()).flatten()[0] += 1
    if defect == "tokenizer": tokenizer.add_tokens(["extra"])
    if defect == "artifact": s["candidate_plans"][0]["artifact_fingerprint"] = "f" * 64
    if defect == "cases": cases[0]["source_prompt"] += " test"
    if defect == "effective": s["gate_spec"]["candidates"][0]["effective_hashes"]["effect"] = "f" * 64
    if defect in ("split", "rank", "norm"):
        b = bridges["random_subspace"]
        manifest, tensors = copy.deepcopy(b.manifest), {k: t.clone() for k, t in b.tensors.items()}
        if defect == "split": manifest["fit"]["split_hash"] = "f" * 64
        if defect == "rank":
            manifest["fit"]["numerical_rank"] = 2
            tensors["left"][:, 1] = tensors["target_basis"][:, 1]
        if defect == "norm": tensors["left"] *= 2
        bridges["random_subspace"] = BridgeArtifact(manifest, tensors)
        s["gate_spec"]["candidates"][0]["effective_hashes"] = runner.effective_hashes(bridges, .5)
    if defect == "budget": kw["max_forwards"] = 1
    if defect == "time": kw["max_seconds"] = 61
    with pytest.raises(ValueError): execute(source, target, tokenizer, (bridges, register_protocol(s), cases), **kw)
    assert_no_hooks(source)
    assert_no_hooks(target)


def test_degenerate_nulls_cannot_pass_and_repeated_execution_is_stable(model_factory, tokenizer):
    source, target = model_factory("gpt2"), model_factory("qwen3")
    bridges, p, cases = job(source, target, tokenizer)
    bridges["random_subspace"] = bridges["effect"]
    s = copy.deepcopy(p["spec"])
    s["gate_spec"]["candidates"][0]["effective_hashes"] = runner.effective_hashes(bridges, .5)
    p = register_protocol(s)
    for _ in range(3):
        run = execute(source, target, tokenizer, (bridges, p, cases))
        assert run.report["result"]["gate"]["status"] == "inconclusive"
        assert "identical_effective_interventions" in run.report["result"]["gate"]["issues"]
        field = run.field_replay(cases[0]["case_id"])
        assert field["evidence_link"]["off_target_damage_mean"] is None
        assert field["evidence_link"]["observed_damage_breach"] is None
        assert json.loads(json.dumps(field))["evidence_link"]["observed_damage_breach"] is None
        assert_no_hooks(target)


@pytest.mark.parametrize("damage,expected", [(0., False), (.4, True)])
def test_field_replay_preserves_measured_damage_verdict(model_factory, tokenizer, damage, expected):
    source, target = model_factory("gpt2"), model_factory("qwen3")
    run = execute(source, target, tokenizer, job(source, target, tokenizer))
    data = copy.deepcopy(run.report["evidence"]["payload"])
    for row in data["rows"]:
        if row["case_id"].endswith("off_target"):
            row["conditions"] = dict.fromkeys(runner.gate.CONDITIONS, .9)
            row["conditions"]["effect"] = .9 - damage
    run.report["evidence"] = runner.gate.seal_evidence(data)
    run.report["evaluation"]["evidence"] = run.report["evidence"]
    run.report["result"] = runner.evaluate_protocol(run.report["protocol"], run.report["evidence"])
    run.report["fingerprint"] = runner.gate._hash({k: v for k, v in run.report.items() if k != "fingerprint"})
    link = run.field_replay(run.source.metadata["row_ids"][0])["evidence_link"]
    assert link["off_target_damage_mean"] == pytest.approx(damage)
    assert link["observed_damage_breach"] is expected


def test_cooperative_timeout_and_replay_cap_preserve_failure(model_factory, tokenizer, monkeypatch):
    source, target = model_factory("gpt2"), model_factory("qwen3")
    args = job(source, target, tokenizer)
    monkeypatch.setattr(runner, "MAX_REPLAY_BYTES", 1)
    run = execute(source, target, tokenizer, args)
    assert run.report["run_status"] == "failed" and run.report["failure"] == "ValueError"
    monkeypatch.setattr(runner, "MAX_REPLAY_BYTES", 16 * 1024**2)
    now = [0]
    def tick():
        now[0] += 1
        return now[0]
    monkeypatch.setattr(runner.time, "monotonic", tick)
    run = execute(source, target, tokenizer, args, max_seconds=.5)
    assert run.report["run_status"] == "failed" and run.report["budgets"]["forward_count"] == 0


def test_numerically_identical_effective_null_is_retained_as_degenerate(model_factory, tokenizer):
    source, target = model_factory("gpt2"), model_factory("qwen3")
    bridges, p, cases = job(source, target, tokenizer)
    b = bridges["effect"]
    tensors = {k: t.clone() for k, t in b.tensors.items()}
    tensors["left"][1, 0] += 1e-12
    bridges["random_subspace"] = BridgeArtifact(b.manifest, tensors)
    hashes = runner.effective_hashes(bridges, .5)
    assert hashes["effect"] != hashes["random_subspace"]
    s = copy.deepcopy(p["spec"])
    s["gate_spec"]["candidates"][0]["effective_hashes"] = hashes
    run = execute(source, target, tokenizer, (bridges, register_protocol(s), cases))
    assert run.report["evidence"]["payload"]["null_status"] == "degenerate"
    assert "null_degenerate" in run.report["result"]["gate"]["issues"]


def test_bundle_tamper_detected(model_factory, tokenizer, tmp_path):
    source, target = model_factory("gpt2"), model_factory("qwen3")
    run = execute(source, target, tokenizer, job(source, target, tokenizer))
    run.replay["c0_donor"] = run.replay["c0_donor"].clone()
    run.replay["c0_donor"][0] += 1
    with pytest.raises(ValueError, match="replay"): run.save(tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_explicit_cli_local_safetensors_end_to_end(model_factory, tokenizer, tmp_path, capsys):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    roots = [tmp_path / "source_model", tmp_path / "target_model"]
    for family, root in zip(("gpt2", "qwen3"), roots):
        model_factory(family).save_pretrained(root, safe_serialization=True)
        tokenizer.save_pretrained(root)
    models = [AutoModelForCausalLM.from_pretrained(r, local_files_only=True, trust_remote_code=False,
                 use_safetensors=True, attn_implementation="eager").eval().requires_grad_(False) for r in roots]
    tok = AutoTokenizer.from_pretrained(roots[0], local_files_only=True)
    bridges, protocol, cases = job(*models, tok)
    paths = {k: str(tmp_path / (k + ".safetensors")) for k in bridges}
    for k, b in bridges.items(): b.save(paths[k])
    spec_path = tmp_path / "job.json"
    spec_path.write_text(json.dumps(dict(source_model=str(roots[0]), target_model=str(roots[1]), bridges=paths,
                           protocol=protocol, cases=cases, candidate_id="candidate-0")), encoding="utf-8")
    assert runner.main(["--spec", str(spec_path), "--output", str(tmp_path / "result")]) == 0
    output = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert output["run_status"] == "complete" and output["decision"] == "inconclusive"
    loaded = runner.EvaluationRun.load(tmp_path / "result")
    assert loaded.report["controls"]["zero_hooks"]
