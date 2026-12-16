"""Field View donor-key replay & testable Dark-Memory visualization tests (#33)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parent.parent
FIELD_JS = ROOT / "looking_glass" / "app_static" / "app_field.js"


def _run_node(script: str):
    done = subprocess.run(["node", "-e", script], capture_output=True, check=False, timeout=15)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    return json.loads(done.stdout.decode("utf-8"))


def test_donor_key_replay_controls_adverse_outcomes_and_entropy_false_positive():
    script = f"""
    const field = require({json.dumps(str(FIELD_JS))});
    const passSnap = field.sampleReplayAtDepth(field.DONOR_REPLAY_FIXTURES.exploratory_pass, 1.5);
    const failSnap = field.sampleReplayAtDepth(field.DONOR_REPLAY_FIXTURES.entropy_drop_false_positive, 2.0);
    let gpuRejected = false;
    try {{
      field.validateDonorReplay({{ ...field.DONOR_REPLAY_FIXTURES.exploratory_pass, live_gpu_injection: true }});
    }} catch (e) {{
      gpuRejected = /live GPU injection/i.test(e.message);
    }}
    let missingNullRejected = false;
    try {{
      const broken = JSON.parse(JSON.stringify(field.DONOR_REPLAY_FIXTURES.exploratory_pass));
      delete broken.replays.shuffled_anchor;
      field.validateDonorReplay(broken);
    }} catch (e) {{
      missingNullRejected = /shuffled_anchor/i.test(e.message);
    }}
    process.stdout.write(JSON.stringify({{ passSnap, failSnap, gpuRejected, missingNullRejected }}));
    """
    res = _run_node(script)

    # All 5 required tracks (baseline, no-op, shuffled, random, bridged) present at scrubbed depth
    pass_snap = res["passSnap"]
    assert set(pass_snap["tracks"].keys()) == {"baseline", "no_op", "shuffled_anchor", "random_subspace", "bridged_edit"}
    assert pass_snap["receiver"]["family"] == "qwen3"
    assert pass_snap["receiver"]["site"] == "block"
    assert pass_snap["receiver"]["scale"] == 1.0
    assert len(pass_snap["run_fingerprint"]) == 64
    assert pass_snap["diagnostics"]["no_op_drift"] == pytest.approx(0.0)
    assert pass_snap["diagnostics"]["adverse_outcome"] is False
    assert pass_snap["diagnostics"]["entropy_fell_without_transfer"] is False
    assert "Dark Memory" in pass_snap["disclaimer"]
    assert "NOT evidence" in pass_snap["disclaimer"]

    # Falling entropy false positive: entropy drops sharply, yet adverse outcome + damage breach preserved!
    fail_snap = res["failSnap"]
    assert fail_snap["diagnostics"]["delta_entropy"] < -1.0
    assert fail_snap["diagnostics"]["delta_answer_prob"] < 0
    assert fail_snap["tracks"]["bridged_edit"]["effect_size"] < 0
    assert fail_snap["diagnostics"]["adverse_outcome"] is True
    assert fail_snap["diagnostics"]["entropy_fell_without_transfer"] is True
    assert fail_snap["evidence_link"]["gate_status"] == "fail"
    assert fail_snap["evidence_link"]["observed_damage_breach"] is True

    # Safety guards: live GPU injection prohibited, missing null control rejected
    assert res["gpuRejected"] is True
    assert res["missingNullRejected"] is True


def test_field_donor_replay_html_served_without_live_gpu_trigger(http_app):
    _, request = http_app
    st_js, body_js, _ = request("GET", "/app_field.js", token=False)
    assert st_js == 200 and b"sampleReplayAtDepth" in body_js
    st_html, body_html, _ = request("GET", "/", token=False)
    html = body_html.decode("utf-8")
    assert st_html == 200
    assert 'id="field-donor-replay"' in html
    assert 'id="field-replay-tbody"' in html


def test_replay_unknown_damage_computed_breach_noop_drift_and_measurement():
    res = _run_node(f"""
    const f = require({json.dumps(str(FIELD_JS))});
    const r = structuredClone(f.DONOR_REPLAY_FIXTURES.exploratory_pass);
    delete r.evidence_link.observed_damage_breach;
    delete r.evidence_link.off_target_damage_mean;
    const unknown = f.sampleReplayAtDepth(r, 0);
    r.evidence_link.off_target_damage_mean = .4;
    r.measurement = 'First-token proxy only, not answer success';
    r.replays.no_op[0].target_answer_prob = .99;
    const breach = f.sampleReplayAtDepth(r, 0);
    process.stdout.write(JSON.stringify({{unknown, breach}}));
    """)
    assert res['unknown']['diagnostics']['damage_state'] == 'unknown'
    assert res['breach']['diagnostics']['damage_state'] == 'fail'
    assert res['breach']['diagnostics']['adverse_outcome'] is True
    assert res['breach']['diagnostics']['no_op_drift_warning'] is True
    assert res['breach']['measurement'] == 'First-token proxy only, not answer success'


@pytest.mark.parametrize('metric', ['target_answer_prob', 'entropy', 'effect_size', 'top'])
def test_noop_drift_in_earlier_layer_is_named_at_every_scrub_depth(metric):
    res = _run_node(f"""
    const f = require({json.dumps(str(FIELD_JS))});
    const r = structuredClone(f.DONOR_REPLAY_FIXTURES.exploratory_pass);
    const clean = f.sampleReplayAtDepth(r, NaN);
    const pt = r.replays.no_op[0];
    const metric = {json.dumps(metric)};
    if (metric === 'top') pt.top = [{{text:'drift',probability:.7}}];
    else pt[metric] += .001;
    const snapshots = [NaN, 2, 1.5, 0].map(d => f.sampleReplayAtDepth(r, d));
    process.stdout.write(JSON.stringify({{clean,snapshots,layer:r.layers[0]}}));
    """)
    assert res['clean']['diagnostics']['no_op_drift_warning'] is False
    assert res['snapshots'][0]['diagnostics']['no_op_drift'] == 0  # Last layer is clean.
    for snap in res['snapshots']:
        assert snap['diagnostics']['no_op_drift_warning'] is True
        assert snap['diagnostics']['no_op_drift_layers'] == [res['layer']]
