"""Cross-Model Bridge UI (#31) scorecard view-model, fixture, and serving tests."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parent.parent
BRIDGE_JS = ROOT / "looking_glass" / "app_static" / "app_bridge.js"


def _run_node(script: str, stdin_payload: dict | None = None):
    done = subprocess.run(
        ["node", "-e", script],
        input=None if stdin_payload is None else json.dumps(stdin_payload).encode("utf-8"),
        capture_output=True,
        check=False,
        timeout=15,
    )
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    return json.loads(done.stdout.decode("utf-8"))


def test_bridge_ui_scorecard_fixtures_pass_failed_rank_deficient_and_incomplete():
    script = f"""
    const bridge = require({json.dumps(str(BRIDGE_JS))});
    const out = {{
      empty: bridge.buildBridgeViewModel(null, null),
      pass: bridge.buildBridgeViewModel(bridge.FIXTURES.pass, bridge.FIXTURES.pass.sensitivity),
      failed: bridge.buildBridgeViewModel(bridge.FIXTURES.failed, bridge.FIXTURES.failed.sensitivity),
      rank_deficient: bridge.buildBridgeViewModel(bridge.FIXTURES.rank_deficient, bridge.FIXTURES.rank_deficient.sensitivity),
      incomplete: bridge.buildBridgeViewModel(bridge.FIXTURES.incomplete, null),
      bad_format: bridge.buildBridgeViewModel({{ format: 'unknown-v0', geometry: {{ relative_squared_error: 0.0 }} }}, null),
    }};
    process.stdout.write(JSON.stringify(out));
    """
    res = _run_node(script)

    # Empty state: all 4 scorecards explicitly present in missing state
    assert res["empty"]["gateStatus"] == "missing"
    for card in ("geometry", "transfer", "damage", "sensitivity"):
        assert res["empty"]["cards"][card]["state"] == "missing"

    # Pass state: all 4 scorecards populated + base_fixed lens badge
    assert res["pass"]["gateStatus"] == "pass"
    assert res["pass"]["cards"]["geometry"]["state"] == "present"
    assert res["pass"]["cards"]["transfer"]["state"] == "pass"
    assert res["pass"]["cards"]["damage"]["state"] == "pass"
    assert res["pass"]["cards"]["sensitivity"]["lensBasis"] == "base_fixed"
    assert "does NOT establish causal transfer" in res["pass"]["antiOverclaimNote"]

    # Failed state: strong geometry CANNOT override failed transfer / negative gain / damage breach!
    assert res["failed"]["gateStatus"] == "fail"
    assert res["failed"]["cards"]["geometry"]["relativeSquaredError"] == pytest.approx(0.045)
    assert res["failed"]["cards"]["transfer"]["state"] == "fail"
    assert res["failed"]["cards"]["transfer"]["hasNegativeOutcome"] is True
    assert any(c["mean"] < 0 for c in res["failed"]["cards"]["transfer"]["contrasts"])
    assert res["failed"]["cards"]["damage"]["state"] == "fail"
    assert res["failed"]["cards"]["damage"]["observedBreach"] is True
    assert res["failed"]["cards"]["sensitivity"]["lensBasis"] == "adapted"
    assert res["failed"]["cards"]["sensitivity"]["crossBasis"] is True

    # Rank-deficient state: flagged explicitly, condition number null, cannot pass
    assert res["rank_deficient"]["gateStatus"] == "inconclusive"
    assert res["rank_deficient"]["cards"]["geometry"]["state"] == "rank_deficient"
    assert res["rank_deficient"]["cards"]["geometry"]["rankDeficient"] is True
    assert res["rank_deficient"]["cards"]["geometry"]["numericalRank"] == 0
    assert res["rank_deficient"]["cards"]["geometry"]["conditionNumber"] is None

    # Incomplete state: geometry present, missing behavioral evidence -> inconclusive (never pass!)
    assert res["incomplete"]["gateStatus"] == "inconclusive"
    assert res["incomplete"]["evidenceState"] == "missing"
    assert res["incomplete"]["cards"]["transfer"]["state"] == "missing"
    assert res["incomplete"]["cards"]["damage"]["state"] == "missing"
    assert res["incomplete"]["cards"]["sensitivity"]["state"] == "missing"

    # Unknown format rejected as inconclusive
    assert res["bad_format"]["validFormat"] is False
    assert res["bad_format"]["gateStatus"] == "inconclusive"


def test_bridge_ui_static_assets_and_html_scorecards_served(http_app):
    _, request = http_app
    st_js, body_js, _ = request("GET", "/app_bridge.js", token=False)
    assert st_js == 200 and b"MLGBridge" in body_js
    st_html, body_html, _ = request("GET", "/", token=False)
    html = body_html.decode("utf-8")
    assert st_html == 200
    for marker in (
        'id="bridge-view"',
        'id="bridge-toggle-btn"',
        'id="bridge-card-geometry"',
        'id="bridge-card-transfer"',
        'id="bridge-card-damage"',
        'id="bridge-card-sensitivity"',
        'src="/app_bridge.js"',
    ):
        assert marker in html


def test_bridge_ui_rejects_inconsistent_passing_reports_and_uses_real_gate_fixture():
    from test_transfer_evidence import decision
    res = _run_node(f"""
    const b = require({json.dumps(str(BRIDGE_JS))});
    const good = b.FIXTURES.pass;
    const cases = [{{format:b.EVIDENCE_DECISION_FORMAT,status:'pass'}}];
    for (const state of ['inconclusive', 'mismatched']) {{
      const r = structuredClone(good);
      if (state === 'mismatched') r.behavior.evidence_state = state;
      else r.behavior.status = state;
      cases.push(r);
    }}
    const breach = structuredClone(good);
    breach.behavior.decision.gate.damage.mean = .4;
    cases.push(breach);
    const invalid = structuredClone(good); invalid.format = 'unknown'; cases.push(invalid);
    const falseBound = structuredClone(good);
    falseBound.behavior.decision.gate.intended.effect_minus_baseline.interval[0] = -.2;
    cases.push(falseBound);
    process.stdout.write(JSON.stringify({{gate:good.behavior.decision.gate,
      vm:b.buildBridgeViewModel(good), bad:cases.map(r=>b.buildBridgeViewModel(r))}}));
    """)
    assert res['gate'] == decision()
    assert res['vm']['syntheticFixture'] is True
    assert res['vm']['evidenceState'] == 'present'
    assert res['vm']['gateStatus'] == 'pass'
    for vm in res['bad']:
        assert vm['gateStatus'] != 'pass'
        assert vm['cards']['transfer']['state'] != 'pass'
        assert vm['cards']['damage']['state'] != 'pass'
    assert '#25' in ' '.join(res['vm']['cards']['sensitivity']['warnings'])
