"""Deterministic synthetic multi-prompt batch observatory CPU-CI tests (#41)."""
from __future__ import annotations

import csv
import io
import json
import random
import subprocess
from pathlib import Path
import numpy as np
import pytest
import torch

from conftest import assert_no_hooks
from looking_glass import batch_observatory as bo


def test_unequal_groups_ci_resamples_same_pooled_median_estimator():
    clusters = [[0.] * 20] + [[1.]] * 9
    entries = [(str(g), v) for g, cluster in enumerate(clusters) for v in cluster]
    actual = bo.summarize_values(entries, bootstrap_resamples=500, seed=7)
    rng = random.Random(7)
    expected = [np.median([v for _ in clusters for v in clusters[rng.randrange(10)]]) for _ in range(500)]
    assert actual['median'] == 0.
    assert [actual['ci_low'], actual['ci_high']] == pytest.approx(np.quantile(expected, [.025, .975]))
    assert actual['ci_low'] == 0.  # Review reproducer formerly reported [1, 1].
    assert actual['estimand'] == 'pooled_prompt_median'


def test_batch_ui_separates_pairs_sites_and_displays_group_rows():
    script = Path(__file__).resolve().parents[1] / 'looking_glass/app_static/app_distill.js'
    done = subprocess.run(['node', '-e', f'''
      require({json.dumps(str(script))});
      const ui = globalThis.MLGDistill;
      const metrics = {{alignment_cosine:{{median:.5}}}};
      const geometry = [];
      for (const layer of [1,0]) for (const site of ['block','mlp']) for (const [teacher,student] of [[0,1],[1,0]])
        geometry.push({{layer,site,teacher,student,metrics}});
      const rows = ui.batchRows({{triad:{{geometry}},diff_lens:{{by_group:{{valence_subtle:[{{layer:0,metrics}}]}}}}}});
      process.stdout.write(JSON.stringify({{rows,series:ui.batchSeries(rows,'triad','alignment_cosine')}}));
    '''], capture_output=True, text=True, check=True, timeout=15)
    out = json.loads(done.stdout)
    assert any(r.get('group') == 'valence_subtle' for r in out['rows'])
    assert len(out['series']) == 4
    for series in out['series']:
        assert [p['layer'] for p in series['points']] == [0, 1]
        assert len({p['tag'] for p in series['points']}) == 1


def test_batch_ui_rejects_40_prompts_at_default_cap_without_sending_a_subset():
    script = Path(__file__).resolve().parents[1] / 'looking_glass/app_static/app_distill.js'
    done = subprocess.run(['node', '-e', f'''
      require({json.dumps(str(script))});
      const nodes = {{
        'batch-prompts': {{value: Array.from({{length:40}}, (_,i)=>`group|prompt ${{i}}`).join('\u005cn')}},
        'batch-max-prompts': {{value:'16'}},
        'batch-run-btn': {{addEventListener: (event, fn) => {{ globalThis.runBatch = fn; }}}},
      }};
      globalThis.document = {{
        getElementById: id => nodes[id] || null,
        querySelectorAll: () => [{{value:'diff_lens'}}],
      }};
      const banners = [], requests = [];
      globalThis.MLGDistill.create({{
        helpers: {{setBanner: (...args)=>banners.push(args)}},
        getState: ()=>({{adaptersState:{{adapters:[]}}}}),
        readCondition: ()=>({{kind:'base'}}),
        runExclusive: async (label, fn)=>fn(),
        api: async (route, body)=>{{requests.push(body); return {{}};}},
      }});
      (async ()=>{{
        await runBatch();
        const rejectedRequests = requests.length;
        const rejection = banners.at(-1);
        nodes['batch-max-prompts'].value = '40';
        await runBatch();
        process.stdout.write(JSON.stringify({{rejectedRequests,rejection,requests}}));
      }})();
    '''], capture_output=True, text=True, check=True, timeout=15)
    out = json.loads(done.stdout)
    assert out['rejectedRequests'] == 0
    assert '40 prompts' in out['rejection'][1] and 'cap of 16' in out['rejection'][1]
    assert out['rejection'][2] is True
    assert len(out['requests']) == 1
    assert len(out['requests'][0]['prompts']) == 40
    assert out['requests'][0]['prompts'][-1]['prompt'] == 'prompt 39'


def _setup_runtime_with_adapters(tmp_path, model_factory, tokenizer, lora_factory, state):
    source = model_factory("qwen3")
    ckpt = tmp_path / "qwen3_ckpt"
    source.save_pretrained(ckpt, safe_serialization=True)
    tokenizer.save_pretrained(ckpt)
    state.runtime.load(str(ckpt), device="cpu")
    q0 = state.runtime.model.model.layers[0].self_attn.q_proj
    q1 = state.runtime.model.model.layers[1].self_attn.q_proj
    root_a, _, _ = lora_factory(name="lora_a", module="model.layers.0.self_attn.q_proj", in_features=q0.in_features, out_features=q0.out_features)
    root_b, _, _ = lora_factory(name="lora_b", module="model.layers.1.self_attn.q_proj", in_features=q1.in_features, out_features=q1.out_features)
    state.runtime.load_adapter(str(root_a), adapter_id="a1")
    state.runtime.load_adapter(str(root_b), adapter_id="a2")
    return state


def test_summarize_values_exact_quantiles_null_exclusion_and_group_bootstrap():
    # Nulls and nonfinites must NEVER be coerced to 0!
    entries = [
        ("g1", 10.0),
        ("g1", None),
        ("g2", 20.0),
        ("g2", float("nan")),
        ("g3", 40.0),
        ("g4", 80.0),
    ]
    res1 = bo.summarize_values(entries, bootstrap_resamples=300, confidence_level=0.95, seed=42)
    res2 = bo.summarize_values(entries, bootstrap_resamples=300, confidence_level=0.95, seed=42)
    assert res1 == res2  # deterministic seed

    vals = np.array([10.0, 20.0, 40.0, 80.0], dtype=np.float64)
    assert res1["total_count"] == 6
    assert res1["valid_count"] == 4
    assert res1["null_count"] == 2
    assert res1["valid_group_count"] == 4
    assert res1["median"] == pytest.approx(float(np.quantile(vals, 0.50)), rel=0, abs=1e-12)
    assert res1["q25"] == pytest.approx(float(np.quantile(vals, 0.25)), rel=0, abs=1e-12)
    assert res1["q75"] == pytest.approx(float(np.quantile(vals, 0.75)), rel=0, abs=1e-12)
    assert res1["iqr"] == pytest.approx(float(np.quantile(vals, 0.75) - np.quantile(vals, 0.25)), rel=0, abs=1e-12)
    assert res1["mean"] == pytest.approx(float(np.mean(vals)), rel=0, abs=1e-12)
    assert res1["ci_low"] is not None and res1["ci_high"] is not None
    assert 10.0 <= res1["ci_low"] <= res1["median"] <= res1["ci_high"] <= 80.0

    # All-null series returns None statistics, NEVER 0
    all_null = bo.summarize_values([("g1", None), ("g2", None)], bootstrap_resamples=100, seed=1)
    assert all_null["total_count"] == 2
    assert all_null["valid_count"] == 0
    assert all_null["null_count"] == 2
    assert all_null["median"] is None
    assert all_null["iqr"] is None
    assert all_null["ci_low"] is None and all_null["ci_high"] is None

    # Single valid group leaves CI explicitly null with explanation
    one_grp = bo.summarize_values([("g1", 1.0), ("g1", 3.0)], bootstrap_resamples=100, seed=1)
    assert one_grp["valid_group_count"] == 1
    assert one_grp["median"] == pytest.approx(2.0)
    assert one_grp["ci_low"] is None and "2 valid groups" in one_grp["ci_note"]


def test_batch_observatory_diff_lens_triad_sweep_hooks_weights_and_csv(
    tmp_path, http_app, model_factory, tokenizer, lora_factory
):
    state, request = http_app
    _setup_runtime_with_adapters(tmp_path, model_factory, tokenizer, lora_factory, state)

    before_base = {k: v.clone() for k, v in state.runtime.model.state_dict().items()}
    before_a1 = state.runtime.adapters.live_weights_hash("a1")
    before_a2 = state.runtime.adapters.live_weights_hash("a2")

    # Save a prior single-prompt comparison to verify batch preserves it untouched
    sentinel_cmp = {"compare_id": "sentinel-prior"}
    state.comparison = sentinel_cmp

    payload = {
        "label": "Synthetic Conlang & Valence Batch",
        "prompts": [
            {"id": "c1", "group_id": "valence_subtle", "prompt": "hello world"},
            {"id": "c2", "group_id": "valence_subtle", "prompt": "hello test"},
            {"id": "c3", "group_id": "valence_strong", "prompt": "world test"},
            {"id": "c4", "group_id": "valence_strong", "prompt": "test hello world"},
        ],
        "analyses": ["diff_lens", "triad", "sweep"],
        "condition_a": {"kind": "base"},
        "condition_b": {"kind": "adapter", "adapter_id": "a1", "scale": 1.0},
        "anchor": {"kind": "base"},
        "conditions": [
            {"kind": "adapter", "adapter_id": "a1", "scale": 1.0},
            {"kind": "adapter", "adapter_id": "a2", "scale": 1.0},
        ],
        "layers": [0, 1],
        "sites": ["block"],
        "target_condition": "b",
        "bootstrap_resamples": 100,
        "seed": 7,
    }
    status, body, _ = request("POST", "/api/compare/batch", payload)
    assert status == 200, body.decode("utf-8", "replace")
    report = json.loads(body)

    assert report["schema_version"] == bo.SCHEMA_VERSION
    assert report["execution"]["completed_prompts"] == 4
    assert report["execution"]["distinct_groups"] == 2
    assert report["execution"]["groups"] == ["valence_strong", "valence_subtle"]
    assert report["execution"]["hooks_verified_zero"] is True
    assert state.comparison is sentinel_cmp  # single-prompt comparison untouched!
    assert_no_hooks(state.runtime.model)
    for k, v in state.runtime.model.state_dict().items():
        torch.testing.assert_close(v, before_base[k], rtol=0, atol=0)
    assert state.runtime.adapters.live_weights_hash("a1") == before_a1
    assert state.runtime.adapters.live_weights_hash("a2") == before_a2

    # Diff Lens curves + per-group breakdown
    assert len(report["diff_lens"]["layers"]) == 2
    assert set(report["diff_lens"]["by_group"]) == {"valence_subtle", "valence_strong"}
    js_l1 = report["diff_lens"]["layers"][1]["metrics"]["js_divergence"]
    assert js_l1["valid_count"] == 4 and js_l1["null_count"] == 0
    assert js_l1["median"] >= 0.0 and js_l1["ci_low"] is not None

    # Triad geometry
    assert len(report["triad"]["geometry"]) >= 2

    # Sweep restoration
    assert len(report["sweep"]["points"]) == 2

    # CSV export parses cleanly and preserves headers
    rows = list(csv.DictReader(io.StringIO(report["csv"])))
    assert len(rows) > 0
    assert {"diff_lens", "triad", "sweep"}.issubset({r["analysis"] for r in rows})


def test_batch_observatory_null_denominators_and_caps(
    tmp_path, http_app, model_factory, tokenizer, lora_factory
):
    state, request = http_app
    _setup_runtime_with_adapters(tmp_path, model_factory, tokenizer, lora_factory, state)

    # Identical conditions (base vs base) => zero baseline divergence => sweep restoration is null, NOT 0!
    status, body, _ = request("POST", "/api/compare/batch", {
        "prompts": ["hello world", "world test"],
        "analyses": ["sweep", "triad"],
        "condition_a": {"kind": "base"},
        "condition_b": {"kind": "base"},
        "anchor": {"kind": "base"},
        "conditions": [{"kind": "base"}, {"kind": "base"}],
        "layers": [0],
        "sites": ["block"],
        "bootstrap_resamples": 50,
    })
    assert status == 200, body.decode("utf-8", "replace")
    report = json.loads(body)
    sw_js = report["sweep"]["points"][0]["metrics"]["js_restoration_pct"]
    assert sw_js["valid_count"] == 0 and sw_js["null_count"] == 2
    assert sw_js["median"] is None and sw_js["mean"] is None

    tr_align = report["triad"]["geometry"][0]["metrics"]["alignment_cosine"]
    assert tr_align["valid_count"] == 0 and tr_align["null_count"] == 2
    assert tr_align["median"] is None

    # Cap enforcement: max_prompts exceeded
    status_cap, _, _ = request("POST", "/api/compare/batch", {
        "prompts": ["hello", "world", "test"],
        "max_prompts": 2,
        "analyses": ["diff_lens"],
        "condition_a": {"kind": "base"},
        "condition_b": {"kind": "base"},
    })
    assert status_cap == 400

    # Cap enforcement: bootstrap_resamples > MAX_BOOTSTRAP_RESAMPLES
    status_boot, _, _ = request("POST", "/api/compare/batch", {
        "prompts": ["hello"],
        "analyses": ["diff_lens"],
        "condition_a": {"kind": "base"},
        "condition_b": {"kind": "base"},
        "bootstrap_resamples": bo.MAX_BOOTSTRAP_RESAMPLES + 1,
    })
    assert status_boot == 400
    assert_no_hooks(state.runtime.model)
