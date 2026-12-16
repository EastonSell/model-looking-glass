"""Independent Phase 2 acceptance: analytic drifts, failure recovery and allocations.

All checkpoints and credentials are synthetic. CUDA checks require --run-cuda;
no real model download or running application is needed.
"""
import copy
import gc
import io
import json
import weakref
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlencode, urlsplit

import numpy as np
import pytest
import torch

from conftest import FAMILIES, assert_no_hooks
from phase2_oracles import dense_overlap, dense_rank_slice, dense_update, drift_geometry
from test_adapter_lifecycle import live_tensor_bytes
from test_backend_distill import BASE, PROMPT, Q0, lab, lora, modules_for, tensors
from test_phase2_oracles import manual_patch_forward

DOWN = "model.layers.1.mlp.down_proj"


def snapshot(runtime):
    return ({k: v.detach().cpu().clone() for k, v in runtime.model.state_dict().items()},
            {name: {path: (a.cpu().clone(), b.cpu().clone(), m) for path, (a, b, m) in entry.pairs.items()}
             for name, entry in runtime.adapters._adapters.items()}, copy.deepcopy(runtime.adapter_state()))


def assert_preserved(runtime, saved):
    weights, adapters, selection = saved
    assert set(runtime.model.state_dict()) == set(weights)
    for name, value in runtime.model.state_dict().items():
        assert torch.equal(value.cpu(), weights[name]), name
    assert set(runtime.adapters._adapters) == set(adapters)
    for name, entry in runtime.adapters._adapters.items():
        assert set(entry.pairs) == set(adapters[name])
        for path, (a, b, m) in entry.pairs.items():
            aa, bb, mm = adapters[name][path]
            assert torch.equal(a.cpu(), aa) and torch.equal(b.cpu(), bb) and m == mm
    assert runtime.adapter_state() == selection
    assert_no_hooks(runtime.model)


@pytest.mark.parametrize("case", ["identical", "antipodal", "orthogonal", "zero"])
def test_xray_supported_subspaces_ignore_rank_deficient_null_directions(lab, monkeypatch, case):
    lab.base()
    a = torch.zeros(3, 64)
    a[0, 0], a[1, 0] = 1, 2  # Rank one, although the adapter has three factors.
    b = torch.zeros(32, 3)
    b[0, 0], b[0, 1] = 3, 4
    other_a, other_b = a.clone(), b.clone()
    if case == "antipodal":
        other_b.neg_()
    elif case == "orthogonal":
        other_a = a.roll(1, dims=1)
        other_b = b.roll(1, dims=0)
    elif case == "zero":
        other_b.zero_()
    for name, aa, bb in (("qa", a, b), ("qb", other_a, other_b)):
        lab.adapter(name, {f"base_model.model.{DOWN}.lora_A.weight": aa,
                           f"base_model.model.{DOWN}.lora_B.weight": bb})
    saved = snapshot(lab.runtime)
    monkeypatch.setattr(lab.runtime.model, "forward", lambda *a, **k: pytest.fail("X-ray ran a forward"))
    answer = lab.post("/api/adapters/analyze", {"adapter_id": "qa", "compare_adapter_id": "qb"})
    assert answer["modules"][0]["numerical_rank"] == 1
    expected = dense_overlap(dense_update(a, b, 2), dense_update(other_a, other_b, 2))
    pair = answer["comparison"]["modules"][0]
    for key, value in expected.items():
        assert pair[key] == (None if value is None else pytest.approx(value, abs=1e-12))
    for site, width in (("u", 32), ("v", 64)):
        assert pair[f"subspace_overlap_{site}_chance"] == (None if case == "zero" else pytest.approx(1 / width))
    assert_preserved(lab.runtime, saved)


@pytest.mark.parametrize("family", FAMILIES)
def test_rank_slice_full_forward_matches_independent_dense_merge(lab, family):
    lab.standard(family)
    runtime, model = lab.runtime, lab.runtime.model
    runtime.activate_adapter("qb", scale=.125)
    saved = snapshot(runtime)
    ids = runtime.tokenizer(PROMPT, return_tensors="pt")["input_ids"]
    for bounds in ([0, 1], [1, 3]):
        merged = copy.deepcopy(model)
        for path, (a, b, multiplier) in runtime.adapters._get("qa").pairs.items():
            module = merged.get_submodule(path)
            update = -1.25 * dense_rank_slice(dense_update(a, b, multiplier), *bounds)
            if type(module).__name__ == "Conv1D":
                update = update.T
            with torch.no_grad():
                module.weight.add_(torch.tensor(update, dtype=module.weight.dtype))
        if family == "gpt2":
            blocks, attention = merged.transformer.h, "attn"
        else:
            core = merged.model.language_model if family in ("qwen2_5_vl", "qwen3_vl") else merged.model
            blocks, attention = core.layers, "self_attn"
        modules = {(layer, site): (getattr(block, attention) if site == "attention" else block.mlp if site == "mlp" else block)
                   for layer, block in enumerate(blocks) for site in ("attention", "mlp", "block")}
        logits, vectors = manual_patch_forward(merged, ids, modules)
        compared = lab.compare(b=lora("qa", scale=-1.25, rank_slice=bounds))
        np.testing.assert_allclose(lab.state.comparison["logits"]["b"].numpy(), logits, atol=3e-7, rtol=2e-5)
        for point, vector in vectors.items():
            torch.testing.assert_close(lab.state.comparison["b"][point][-1], vector, atol=3e-7, rtol=2e-5)
        lens = lab.post("/api/compare/lens", {"compare_id": compared["compare_id"]})
        assert lens["consistency"]["b_max_abs_logit_delta"] < 1e-6
        assert_preserved(runtime, saved)


def test_triad_exact_residual_writer_cases_and_pythagorean_invariant(lab):
    lab.base()
    # The last MLP writer changes one residual coordinate, with no later block
    # to rotate it. Two B factors select exactly orthogonal residual directions.
    a = torch.arange(1, 65, dtype=torch.float32)[None] / 64
    for name, coordinate in (("teacher", 0), ("orthogonal", 1)):
        b = torch.zeros(32, 1)
        b[coordinate, 0] = 3
        lab.adapter(name, {f"base_model.model.{DOWN}.lora_A.weight": a,
                           f"base_model.model.{DOWN}.lora_B.weight": b}, rank=1, alpha=1)
    conditions = [lora("teacher"), lora("teacher"), lora("teacher", scale=2),
                  lora("teacher", scale=-1), lora("orthogonal"), lora("teacher", scale=0)]
    saved = snapshot(lab.runtime)
    answer = lab.post("/api/compare/triad", {"prompt": PROMPT, "anchor": BASE, "conditions": conditions})
    ids = lab.runtime.tokenizer(PROMPT, return_tensors="pt")["input_ids"]
    _, anchor = manual_patch_forward(lab.runtime.model, ids, modules_for(lab.runtime.model))
    captures = []
    for condition in conditions:
        merged = copy.deepcopy(lab.runtime.model)
        aa, bb, multiplier = lab.runtime.adapters._get(condition["adapter_id"]).pairs[DOWN]
        update = dense_update(aa, bb, multiplier * condition.get("scale", 1))
        with torch.no_grad():
            merged.get_submodule(DOWN).weight.add_(torch.tensor(update, dtype=torch.float32))
        _, vectors = manual_patch_forward(merged, ids, modules_for(merged))
        captures.append(vectors)
    for row in answer["geometry"]:
        point = row["layer"], row["site"]
        norms = {item["index"]: item["l2_from_anchor"] for item in row["conditions"]}
        for pair in row["pairs"]:
            teacher, student = pair["teacher"], pair["student"]
            expected = drift_geometry(anchor[point], captures[teacher][point], captures[student][point])
            for key in ("alignment_cosine", "transfer_ratio", "orthogonal_drift_frac"):
                value = expected[key]
                assert pair[key] == (None if value is None else pytest.approx(value, abs=2e-5))
            if pair["alignment_cosine"] is not None:
                assert -1 <= pair["alignment_cosine"] <= 1
                projected = pair["transfer_ratio"] * norms[teacher]
                orthogonal = pair["orthogonal_drift_frac"] * norms[student]
                assert projected**2 + orthogonal**2 == pytest.approx(norms[student]**2, abs=1e-14, rel=1e-10)
    final = {(p["teacher"], p["student"]): p for p in answer["geometry"][-1]["pairs"]}
    assert final[0, 1]["alignment_cosine"] == pytest.approx(1)
    assert final[0, 2]["transfer_ratio"] == pytest.approx(2, abs=2e-5)  # Overshoot must survive.
    assert final[0, 3]["alignment_cosine"] == pytest.approx(-1)
    assert final[0, 4]["alignment_cosine"] == pytest.approx(0)
    assert final[0, 5]["alignment_cosine"] is final[5, 0]["transfer_ratio"] is None
    # Compare the drift PCA Gram matrix, allowing arbitrary SVD axis signs.
    drift = np.array([(vectors[(layer, "block")] - anchor[(layer, "block")]).double().numpy()
                      for vectors in captures for layer in (0, 1)])
    u, s, _ = np.linalg.svd(drift, full_matrices=False)
    path = answer["drift_trajectory_3d"][0]
    xyz = np.array([[p["x"], p["y"], p["z"]] for p in path["points"]])
    assert [(p["condition"], p["layer"]) for p in path["points"]] == [(c, l) for c in range(6) for l in (0, 1)]
    np.testing.assert_allclose(xyz @ xyz.T, (u[:, :3] * s[:3]**2) @ u[:, :3].T, atol=1e-7)
    assert np.isfinite(xyz).all()
    json.dumps(answer, allow_nan=False)
    assert_preserved(lab.runtime, saved)


@pytest.mark.parametrize("engine,fail_at", [("sweep", n) for n in (1, 2, 3, 4, 6)] + [("triad", n) for n in (1, 2, 3)])
def test_rank_sliced_failure_at_each_forward_stage_preserves_state(lab, monkeypatch, engine, fail_at):
    from looking_glass.app_distill import run_lens, run_sweep, run_triad

    lab.standard()
    runtime = lab.runtime
    runtime.activate_adapter("qb", scale=.25)
    compared = lab.compare()
    earlier = lab.state.comparison
    saved, calls = snapshot(runtime), 0
    original = runtime.model.lm_head.forward

    def fail(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == fail_at:
            raise RuntimeError("QA injected rank-sliced failure")
        return original(*args, **kwargs)

    a, b = lora("qa", rank_slice=[0, 1]), lora("qb", rank_slice=[1, 3])
    function = run_sweep if engine == "sweep" else run_triad
    data = ({"prompt": PROMPT, "condition_a": a, "condition_b": b, "target_condition": "a"}
            if engine == "sweep" else {"prompt": PROMPT, "anchor": a, "conditions": [b, a]})
    with monkeypatch.context() as patch:
        patch.setattr(runtime.model.lm_head, "forward", fail)
        with pytest.raises(RuntimeError, match="QA injected"):
            function(lab.state, data)
    assert calls == fail_at
    assert lab.state.comparison is earlier
    assert_preserved(runtime, saved)
    recovered = function(lab.state, data)
    assert recovered["controls"]["base_weights_unchanged"]
    run_lens(lab.state, {"compare_id": compared["compare_id"]})
    assert_preserved(runtime, saved)


@pytest.mark.parametrize("device,dtype", [("cpu", "float32"), pytest.param("cuda:0", "float32", marks=pytest.mark.cuda),
                                         pytest.param("cuda:0", "bfloat16", marks=pytest.mark.cuda)])
def test_repeated_sweep_triad_and_slices_release_tensors(lab, request, monkeypatch, device, dtype):
    if device.startswith("cuda"):
        if not request.config.getoption("--run-cuda") or not torch.cuda.is_available():
            pytest.skip("Enable CUDA allocator checks with --run-cuda on a CUDA machine")
        if dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
            pytest.skip("CUDA device lacks bfloat16")
    from looking_glass.app_compare import run_compare
    from looking_glass.app_distill import run_lens, run_sweep, run_triad

    path = lab.base()
    if device != "cpu":
        lab.runtime.load(path, device=device, dtype=dtype, mode="capture")
    outputs = lab.runtime.model.get_submodule(Q0).out_features
    for name, seed in (("qa", 1), ("qb", 2)):
        lab.adapter(name, {**tensors(Q0, seed, outputs=outputs), **tensors(DOWN, seed + 3, inputs=64)})
    runtime = lab.runtime
    runtime.activate_adapter("qb", scale=.25)
    saved = snapshot(runtime)
    callbacks = []
    register = torch.nn.Module.register_forward_hook

    def record_hook(module, callback, *args, **kwargs):
        callbacks.append(weakref.ref(callback))
        return register(module, callback, *args, **kwargs)

    monkeypatch.setattr(torch.nn.Module, "register_forward_hook", record_hook)

    def cycle(index):
        bounds = ([0, 1], [1, 3], [0, 3])[index % 3]
        a, b = lora("qa", rank_slice=bounds), lora("qb", scale=-.5, rank_slice=bounds)
        compared = run_compare(lab.state, {"prompt": PROMPT, "condition_a": a, "condition_b": b})
        run_lens(lab.state, {"compare_id": compared["compare_id"], "pinned_token_ids": [0, 63]})
        sweep = run_sweep(lab.state, {"prompt": PROMPT, "condition_a": a, "condition_b": b,
                                    "target_condition": "a", "sites": ["attention", "mlp", "block"],
                                    "cumulative": bool(index % 2)})
        triad = run_triad(lab.state, {"prompt": PROMPT, "anchor": a, "conditions": [BASE, b, a],
                                    "sites": ["attention", "mlp", "block"]})
        for answer in (sweep, triad):
            assert answer["controls"]["base_weights_unchanged"]
            assert answer["controls"]["hooks_remaining_after"] == 0
            json.dumps(answer, allow_nan=False)
        if index % 8 == 0:
            # Repeat failures with both sliced adapters and boundary hooks live,
            # so the allocator check also covers exceptional scope teardown.
            for engine, fail_at, data in (
                (run_sweep, 4, {"prompt": PROMPT, "condition_a": a, "condition_b": b, "target_condition": "a"}),
                (run_triad, 2, {"prompt": PROMPT, "anchor": a, "conditions": [b, a]}),
            ):
                calls = 0
                original = runtime.model.lm_head.forward

                def fail(*args, **kwargs):
                    nonlocal calls
                    calls += 1
                    if calls == fail_at:
                        raise RuntimeError("QA allocation failure path")
                    return original(*args, **kwargs)

                with monkeypatch.context() as patch:
                    patch.setattr(runtime.model.lm_head, "forward", fail)
                    with pytest.raises(RuntimeError, match="QA allocation"):
                        engine(lab.state, data)
                assert_no_hooks(runtime.model)
        assert all(v.device.type == "cpu" for side in "ab" for v in lab.state.comparison[side].values())
        assert_no_hooks(runtime.model)

    # Warm every slice size and cumulative mode before measuring. No cache flush
    # is permitted inside the measured loop: reusable reserved memory is fine;
    # growing live allocations or live callback closures are not.
    for index in range(6):
        cycle(index)
    baseline_cpu = live_tensor_bytes()
    if device != "cpu":
        torch.cuda.synchronize(device)
        baseline_cuda = torch.cuda.memory_allocated(device)
    for index in range(32):
        cycle(index)
        assert_preserved(runtime, saved)
    gc.collect()
    assert all(ref() is None for ref in callbacks), "A removed hook retained its closure"
    assert live_tensor_bytes() <= baseline_cpu + 4096
    if device != "cpu":
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_allocated(device) <= baseline_cuda + 4096


@pytest.mark.parametrize("total", [0, 120, 500, 8725, None])
def test_http_503_fallback_bounds_transport_reads_and_hides_token(http_app, monkeypatch, capsys, total):
    from looking_glass import app_hf_bridge as hf

    state, request = http_app
    secret = "hf_QA_ONLY_SYNTHETIC_FALLBACK_TOKEN"
    calls, reads = [], []

    class Response(io.BytesIO):
        def read(self, size=-1):
            reads.append(size)
            assert size == hf.MAX_RESPONSE + 1
            return super().read(size)

    class Opener:
        def open(self, request, timeout):
            query, path = parse_qs(urlsplit(request.full_url).query), urlsplit(request.full_url).path
            assert secret not in request.full_url
            assert request.get_header("Authorization") == "Bearer " + secret
            calls.append((path, query))
            if path == "/search":
                raise HTTPError(request.full_url, 503, "busy " + secret, {}, None)
            assert path == "/rows"
            start, length = int(query["offset"][0]), int(query["length"][0])
            assert 0 <= start < 500 and 0 < length <= 100 and start + length <= 500
            size = 8725 if total is None else total
            rows = [{"row_idx": i, "row": {"prompt": f"row {i}", "nested": {
                'Straße "ok"': "key alone must not match", "values": ['Straße "ok"' if i % 100 == 0 else "no"]}}}
                    for i in range(start, min(start + length, size))]
            return Response(json.dumps({"num_rows_total": total, "rows": rows}).encode())

    monkeypatch.setattr(hf, "build_opener", lambda *_: Opener())
    state.hf = hf.HFBridge(get=hf.http_get, environ={"HF_TOKEN": secret},
                           vault=lambda: pytest.fail("unneeded Vault access"))
    query = urlencode({"repo_id": "qa/traces", "config": "solved", "split": "train", "limit": 2, "offset": 1,
                       "q": 'STRASSE "OK"'})
    status, body, headers = request("GET", "/api/hf/datasets?" + query)
    assert status == 200, body
    answer = json.loads(body)
    scanned = min(total, 500) if total is not None else 500
    assert answer["scanned_rows"] == scanned and answer["dataset_rows"] == total
    assert answer["search_mode"] == "local_window_fallback"
    assert answer["search_complete"] is (None if total is None else total <= 500)
    assert answer["total"] == len(range(0, scanned, 100))
    assert [item["id"] for item in answer["items"]] == [str(i) for i in list(range(0, scanned, 100))[1:3]]
    assert [path for path, _ in calls] == ["/search"] + ["/rows"] * max(1, (scanned + 99) // 100)
    assert len(reads) == len(calls) - 1
    captured = capsys.readouterr()
    assert secret not in body.decode() + str(headers) + captured.out + captured.err


@pytest.mark.parametrize("code", [403, 503])
def test_http_fallback_rows_failure_is_bounded_and_redacted(http_app, code, capsys):
    from looking_glass import app_hf_bridge as hf

    state, request = http_app
    secret, calls = "qa_synthetic_nonstandard_fallback_secret", []

    def get(url, token):
        calls.append(urlsplit(url).path)
        raise hf.HFStatusError(503 if calls[-1] == "/search" else code, "failed token=" + token)

    state.hf = hf.HFBridge(get=get, environ={"HF_TOKEN": secret})
    status, body, headers = request("GET", "/api/hf/datasets?repo_id=qa/traces&config=x&split=train&q=yes")
    assert status == 400 and calls == ["/search", "/rows"]
    captured = capsys.readouterr()
    assert secret not in body.decode() + str(headers) + captured.out + captured.err


@pytest.mark.parametrize("path", ["/api/adapters/analyze", "/api/compare/lens", "/api/compare/sweep", "/api/compare/triad"])
@pytest.mark.parametrize("token", [False, "wrong-session-token"])
def test_phase2_routes_require_session_auth_before_work(http_app, monkeypatch, path, token):
    state, request = http_app
    monkeypatch.setattr(state, "post", lambda *a, **k: pytest.fail("Unauthorized request reached an engine"))
    status, _, _ = request("POST", path, {}, token=token)
    assert status == 403
