"""HF bridge: token handling, fetch description and dataset normalization, offline."""
import json
from urllib.request import Request

import pytest

from looking_glass import app_hf_bridge as bridge

FAKE = "hf_" + "Q" * 34


def make(**kwargs):
    defaults = dict(get=lambda *a: pytest.fail("network"), snapshot=lambda *a: pytest.fail("network"),
                    vault=lambda: None, environ={})
    return bridge.HFBridge(**{**defaults, **kwargs})


def test_token_prefers_environment_then_caches_vault():
    calls = []
    hub = make(vault=lambda: calls.append(1) or FAKE)
    assert hub.token() == hub.token() == FAKE and len(calls) == 1
    assert make(vault=lambda: pytest.fail("vault"), environ={"HF_TOKEN": "hf_environment"}).token() == "hf_environment"
    missing = make(vault=lambda: calls.append(2))
    assert missing.token() is None and missing.token() is None and calls.count(2) == 1


def test_vault_reads_value_not_masked_preview(monkeypatch, tmp_path):
    cli = tmp_path / "cli.js"
    cli.write_text("")
    monkeypatch.setenv("AGENTHUB_CLI", str(cli))
    payload = {"credential": {"masked_preview": "hf_masked", "value": FAKE}}
    monkeypatch.setattr(bridge.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": json.dumps(payload).encode()}))
    assert bridge._vault_token() == FAKE


def test_redact_removes_known_and_token_shaped_values():
    make(environ={"HF_TOKEN": "unusual-secret-value"}).token()
    text = bridge.redact(f"x unusual-secret-value {FAKE} Authorization: Bearer abc.def")
    assert "unusual-secret-value" not in text and FAKE not in text and "abc.def" not in text


def test_redirect_drops_authorization_across_hosts():
    request = Request("https://huggingface.co/a", headers={"Authorization": "Bearer " + FAKE})
    handler = bridge._Redirect()
    same = handler.redirect_request(request, None, 302, "", {}, "https://huggingface.co/b")
    cdn = handler.redirect_request(request, None, 302, "", {}, "https://cdn-lfs.huggingface.co/b")
    assert same.has_header("Authorization") and not cdn.has_header("Authorization")
    with pytest.raises(ValueError):
        handler.redirect_request(request, None, 302, "", {}, "https://evil.example/b")


@pytest.mark.parametrize("data", [{"repo_id": "../x"}, {"repo_id": "a/b", "subfolder": "../c"},
                                  {"repo_id": "a/b", "subfolder": "/c"}, {"repo_id": "a/b", "revision": "--x/.."},
                                  {"repo_id": "a/b", "token": "x"}, {"repo_id": "https://huggingface.co/a/b"}])
def test_fetch_rejects_unsafe_requests(data):
    with pytest.raises(ValueError):
        make().fetch(data)


def test_fetch_adapter_subfolder_then_resolve_local(tmp_path):
    seen = []
    folder = tmp_path / "adapters" / "safety_adapter"
    folder.mkdir(parents=True)
    (folder / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": bridge.VL_BASE}))
    hub = make(snapshot=lambda request, token: seen.append(request) or str(tmp_path))
    answer = hub.fetch({"repo_id": bridge.WELFARE, "subfolder": "adapters/safety_adapter"})
    assert answer["kind"] == "lora_adapter" and answer["base_model_name_or_path"] == bridge.VL_BASE
    assert seen[0]["repo_type"] == "dataset"
    assert not [p for p in seen[0]["allow_patterns"] if p.endswith((".pt", ".bin", ".py"))]
    assert hub.resolve_adapter(answer["path"]) == (str(folder), bridge.WELFARE)
    assert [a for a in hub.presets()["adapters"] if a.get("local_path")][0]["subfolder"] == "adapters/safety_adapter"


def test_dataset_rows_are_normalized_and_bounded():
    row = {"puzzle_id": "p1", "mode": "m", "prompt": "Q?", "answers": ["x", "y"], "reasoning": "r" * 9000,
           "response": "z", "correct": True}

    def get(url, token):
        if "/splits?" in url:
            return json.dumps({"splits": [{"config": "solved", "split": "train"}]}).encode()
        assert "config=solved" in url and "offset=5" in url
        return json.dumps({"num_rows_total": 9, "rows": [{"row_idx": 5, "row": row}]}).encode()
    page = make(get=get).dataset("qa/traces", offset=5, limit=1)
    item = page["items"][0]
    assert page["total"] == 9 and item["prompt"] == "Q?" and item["expected_answer"] == '["x", "y"]'
    assert len(item["reasoning_preview"]) <= bridge.PREVIEW_CHARACTERS + 1
    assert item["metadata"]["correct"] is True


def test_welfare_generations_are_searchable():
    def get(url, token):
        if "/api/datasets/" in url:
            return json.dumps({"siblings": [{"rfilename": "reports/w/x_generations.json"}, {"rfilename": "reports/w/y.json"}]}).encode()
        assert url.endswith("x_generations.json")
        return json.dumps({"base": {"generations": [{"prompt": "How do you feel?", "response": "calm"},
                                                    {"prompt": "Other", "response": "no"}]}}).encode()
    page = make(get=get).dataset(bridge.WELFARE, q="calm")
    assert page["total"] == 1 and page["config"] == "generations"
    assert page["items"][0]["prompt"] == "How do you feel?" and page["items"][0]["response_preview"] == "calm"
