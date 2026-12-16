"""Exercise the actual loopback handler; every credential here is synthetic."""
import json
import os
from pathlib import Path

import pytest


ROUTES = [
    ("GET", "/api/hf/presets"), ("GET", "/api/hf/datasets?repo_id=qa/traces"),
    ("GET", "/api/adapters"), ("GET", "/api/compare/detail?compare_id=stale"),
    ("POST", "/api/hf/fetch"), ("POST", "/api/adapters/load"),
    ("POST", "/api/adapters/activate"), ("POST", "/api/adapters/unload"),
    ("POST", "/api/compare"),
]


@pytest.mark.parametrize("method,path", ROUTES)
@pytest.mark.parametrize("token", [False, "wrong-session-token"])
def test_research_routes_require_session_token(http_app, method, path, token):
    _, request = http_app
    status, body, _ = request(method, path, {}, token=token)
    assert status == 403
    assert "error" in json.loads(body)


@pytest.mark.parametrize("headers", [{"Host": "attacker.invalid"}, {"Origin": "https://attacker.invalid"}])
def test_research_routes_reject_foreign_host_or_origin(http_app, headers):
    _, request = http_app
    status, _, _ = request("GET", "/api/hf/presets", headers=headers)
    assert status == 403


@pytest.mark.parametrize("error_type", [ValueError, OSError, RuntimeError])
def test_post_error_does_not_expose_hf_token(http_app, monkeypatch, error_type, capsys):
    state, request = http_app
    secret = os.environ["HF_TOKEN"]

    def failed_upstream(*args, **kwargs):
        raise error_type(f"upstream request failed; Authorization: Bearer {secret}")

    monkeypatch.setattr(state, "post", failed_upstream)
    status, body, headers = request("POST", "/api/inspect", {"path": "qa-placeholder"})
    assert status in (400, 500)
    assert secret not in body.decode()
    assert secret not in str(headers)
    captured = capsys.readouterr()
    assert secret not in captured.out + captured.err


@pytest.mark.parametrize("error_type", [ValueError, OSError, RuntimeError])
def test_get_error_does_not_expose_hf_token(http_app, monkeypatch, error_type, capsys):
    state, request = http_app
    secret = os.environ["HF_TOKEN"]

    def failed_upstream():
        raise error_type(f"upstream failure: Bearer {secret}")

    monkeypatch.setattr(state, "status", failed_upstream)
    status, body, headers = request("GET", "/api/status")
    assert status in (400, 500)
    assert secret not in body.decode() + str(headers)
    captured = capsys.readouterr()
    assert secret not in captured.out + captured.err


def test_hf_presets_returns_metadata_without_credentials(http_app):
    _, request = http_app
    status, body, _ = request("GET", "/api/hf/presets")
    assert status == 200
    result = json.loads(body)
    assert type(result["vault_token_configured"]) is bool
    assert all(type(result[key]) is list for key in ("models", "adapters", "datasets"))
    assert os.environ["HF_TOKEN"] not in body.decode()


def test_stale_compare_id_is_rejected(http_app):
    _, request = http_app
    status, body, _ = request("GET", "/api/compare/detail?compare_id=stale&layer=0&site=block&position=0")
    assert status in (400, 409, 410)
    assert "error" in json.loads(body)


@pytest.mark.parametrize("raw", ['{"repo_id":', '[]', '{"scale": NaN}', '{"scale": Infinity}'])
def test_hf_fetch_rejects_malformed_inputs(http_app, raw):
    _, request = http_app
    status, body, _ = request("POST", "/api/hf/fetch", raw=raw)
    assert status == 400
    assert "error" in json.loads(body)


@pytest.mark.parametrize("raw", [
    '{"scale": NaN}', '{"scale": Infinity}', '{"scale": -Infinity}',
    '{"condition_a": {"scale": NaN}}',
])
def test_invalid_json_never_reaches_dispatch(http_app, monkeypatch, raw):
    state, request = http_app
    calls = []
    monkeypatch.setattr(state, "post", lambda *args, **kwargs: calls.append(args) or {})
    status, body, _ = request("POST", "/api/inspect", raw=raw)
    assert status == 400
    assert "error" in json.loads(body)
    assert calls == []


@pytest.mark.parametrize("path,mime", [
    ("/app_distill.js", "application/javascript"),
    ("/app_compare.js", "application/javascript"),
    ("/app_compare.css", "text/css"),
])
def test_comparison_assets_are_registered_and_served(http_app, path, mime):
    _, request = http_app
    status, body, headers = request("GET", path, token=False)
    assert status == 200
    assert body
    assert headers["Content-Type"].startswith(mime)


def test_trace_export_does_not_capture_environment_credentials(http_app):
    state, request = http_app
    for route, data in [
        ("/api/demo", {}),
        ("/api/run", {"prompt": "hello world", "settings": {"max_new_tokens": 1}}),
        ("/api/save", {"name": "qa-credential-check"}),
    ]:
        status, body, _ = request("POST", route, data)
        assert status == 200, body
        assert os.environ["HF_TOKEN"] not in body.decode()
    saved = Path(json.loads(body)["path"])
    files = list(saved.iterdir())
    assert {p.name for p in files} == {"manifest.json", "tensors.safetensors", "status.json"}
    for path in files:
        assert os.environ["HF_TOKEN"].encode() not in path.read_bytes()
    status, body, _ = request("GET", "/api/status")
    assert status == 200
    assert os.environ["HF_TOKEN"] not in body.decode()
