"""HF credential boundaries with mocked transport and a synthetic Vault response."""
import io
import json
from types import SimpleNamespace
from urllib.request import Request

import pytest


@pytest.mark.parametrize("url", [
    "http://huggingface.co/api/models", "https://attacker.invalid/data",
    "https://huggingface.co.attacker.invalid/data", "file:///C:/private",
    "https://huggingface.co@attacker.invalid/data",
])
def test_hf_transport_rejects_untrusted_hosts_before_open(monkeypatch, url):
    from looking_glass import app_hf_bridge as hf

    def fail(*args, **kwargs):
        pytest.fail("Invalid host reached HTTP transport")

    monkeypatch.setattr(hf, "build_opener", fail)
    with pytest.raises(ValueError, match="official"):
        hf.http_get(url, token="hf_QA_SYNTHETIC_SECRET")


def test_hf_redirect_preserves_same_host_and_strips_cross_host_token():
    from looking_glass.app_hf_bridge import _Redirect

    request = Request("https://huggingface.co/start", headers={"Authorization": "Bearer hf_QA_SECRET"})
    redirect = _Redirect()
    same = redirect.redirect_request(request, None, 302, "Found", {}, "https://huggingface.co/next")
    assert same.get_header("Authorization") == "Bearer hf_QA_SECRET"
    cross = redirect.redirect_request(request, None, 302, "Found", {}, "https://cdn.hf.co/artifact")
    assert cross.get_header("Authorization") is None


@pytest.mark.parametrize("url", ["https://attacker.invalid/steal", "http://huggingface.co/steal",
                                  "https://cdn.hf.co.attacker.invalid/steal"])
def test_hf_redirect_rejects_external_or_insecure_destinations(url):
    from looking_glass.app_hf_bridge import _Redirect

    request = Request("https://huggingface.co/start", headers={"Authorization": "Bearer hf_QA_SECRET"})
    with pytest.raises(ValueError):
        _Redirect().redirect_request(request, None, 302, "Found", {}, url)


def test_hf_http_response_has_a_hard_read_bound(monkeypatch):
    from looking_glass import app_hf_bridge as hf

    class Response(io.BytesIO):
        def read(self, size=-1):
            assert size == hf.MAX_RESPONSE + 1
            return super().read(size)

    monkeypatch.setattr(hf, "MAX_RESPONSE", 16)
    opener = SimpleNamespace(open=lambda *args, **kwargs: Response(b"x" * 17))
    monkeypatch.setattr(hf, "build_opener", lambda *args: opener)
    with pytest.raises(ValueError, match="limit"):
        hf.http_get("https://huggingface.co/data", token="hf_QA_SYNTHETIC_SECRET")


def test_vault_reads_value_instead_of_masked_preview(tmp_path, monkeypatch):
    from looking_glass import app_hf_bridge as hf

    cli = tmp_path / "cli.js"
    cli.write_text("// synthetic CLI placeholder", encoding="utf-8")
    monkeypatch.setenv("AGENTHUB_CLI", str(cli))
    secret = "hf_QA_VAULT_SYNTHETIC_SECRET"
    payload = {"allowed": True, "credential": {"value": secret, "masked_preview": "hf_QA_PREVIEW"}}
    calls = []

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace(stdout=json.dumps(payload).encode(), returncode=0)

    monkeypatch.setattr(hf.subprocess, "run", run)
    assert hf._vault_token() == secret
    assert len(calls) == 1
    assert "vault-get" in calls[0][0]
    assert secret not in str(calls[0])


def test_resolved_vault_secret_is_redacted_after_environment_changes(monkeypatch):
    from looking_glass import app_hf_bridge as hf

    secret = "qa_vault_secret_with_nonstandard_token_shape"
    monkeypatch.setattr(hf, "_secrets", set())
    bridge = hf.HFBridge(vault=lambda: secret, environ={})
    assert bridge.presets()["vault_token_configured"] is True
    assert secret not in json.dumps(bridge.presets())
    text = hf.redact(f"failed URL?token={secret}; Authorization: Bearer {secret}")
    assert secret not in text
    assert "[redacted]" in text


@pytest.mark.parametrize("subfolder", ["../escape", "/absolute", "C:\\private", "one/../../escape", "one//two"])
def test_fetch_rejects_path_traversal_before_token_or_snapshot(subfolder):
    from looking_glass.app_hf_bridge import HFBridge

    def fail(*args, **kwargs):
        pytest.fail("Unsafe path reached token lookup or download")

    bridge = HFBridge(snapshot=fail, vault=fail, environ={})
    with pytest.raises(ValueError):
        bridge.fetch({"repo_id": "qa/repo", "subfolder": subfolder})
