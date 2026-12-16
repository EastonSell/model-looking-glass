"""Loopback-only Model Looking Glass workbench (no external web dependencies)."""
from __future__ import annotations

import argparse
import base64
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import threading
from urllib.parse import parse_qs, urlsplit
import webbrowser

from .app_storage import TraceStore
from .app_reference import ReferenceVector
from .app_experiment_jobs import EXPERIMENT_ACTIONS, ExperimentJobs
from .app_hf_bridge import HFBridge, redact

MAX_BODY = 8 * 1024 * 1024
MAX_IMAGE = 4 * 1024 * 1024
STATIC = Path(__file__).parent / "app_static"
# Explicit routes only: neither URL paths nor catalog paths become filesystem paths.
STATIC_ROUTES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app_scene.js": ("app_scene.js", "application/javascript; charset=utf-8"),
    "/app_lens.js": ("app_lens.js", "application/javascript; charset=utf-8"),
    "/app_field.js": ("app_field.js", "application/javascript; charset=utf-8"),
    "/app_distill.js": ("app_distill.js", "application/javascript; charset=utf-8"),
    "/app_compare.js": ("app_compare.js", "application/javascript; charset=utf-8"),
    "/app_bridge.js": ("app_bridge.js", "application/javascript; charset=utf-8"),
    "/app_compare.css": ("app_compare.css", "text/css; charset=utf-8"),
    "/app_lens.css": ("app_lens.css", "text/css; charset=utf-8"),
    "/favicon.svg": ("favicon.svg", "image/svg+xml"),
    "/vendor/three-0.128.0.min.js": ("vendor/three-0.128.0.min.js", "application/javascript; charset=utf-8"),
    "/vendor/OrbitControls-0.128.0.js": ("vendor/OrbitControls-0.128.0.js", "application/javascript; charset=utf-8"),
    **{f"/vendor/{font}-latin-{weight}-normal.woff2":
       (f"vendor/{font}-latin-{weight}-normal.woff2", "font/woff2")
       for font in ("inter", "jetbrains-mono") for weight in (400, 600)},
}


class AppState:
    def __init__(self, *, runtime=None, export_root="looking-glass-runs", models_dir=None,
                 download_root="looking-glass-models", lens_root="looking-glass-lenses",
                 max_model_bytes=None, max_trace_bytes=512 * 1024**2,
                 max_vram_bytes=64 * 1024**3):
        if max_model_bytes is None:
            from .app_memory import automatic_model_limit
            max_model_bytes = automatic_model_limit()
        if runtime is None:
            # Model loading/execution stays offline; explicit curated downloads are separate.
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            from .app_runtime import LocalModelRuntime
            runtime = LocalModelRuntime(max_model_bytes=max_model_bytes, max_auto_vram_bytes=max_vram_bytes)
        self.runtime = runtime
        self.store = TraceStore(export_root, max_bytes=max_trace_bytes)
        self.experiment_store = TraceStore(export_root, max_bytes=max_trace_bytes)
        self.reference = ReferenceVector()
        from .app_jlens import JacobianSession
        self.jlens = JacobianSession(lens_root)
        self.hf = HFBridge()
        self.comparison = None
        self._reference_binding = None
        self._reference_id = None
        self._live_binding = None  # Process-local capability; never accepted from JSON/export.
        self._capture_id = None
        self._experiment_id = None
        self.lock = threading.Lock()
        self.experiment_jobs = ExperimentJobs()
        self.models_dir = None if models_dir is None else Path(models_dir).expanduser().resolve()
        from .app_downloads import CATALOG, DownloadManager
        self._download_specs = CATALOG
        self.downloads = DownloadManager(Path(download_root).expanduser(), CATALOG)
        self.max_model_bytes = max_model_bytes
        self.max_trace_bytes = max_trace_bytes
        if type(max_vram_bytes) is not int or not 1 <= max_vram_bytes <= 64 * 1024**3:
            raise ValueError("max_vram_bytes must be a positive integer <= 64 GiB")
        self.max_vram_bytes = max_vram_bytes
        # Instance lookup only: strict test doubles (and proxies) must not see a probe as a model call.
        if "max_auto_vram_bytes" in getattr(self.runtime, "__dict__", {}):
            self.runtime.max_auto_vram_bytes = min(self.runtime.max_auto_vram_bytes, max_vram_bytes)
        self.token = secrets.token_hex(32)

    def status(self):
        models, discovery_warning = [], None
        if self.models_dir is not None:
            try:
                discovered = self.browse_models({"path": str(self.models_dir)})
                for folder in [discovered["current"], *discovered["folders"]]:
                    if folder and folder["candidate"]["status"] in {"candidate", "unverified"}:
                        models.append({"name": folder["name"], "path": folder["path"],
                                       "candidate": folder["candidate"]})
            except (OSError, ValueError, RuntimeError):
                discovery_warning = "Configured model folder is unavailable. Runtime and captures are unchanged; use an accessible model folder."
        return {"model": self.runtime.info(), "run": self._run_summary(), "models": models,
                "experiment": self._experiment_summary(),
                "reference": self._reference_summary(),
                "model_discovery_warning": discovery_warning,
                **self.runtime.capabilities(),
                "limits": {"max_trace_bytes": self.max_trace_bytes, "max_image_bytes": MAX_IMAGE,
                           "max_vram_bytes": self.max_vram_bytes},
                "privacy": "Local RAM only until Save; exports contain inputs, outputs and activations."}

    def _clear_experiment(self):
        self.experiment_store.clear()
        self._experiment_id = None

    def _experiment_summary(self):
        summary = self.experiment_store.summary()
        if summary is not None: summary["experiment_id"] = self._experiment_id
        return summary

    def _intervention_status(self):
        if self.store.summary() is None:
            return False, "Run a fresh GPT-2 or supported standard Llama capture first."
        model = self.runtime.info()
        if model is None or model.get("state") == "quarantined":
            return False, "A ready live model is required; unloading or quarantine disables experiments."
        if model.get("family") not in ("gpt2", "llama"):
            return False, "Fixed-forward experiments support GPT-2 and standard Llama only."
        adapters = getattr(self.runtime, "adapters", None)
        if adapters is not None and adapters.active_id is not None:
            return False, "Deactivate the LoRA adapter first, or use Compare for interventions with an adapter."
        binding = getattr(self.runtime, "capture_binding", lambda: None)()
        if self._live_binding is None or binding is not self._live_binding:
            return False, "Run a fresh live capture from this model; imported or reloaded captures are read-only."
        return True, "Replay one recorded input prefix; runtime activations only, never checkpoint edits."

    def _run_summary(self):
        summary = self.store.summary()
        if summary is not None:
            summary["intervention_available"], summary["intervention_reason"] = self._intervention_status()
            summary["capture_id"] = self._capture_id
            summary["reference_available"], summary["reference_reason"] = self._intervention_status()
            from .app_lens import status as lens_status
            summary["lens_available"], summary["lens_reason"] = lens_status(self)
        return summary

    def _reference_summary(self):
        summary = self.reference.summary()
        if summary is None:
            return None
        ready, reason = self._intervention_status()
        binding = getattr(self.runtime, "capture_binding", lambda: None)()
        if ready and (self._reference_binding is None or binding is not self._reference_binding):
            ready, reason = False, "Reference belongs to another loaded model instance; it remains readable but cannot be compared."
        if ready:
            reason = "Same live model instance; Compare also checks the selected module, width and numerical settings. No automatic token alignment."
        return {**summary, "reference_id": self._reference_id, "ready_for_compare": ready, "reason": reason}

    def _require_reference_id(self, reference_id):
        if type(reference_id) is not str or reference_id != self._reference_id:
            raise ValueError("Reference selection is stale; refresh before reading or clearing it")

    def _require_capture_id(self, capture_id):
        if type(capture_id) is not str or capture_id != self._capture_id:
            raise ValueError("Capture selection is stale; refresh before selecting a vector")

    def reference_tensor(self, reference_id, offset=0, limit=256):
        self._require_reference_id(reference_id)
        return {**self.reference.tensor(offset, limit), "reference_id": self._reference_id}

    def compare_reference(self, reference_id, capture_id, event, vector, offset=0, limit=256):
        self._require_reference_id(reference_id)
        self._require_capture_id(capture_id)
        summary = self._reference_summary()
        if summary is None or not summary["ready_for_compare"]:
            raise ValueError(summary["reason"] if summary else "Keep a live reference vector first")
        source = self.store.reference_source(event, vector, max_bytes=self.reference.max_bytes)
        return {**self.reference.compare(source, offset, limit), "reference_id": reference_id, "capture_id": capture_id}

    def adapters_post(self, action, data, resolved=None):
        """Adapter changes under state.lock; downloads were resolved beforehand."""
        if action == "load":
            path, repo_id = resolved
            record = self.runtime.load_adapter(path, adapter_id=data.get("adapter_id"), label=data.get("label"),
                scale=data.get("scale", 1.0), repo_id=repo_id, subfolder=data.get("subfolder"))
            return {**record, "adapter": record, **self.runtime.adapter_state()}
        if action == "activate":
            if set(data) - {"adapter_id", "scale"} or "adapter_id" not in data:
                raise ValueError("Choose an adapter_id (or null for the base) and optional scale")
            self.runtime.activate_adapter(data["adapter_id"], data.get("scale", 1.0))
            return self.runtime.adapter_state()
        if set(data) != {"adapter_id"}: raise ValueError("Choose an adapter_id to unload")
        remaining = self.runtime.unload_adapter(data["adapter_id"])
        return {"unloaded": data["adapter_id"], "hooks_remaining": remaining, **self.runtime.adapter_state()}

    def research_post(self, path, data):
        """Hugging Face, adapter and comparison routes; manages state.lock itself."""
        if type(data) is not dict: raise ValueError("Expected a JSON object")
        if path == "/api/bridge/analyze":
            from .bridge_analysis import run_saved_analysis
            return run_saved_analysis(data)
        if path == "/api/hf/fetch":
            return self.hf.fetch(data)  # Network only: the model stays usable meanwhile.
        if path == "/api/compare":
            from .app_compare import run_compare
            with self.lock: return run_compare(self, data)
        if path in DISTILL_POSTS:
            from . import app_distill
            with self.lock: return getattr(app_distill, DISTILL_POSTS[path])(self, data)
        action, resolved = path.rsplit("/", 1)[1], None
        if action == "load":
            if set(data) - {"path_or_repo", "subfolder", "adapter_id", "label", "scale"}:
                raise ValueError("Unknown adapter option")
            for key in ("adapter_id", "label"):
                if data.get(key) is not None: _text(data, key, 160)
            from .app_adapters import validate_scale
            validate_scale(data.get("scale", 1.0))
            if self.runtime.info() is None: raise ValueError("load a base model first")
            resolved = self.hf.resolve_adapter(data.get("path_or_repo"), data.get("subfolder"))
        with self.lock: return self.adapters_post(action, data, resolved)

    def browse_models(self, data):
        from .app_discovery import browse_model_folders
        return browse_model_folders(_text(data, "path", 4096, empty=True).strip(),
                                    _text(data, "root", 4096, empty=True).strip(),
                                    models_dir=self.models_dir)

    def model_catalog(self, query):
        """Local pinned metadata and a live device snapshot; never downloads."""
        from .app_downloads import catalog_view
        if set(query) - {"device", "context_tokens", "show_all"} or any(len(v) != 1 for v in query.values()):
            raise ValueError("Unknown or duplicate model catalog option")
        requested = query.get("device", ["auto"])[0]
        show = query.get("show_all", ["0"])[0]
        if show not in {"0", "1"}: raise ValueError("show_all must be 0 or 1")
        context = int(query.get("context_tokens", ["128"])[0])
        capabilities = self.runtime.capabilities()
        devices = [d for d in capabilities.get("devices", []) if isinstance(d, dict)]
        cuda = [d for d in devices if isinstance(d.get("id"), str) and d["id"].startswith("cuda:")
                and d.get("available") is True and capabilities.get("cuda", {}).get("available") is True]
        device = (cuda[0]["id"] if cuda else "cpu") if requested == "auto" else requested
        snapshot = next((d for d in cuda if d["id"] == device), None)
        if device != "cpu" and snapshot is None:
            raise ValueError("Selected CUDA device is unavailable; choose CPU or refresh device status")
        answer = catalog_view(self._download_specs, device=device,
            free_bytes=(snapshot or {}).get("free_bytes"), total_bytes=(snapshot or {}).get("total_bytes"),
            context_tokens=context, show_all=show == "1", max_model_bytes=self.max_model_bytes,
            max_vram_bytes=self.max_vram_bytes)
        return {**answer, "resolved_device": device, "download_root": str(self.downloads.root)}

    def stop_download(self):
        current = self.downloads.status()
        if current["state"] in {"running", "cancelling"}:
            self.downloads.cancel(current["job_id"])

    def post(self, action, data, *, cancel_event=None):
        if not isinstance(data, dict): raise ValueError("Expected a JSON object")
        if action == "download":
            if set(data) != {"model_id", "revision"}: raise ValueError("Choose a catalog model and its exact revision")
            return self.downloads.start(_text(data, "model_id", 64),
                                        expected_revision=_text(data, "revision", 40))
        if action == "cancel-download":
            if set(data) != {"job_id"}: raise ValueError("Choose the current download ID")
            return self.downloads.cancel(_text(data, "job_id", 64))
        if action == "pin-reference":
            self._require_capture_id(data.get("capture_id"))
            if data.get("expected_reference_id") != self._reference_id:
                raise ValueError("Reference selection is stale; refresh before replacing the retained vector")
            available, reason = self._intervention_status()
            if not available: raise ValueError(reason)
            retained = self.store.summary()["total_bytes"] + (self.experiment_store.summary() or {}).get("total_bytes", 0)
            remaining = self.max_trace_bytes - retained
            if remaining <= 0: raise ValueError("No remaining trace allowance for a reference vector")
            source = self.store.reference_source(data.get("event"), data.get("vector"), max_bytes=min(remaining, self.reference.max_bytes))
            reference_id = secrets.token_hex(16)
            self.reference.pin(source)
            self._reference_binding = self._live_binding
            self._reference_id = reference_id
            return self._reference_summary()
        if action == "clear-reference":
            self._require_reference_id(data.get("reference_id"))
            self.reference.clear(); self._reference_id = None; self._reference_binding = None
            return self.status()
        if action == "browse-models": return self.browse_models(data)
        if action == "unload":
            try: self.runtime.unload()
            finally: self._live_binding = None; self.comparison = None
            return self.status()
        if action == "inspect": return self.runtime.inspect(_text(data, "path", 4096))
        if action == "demo":
            if data:
                raise ValueError("The tiny demo takes no configuration; it is a fixed untrained CPU model")
            answer = self.runtime.load_demo(); self.comparison = None
            # Only a successful replacement retires the retained source/comparison.
            self.store.clear(); self._clear_experiment(); self._live_binding = None; self._capture_id = None
            return {"model": answer, "run": None}
        if action == "load":
            budget = data.get("max_vram_bytes")
            if budget is not None and (type(budget) is not int or not 1 <= budget <= self.max_vram_bytes):
                raise ValueError("GPU allowance exceeds the server limit or is invalid")
            device = data.get("device", "auto")
            if type(device) is not str or not 1 <= len(device) <= 32:
                raise ValueError("device must be auto, cpu or cuda:N")
            options = {"device": device, "max_vram_bytes": budget}
            if "mode" in data:
                if data["mode"] not in ("auto", "chat", "capture"):
                    raise ValueError("mode must be auto, chat or capture")
                options["mode"] = data["mode"]
            if data.get("dtype") is not None: options["dtype"] = data["dtype"]
            answer = self.runtime.load(_text(data, "path", 4096), **options); self.comparison = None
            self.store.clear(); self._clear_experiment(); self._live_binding = None; self._capture_id = None
            return answer
        if action == "chat":
            return self.runtime.chat(data.get("messages"), data.get("settings", {}))
        if action == "run":
            settings = data.get("settings", {})
            if not isinstance(settings, dict): raise ValueError("settings must be an object")
            budget = settings.get("max_trace_bytes", 128 * 1024**2)
            if type(budget) is not int or not 1 <= budget <= self.max_trace_bytes:
                raise ValueError("Trace allowance exceeds the server limit")
            remaining = self.max_trace_bytes - self.reference.total_bytes
            if budget > remaining:
                raise ValueError("Requested capture allowance plus retained reference exceeds the server budget; lower the capture allowance or clear the reference")
            image = None
            if data.get("image_base64"):
                encoded = data["image_base64"]
                if type(encoded) is not str: raise ValueError("image_base64 must be a base64 string")
                try: image = base64.b64decode(encoded, validate=True)
                except (ValueError, TypeError) as exc: raise ValueError("Invalid image encoding") from exc
                if len(image) > MAX_IMAGE: raise ValueError("Image exceeds 4 MiB")
            # A failed query leaves no previous trace masquerading as the new answer.
            self.store.clear(); self._clear_experiment(); self._live_binding = None; self._capture_id = None
            result = self.runtime.run(_text(data, "prompt", 100000, empty=True), settings, image_bytes=image)
            previous_limit = self.store.max_bytes
            try:
                self.store.max_bytes = min(budget, remaining)
                self.store.publish(result)
            finally:
                self.store.max_bytes = previous_limit
            self._capture_id = secrets.token_hex(16)
            self._live_binding = getattr(self.runtime, "capture_binding", lambda: None)()
            return self._run_summary()
        if action == "lens":
            from .app_lens import lens_readout
            return lens_readout(self, data)
        if action in ("jlens-status", "jlens-fit-start", "jlens-fit-step", "jlens-fit-cancel", "jlens-import"):
            from . import app_jlens
            if action == "jlens-status":
                if data: raise ValueError("Jacobian lens status takes no options")
                return app_jlens.status(self)
            return {"jlens-fit-start": app_jlens.start, "jlens-fit-step": app_jlens.step,
                    "jlens-fit-cancel": app_jlens.cancel, "jlens-import": app_jlens.import_file}[action](self, data)
        if action == "sensitivity":
            from .app_sensitivity import run_sensitivity
            return (run_sensitivity(self, data) if cancel_event is None
                    else run_sensitivity(self, data, cancel_event=cancel_event))
        if action == "sensitivity-repeat":
            from .app_sensitivity_repeat import run_repeated_sensitivity
            return (run_repeated_sensitivity(self, data) if cancel_event is None
                    else run_repeated_sensitivity(self, data, cancel_event=cancel_event))
        if action in ("patch-preview", "patch-cross-prompt"):
            from .app_cross_patch import preview, patch
            if action == "patch-preview": return preview(self, data)
            return patch(self, data) if cancel_event is None else patch(self, data, cancel_event=cancel_event)
        if action == "intervene":
            self._clear_experiment()  # Never present an earlier experiment as this attempt.
            available, reason = self._intervention_status()
            if not available: raise ValueError(reason)
            if type(data.get("capture_id")) is not str or data["capture_id"] != self._capture_id:
                raise ValueError("Capture selection is stale; refresh and select the current live capture")
            operation = data.get("operation")
            if operation not in ("zero", "add", "replace"):
                raise ValueError("Choose zero, add one feature, or replace one feature")
            remaining = min(128 * 1024**2, self.max_trace_bytes - self.store.summary()["total_bytes"] - self.reference.total_bytes)
            if remaining <= 0: raise ValueError("No remaining trace budget for a separate experiment")
            source = self.store.intervention_source(data.get("event"), data.get("vector"))
            result = self.runtime.intervene_fixed_forward(self._live_binding, source, operation,
                feature_index=data.get("feature_index"), value=data.get("value"), max_pair_bytes=remaining)
            try:
                summary = self.experiment_store.publish(result)
                if summary["total_bytes"] > remaining:
                    raise ValueError("Comparison witnesses exceed remaining trace allowance")
                self._experiment_id = secrets.token_hex(16)
                return self._experiment_summary()
            except BaseException:
                self._clear_experiment()
                raise
        if action == "save":
            if "capture_id" in data and (type(data["capture_id"]) is not str or data["capture_id"] != self._capture_id):
                raise ValueError("Capture selection is stale; refresh before saving")
            return self.store.save(_text(data, "name", 64))
        if action == "save-experiment":
            if type(data.get("experiment_id")) is not str or data["experiment_id"] != self._experiment_id:
                raise ValueError("Comparison selection is stale; refresh before saving")
            return self.experiment_store.save(_text(data, "name", 64))
        if action == "open":
            remaining = self.max_trace_bytes - self.reference.total_bytes
            if remaining <= 0: raise ValueError("Clear the retained reference to free capture allowance")
            previous_limit = self.store.max_bytes
            try:
                self.store.max_bytes = remaining
                self.store.open(_text(data, "path", 4096))
            finally:
                self.store.max_bytes = previous_limit
            self._clear_experiment(); self._live_binding = None
            self._capture_id = secrets.token_hex(16)
            return self._run_summary()
        if action == "clear":
            self.comparison = None
            self.store.clear(); self._clear_experiment(); self._live_binding = None; self._capture_id = None
            return self.status()
        raise ValueError("Unknown action")


def _text(data, key, limit, empty=False):
    value = data.get(key, "" if empty else None)
    if type(value) is not str or len(value) > limit or (not empty and not value.strip()):
        raise ValueError(f"{key} must be {'a nonempty' if not empty else 'a'} string of at most {limit} characters")
    return value


DISTILL_POSTS = {"/api/adapters/analyze": "analyze_adapters", "/api/compare/lens": "run_lens",
                 "/api/compare/sweep": "run_sweep", "/api/compare/triad": "run_triad",
                 "/api/compare/superposition": "run_superposition",
                 "/api/compare/batch": "run_batch_observatory"}
RESEARCH_POSTS = frozenset({"/api/bridge/analyze", "/api/hf/fetch", "/api/adapters/load", "/api/adapters/activate",
                            "/api/adapters/unload", "/api/compare", *DISTILL_POSTS})


def _reject_constant(value):
    raise ValueError("JSON numbers must be finite")


def create_server(state, port=0):
    """Create, but do not start, an authenticated loopback server."""
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"
        server_version = "ModelLookingGlass"

        def log_message(self, *_):
            pass  # Never log model paths, prompts, tokens or request contents.

        def setup(self):
            super().setup(); self.connection.settimeout(30)

        def _send(self, status, body, mime="application/json; charset=utf-8"):
            if not isinstance(body, bytes):
                if type(body) is dict and type(body.get("error")) is str:
                    body = {**body, "error": redact(body["error"])}
                # Escape isolated surrogates without failing while handling an
                # error whose text may contain a private path or prompt.
                body = json.dumps(body, allow_nan=False, ensure_ascii=False).encode("utf-8", "backslashreplace")
            try:
                self.send_response(status)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                pass  # A lost/timed-out client must not log a chained private exception.

        def _allowed(self, api=False):
            port = self.server.server_address[1]
            allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            hosts = self.headers.get_all("Host", [])
            if len(hosts) != 1 or hosts[0] not in allowed_hosts:
                self._send(403, {"error": "Invalid loopback Host"}); return False
            origins = self.headers.get_all("Origin", [])
            if len(origins) > 1 or (origins and origins[0] not in {f"http://{h}" for h in allowed_hosts}):
                self._send(403, {"error": "Cross-origin requests are not allowed"}); return False
            tokens = self.headers.get_all("X-MLG-Token", [])
            if api and (len(tokens) != 1 or not hmac.compare_digest(tokens[0].encode(), state.token.encode())):
                self._send(403, {"error": "Invalid local session token; reopen this app's page"}); return False
            return True

        def do_GET(self):
            parsed = urlsplit(self.path); path = parsed.path
            if not self._allowed(api=path.startswith("/api/")): return
            if path in STATIC_ROUTES:
                name, mime = STATIC_ROUTES[path]
                try:
                    body = (STATIC / name).read_bytes()
                    if path == "/": body = body.replace(b"__MLG_TOKEN__", state.token.encode())
                    self._send(200, body, mime)
                except OSError: self._send(500, {"error": "Application assets are missing; reinstall the package"})
                return
            if not path.startswith("/api/"):
                self._send(404, {"error": "Not found"}); return
            try:
                query = parse_qs(parsed.query, strict_parsing=True)
                if any(len(values) != 1 for values in query.values()): raise ValueError("Duplicate query parameter")
                def number(key, default): return int(query.get(key, [str(default)])[0])
                def optional_number(key): return number(key, 0) if key in query else None
                if path == "/api/hf/presets":
                    self._send(200, state.hf.presets()); return
                if path == "/api/hf/datasets":
                    if set(query) - {"repo_id", "config", "split", "offset", "limit", "q"}: raise ValueError("Unknown dataset option")
                    self._send(200, state.hf.dataset(query.get("repo_id", [None])[0], query.get("config", [None])[0],
                        query.get("split", [None])[0], number("offset", 0), number("limit", 20), query.get("q", [None])[0])); return
                with state.lock:
                    if path == "/api/layer-map":
                        capture_id = query.get("capture_id", [None])[0]
                        if capture_id is None or capture_id != state._capture_id:
                            raise ValueError("Capture selection is stale; refresh before reading the layer map")
                    if path in {"/api/events", "/api/vectors", "/api/tensor"} and "capture_id" in query:
                        if query["capture_id"][0] != state._capture_id:
                            raise ValueError("Capture selection is stale; refresh before reading values")
                    if path in {"/api/experiment-events", "/api/experiment-tensor"}:
                        if query.get("experiment_id", [None])[0] is None or query["experiment_id"][0] != state._experiment_id:
                            raise ValueError("Comparison selection is stale; refresh before reading witnesses")
                    if path == "/api/adapters": answer = state.runtime.adapter_state()
                    elif path == "/api/compare/detail":
                        from .app_compare import compare_detail
                        answer = compare_detail(state, query.get("compare_id", [None])[0], optional_number("layer"),
                            query.get("site", [None])[0], optional_number("position"), number("offset", 0), number("limit", 256))
                    elif path == "/api/status": answer = state.status()
                    elif path == "/api/model-catalog": answer = state.model_catalog(
                        parse_qs(parsed.query, strict_parsing=True, keep_blank_values=True))
                    elif path == "/api/download":
                        if parsed.query: raise ValueError("Download status takes no query options")
                        answer = state.downloads.status()
                    elif path == "/api/reference": answer = state._reference_summary()
                    elif path == "/api/reference-tensor": answer = state.reference_tensor(query.get("reference_id", [None])[0], number("offset", 0), number("limit", 256))
                    elif path == "/api/compare-vector": answer = state.compare_reference(query.get("reference_id", [None])[0], query.get("capture_id", [None])[0], number("event", 0), number("vector", 0), number("offset", 0), number("limit", 256))
                    elif path == "/api/saved": answer = state.store.saved_runs()
                    elif path == "/api/experiment": answer = state._experiment_summary()
                    elif path == "/api/experiment-events": answer = state.experiment_store.events(number("offset", 0), number("limit", 100))
                    elif path == "/api/experiment-tensor": answer = state.experiment_store.tensor(number("event", 0), number("vector", 0), number("offset", 0), number("limit", 256), "raw")
                    elif path == "/api/layer-map": answer = {**state.store.layer_map(
                        forward=number("forward", 0), offset=number("offset", 0), limit=number("limit", 12)),
                        "capture_id": state._capture_id}
                    elif path == "/api/events": answer = state.store.events(
                        number("offset", 0), number("limit", 100), query.get("q", [""])[0],
                        token_position=optional_number("token_position"), forward=optional_number("forward"),
                        stack=query.get("stack", [None])[0])
                    elif path == "/api/vectors": answer = state.store.vectors(number("event", 0), number("offset", 0), number("limit", 100))
                    elif path == "/api/tensor": answer = state.store.tensor(number("event", 0), number("vector", 0), number("offset", 0), number("limit", 256), query.get("view", ["raw"])[0])
                    else:
                        self._send(404, {"error": "Not found"}); return
                self._send(200, answer)
            except (ValueError, OSError, TypeError, KeyError) as exc:
                self._send(400, {"error": str(exc)})
            except Exception:
                self._send(500, {"error": "The local app could not complete this request."})

        def do_POST(self):
            if not self._allowed(api=True): return
            path = urlsplit(self.path).path
            if path not in RESEARCH_POSTS and path not in {"/api/inspect", "/api/load", "/api/demo", "/api/unload", "/api/browse-models", "/api/run", "/api/chat", "/api/lens", "/api/jlens-status", "/api/jlens-fit-start", "/api/jlens-fit-step", "/api/jlens-fit-cancel", "/api/jlens-import", "/api/intervene", "/api/sensitivity", "/api/sensitivity-repeat", "/api/patch-preview", "/api/patch-cross-prompt", "/api/experiment-reserve", "/api/experiment-cancel", "/api/experiment-status", "/api/save", "/api/save-experiment", "/api/open", "/api/clear", "/api/pin-reference", "/api/clear-reference", "/api/download", "/api/cancel-download"}:
                self._send(404, {"error": "Not found"}); return
            if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) != 1:
                self._send(400, {"error": "A single bounded Content-Length is required"}); return
            if self.headers.get_content_type() != "application/json":
                self._send(415, {"error": "Use application/json"}); return
            try:
                length = int(self.headers["Content-Length"])
                if not 0 < length <= MAX_BODY:
                    self._send(413, {"error": "Request body exceeds the limit"}); return
                body = self.rfile.read(length)
                if len(body) != length: raise ValueError("Incomplete request body")
                data = json.loads(body, parse_constant=_reject_constant)
                action = path.rsplit("/", 1)[1]
                # Registry operations must remain available while a model forward
                # holds state.lock; they store no prompts, tensors or results.
                if path in RESEARCH_POSTS:
                    answer = state.research_post(path, data)
                elif action == "experiment-reserve":
                    if type(data) is not dict or set(data) != {"action", "capture_id"}:
                        raise ValueError("Choose an experiment and current capture ID")
                    answer = state.experiment_jobs.reserve(data["action"], data["capture_id"])
                elif action in {"experiment-cancel", "experiment-status"}:
                    if type(data) is not dict or set(data) != {"job_id"}:
                        raise ValueError("Choose the current experiment job ID")
                    answer = (state.experiment_jobs.cancel(data["job_id"]) if action == "experiment-cancel"
                              else state.experiment_jobs.status(data["job_id"]))
                else:
                    lease = None
                    # Claim exactly once before waiting for the model lock so
                    # an already-queued request can still be stopped.
                    if action in EXPERIMENT_ACTIONS and type(data) is dict and "job_id" in data:
                        data = dict(data)
                        job_id = data.pop("job_id")
                        lease = state.experiment_jobs.claim(job_id, action, data.get("capture_id"))
                    try:
                        # One model owner and capture lifecycle at a time.
                        with state.lock:
                            if lease is None:
                                answer = state.post(action, data)
                            else:
                                if not state.experiment_jobs.mark_started(lease):
                                    raise ValueError("Experiment job is no longer active")
                                answer = state.post(action, data, cancel_event=lease.cancel_event)
                    finally:
                        if lease is not None:
                            state.experiment_jobs.release(lease)
                self._send(200, answer)
            except (ValueError, OSError, TypeError, KeyError) as exc:
                self._send(400, {"error": str(exc)})
            except Exception as exc:
                self._send(500, {"error": f"Run failed ({type(exc).__name__}): {exc}. No partial trace was published."})

        def do_OPTIONS(self): self._send(403, {"error": "Cross-origin access is disabled"})

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(description="Local CUDA/CPU model query and full supported-boundary activation inspector")
    parser.add_argument("--port", type=int, default=0, help="Loopback port; zero chooses a free port")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--models-dir", type=Path, help="Optional explicit directory whose immediate checkpoint subfolders appear in settings")
    parser.add_argument("--export-dir", type=Path, default=Path.cwd() / "looking-glass-runs")
    parser.add_argument("--download-dir", type=Path, default=Path.cwd() / "looking-glass-models", help="Managed folder for explicitly requested curated downloads")
    parser.add_argument("--lens-dir", type=Path, default=Path.cwd() / "looking-glass-lenses", help="Folder for fitted Jacobian lenses, one file per model")
    parser.add_argument("--max-model-mib", type=int, default=None, help="Optional parameter-storage cap; default adapts to available host RAM, not peak RAM")
    parser.add_argument("--max-vram-mib", type=int, default=65536, help="Maximum selectable CUDA allocator allowance; not all GPU/driver memory")
    parser.add_argument("--max-trace-mib", type=int, default=512, help="Saved tensor payload cap, not peak RAM")
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535 or (args.max_model_mib is not None and not 1 <= args.max_model_mib <= 16384) or not 1 <= args.max_trace_mib <= 512 or not 1 <= args.max_vram_mib <= 65536:
        parser.error("Invalid port or memory allowance")
    state = AppState(export_root=args.export_dir, models_dir=args.models_dir, download_root=args.download_dir, lens_root=args.lens_dir,
                     max_model_bytes=None if args.max_model_mib is None else args.max_model_mib * 1024**2, max_trace_bytes=args.max_trace_mib * 1024**2,
                     max_vram_bytes=args.max_vram_mib * 1024**2)
    server = create_server(state, args.port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Model Looking Glass: {url}\nCUDA/CPU selection in Settings; local checkpoints; captures stay in CPU RAM until Save.\nPress Ctrl+C here to stop.", flush=True)
    if not args.no_browser: webbrowser.open(url)
    try: server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt: pass
    finally:
        server.server_close()
        with state.lock:
            state.stop_download()
            state.store.clear(); state.experiment_store.clear(); state.reference.clear()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
