"""Explicit Hugging Face fetches and dataset browsing with a Vault-backed token.

The token is resolved server-side (environment, then the AgentHub Vault CLI). It
is sent only to huggingface.co hosts and never returned, logged or stored.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

VAULT_CLI = r"C:\AgentHub\dist\cli.js"
VAULT_HANDLE = "claude-backend"
API_HOSTS = frozenset({"huggingface.co", "datasets-server.huggingface.co"})
MAX_RESPONSE = 32 * 1024**2
MAX_REPORT_FILES = 64
MAX_PAGE = 100
SEARCH_WINDOW = 500  # Rows scanned locally while the hosted search index is unavailable.
FETCH_TIMEOUT = 4 * 60 * 60
PROMPT_CHARACTERS = 65536
PREVIEW_CHARACTERS = 4000
METADATA_CHARACTERS = 1000
MODEL_FILES = ["*.safetensors", "*.safetensors.index.json", "config.json", "generation_config.json",
               "tokenizer*.json", "special_tokens_map.json", "added_tokens.json", "vocab.json", "vocab.txt",
               "merges.txt", "*.model", "chat_template.jinja", "chat_template.json", "preprocessor_config.json",
               "adapter_config.json"]
DATASET_FILES = ["*.parquet", "*.jsonl", "*.json", "*.csv", "README.md"]
_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,127}$")
_STIMULUS_PATH = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,255}\.(?:png|jpg|jpeg|webp|bmp)$", re.IGNORECASE)
_TOKEN = re.compile(r"hf_[A-Za-z0-9]{20,}")
_BEARER = re.compile(r"(?i)(bearer\s+)\S+")

VL_BASE = "Qwen/Qwen2.5-VL-3B-Instruct"
VL3_BASE = "Qwen/Qwen3-VL-4B-Instruct"
CONLANG = "EastonS/qwen3-1.7b-conlang"
WELFARE = "EastonS/welfare-distillation-research-artifacts"
TRACES = "EastonS/conlang-reasoning-traces"
_secrets = set()  # Resolved tokens, retained only so redact() can remove them.


def redact(text):
    """Remove any known or token-shaped credential from text leaving the process."""
    text = str(text)
    known = _secrets | {os.environ.get(name, "") for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
    for secret in sorted((s.strip() for s in known if s and len(s.strip()) >= 8), key=len, reverse=True):
        text = text.replace(secret, "[redacted]")
    return _BEARER.sub(r"\1[redacted]", _TOKEN.sub("[redacted]", text))


def _vault_token():
    cli = Path(os.environ.get("AGENTHUB_CLI") or VAULT_CLI)
    if not cli.is_file():
        return None
    try:
        done = subprocess.run(["node", str(cli), "vault-get", "global", "HF_TOKEN", VAULT_HANDLE, "--reason",
                               "Model Looking Glass HF bridge"], capture_output=True, timeout=20, check=False,
                              stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        credential = json.loads(done.stdout.decode("utf-8")).get("credential") or {}
        # masked_preview also starts with hf_, so read only the value field.
        value = credential.get("value")
    except (OSError, ValueError, AttributeError, subprocess.SubprocessError):
        return None
    return value.strip() if type(value) is str and value.strip() else None


def _repo(value):
    if type(value) is not str or not _REPO.match(value) or ".." in value:
        raise ValueError("repo_id must look like owner/name")
    return value


def _subfolder(value):
    if value in (None, ""):
        return None
    if type(value) is not str or len(value) > 256 or any(not _NAME.match(p) or ".." in p for p in value.split("/")):
        raise ValueError("subfolder must be a relative repository folder without traversal")
    return value


def _name(value, label):
    if value in (None, ""):
        return None
    if type(value) is not str or not _NAME.match(value) or ".." in value:
        raise ValueError(f"{label} contains unsupported characters")
    return value


def _clip(value, limit):
    return value if len(value) <= limit else value[:limit] + "…"


class _Redirect(HTTPRedirectHandler):
    """Follow HTTPS redirects, but never forward the token to another host."""
    max_redirections = 5

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        host = target.hostname or ""
        if target.scheme != "https" or not (host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co"))):
            raise ValueError("Hugging Face redirected outside its official hosts")
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and host != urlsplit(req.full_url).hostname:
            new.remove_header("Authorization")
        return new


class HFStatusError(ValueError):
    """An HTTP error status from Hugging Face, with text that is safe to show."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def http_get(url, token=None):
    """Bounded GET to an official host.  Raises ValueError with safe text only."""
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname not in API_HOSTS:
        raise ValueError("only official Hugging Face hosts are allowed")
    headers = {"User-Agent": "model-looking-glass/1"}
    if token:
        headers["Authorization"] = "Bearer " + token
    try:
        with build_opener(ProxyHandler({}), _Redirect()).open(Request(url, headers=headers), timeout=30) as response:
            body = response.read(MAX_RESPONSE + 1)
    except HTTPError as error:
        code = error.code
        error.close()
        reason = {401: "access denied; check HF_TOKEN in the Vault", 403: "access denied; check HF_TOKEN in the Vault",
                  404: "not found (or private without access)", 429: "rate limited; retry later",
                  503: "temporarily unavailable; dataset search may still be building its index, so retry shortly"}.get(code, "request failed")
        raise HFStatusError(code, f"Hugging Face returned HTTP {code}: {reason}") from None
    except (URLError, OSError):
        raise ValueError("Hugging Face could not be reached; check connectivity") from None
    if len(body) > MAX_RESPONSE:
        raise ValueError("Hugging Face response exceeds the 32 MiB limit")
    return body


def _snapshot(request, token):
    env = {k: v for k, v in os.environ.items() if k not in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
    env.update(HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="0")
    if token:
        env["HF_TOKEN"] = token
    root = str(Path(__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (root, env.get("PYTHONPATH")) if p)
    try:
        done = subprocess.run([sys.executable, "-m", "looking_glass.hf_fetch_worker"], input=json.dumps(request).encode(),
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, timeout=FETCH_TIMEOUT,
                              check=False, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        answer = json.loads(done.stdout.decode("utf-8", "replace").strip().splitlines()[-1])
    except subprocess.TimeoutExpired:
        raise ValueError("Hugging Face download timed out; retry to resume") from None
    except (OSError, ValueError, IndexError):
        raise ValueError("Hugging Face download worker failed") from None
    if "path" not in answer:
        status = f", HTTP {answer['status']}" if type(answer.get("status")) is int else ""
        raise ValueError(f"Hugging Face download failed ({answer.get('error', 'unknown error')}{status}); check the repo, "
                         "revision and Vault token access")
    return answer["path"]


def _adapter(repo_id, subfolder, label, base, *, supported=True, reason=None):
    row = {"repo_id": repo_id, "repo_type": "dataset" if repo_id == WELFARE else "model", "subfolder": subfolder,
           "label": label, "kind": "lora_adapter", "base_model": base, "supported": supported,
           "family": {VL_BASE: "qwen2_5_vl", VL3_BASE: "qwen3_vl"}.get(base, "qwen3" if supported else None)}
    return {**row, "reason": reason} if reason else row


def _presets():
    models = [
        {"repo_id": CONLANG, "label": "Qwen3 1.7B conlang (merged)", "family": "qwen3", "base_model": "Qwen/Qwen3-1.7B"},
        {"repo_id": "Qwen/Qwen3-1.7B", "label": "Qwen3 1.7B (base of the conlang LoRA)", "family": "qwen3"},
        {"repo_id": VL_BASE, "label": "Qwen2.5-VL 3B Instruct (base of the state LoRAs)", "family": "qwen2_5_vl",
         "description": "Text decoder + optional Qwen2.5-VL image/visual-token tracing"},
        {"repo_id": VL3_BASE, "label": "Qwen3-VL 4B Instruct (base of safetyv3 dysphoric/neutral LoRAs)", "family": "qwen3_vl",
         "description": "Text decoder only (bfloat16 within 16 GB VRAM); Qwen3-VL image-token tracing is separate"},
    ]
    adapters = [
        _adapter("EastonS/Qwen2.5-VL-3B-Instruct-euphoric-state-lora", None, "Euphoric state LoRA", VL_BASE),
        _adapter("EastonS/Qwen2.5-VL-3B-Instruct-dysphoric-state-lora", None, "Dysphoric state LoRA", VL_BASE),
        _adapter(CONLANG, "lora-adapter", "Conlang SFT LoRA", "Qwen/Qwen3-1.7B"),
        _adapter(CONLANG, "rl-adapter", "Conlang RL LoRA", CONLANG),
    ]
    for name in ("euphdistill_adapter", "dysphdistill_adapter", "drugpref_adapter", "safety_adapter",
                 "safetyv3_adapter_euphoric", "safetyv3_adapter_dysphoric", "safetyv3_adapter_neutral",
                 "valence_adapter_subtle_g4", "valence_adapter_mild_g4", "valence_adapter_strong_g4"):
        is_vl3 = name in ("safetyv3_adapter_dysphoric", "safetyv3_adapter_neutral")
        adapters.append(_adapter(WELFARE, "adapters/" + name, "Welfare: " + name.replace("_", " "),
                                 VL3_BASE if is_vl3 else VL_BASE, supported=True))
    datasets = [{"repo_id": TRACES, "config": c, "split": s, "label": f"Conlang traces: {c}"}
                for c, s in (("solved", "train"), ("solved", "test"), ("attempts", "train"), ("attempts", "test"))]
    datasets += [{"repo_id": WELFARE, "config": c, "split": "train", "label": f"Welfare artifacts: {c}"}
                 for c in ("generations", "reports", "drugs")]
    for row in models:
        row.update(kind="checkpoint", repo_type="model", supported=True)
    return models, adapters, datasets


def _json_text(value, limit):
    return _clip(value if type(value) is str else json.dumps(value, ensure_ascii=False), limit)


def _first(row, names):
    for name in names:
        value = row.get(name)
        if type(value) is str and value.strip():
            return name, value
    return None, None


def dataset_item(row, index):
    """Normalize one dataset row to the UI contract with bounded text."""
    used = set()
    name, prompt = _first(row, ("prompt", "question", "instruction", "input", "text"))
    if prompt is None:
        for name in ("messages", "conversations"):
            users = [m.get("content") or m.get("value") for m in row.get(name) or [] if type(m) is dict
                     and m.get("role", m.get("from")) in ("user", "human")] if type(row.get(name)) is list else []
            if users and type(users[0]) is str:
                prompt = users[0]
                break
    used.add(name)
    item_id = next((str(row[k]) for k in ("id", "puzzle_id", "question_id", "name") if row.get(k) is not None), str(index))
    item = {"id": item_id, "title": _clip(row["title"] if type(row.get("title")) is str else
            " · ".join(dict.fromkeys([item_id, *(str(row[k]) for k in ("mode", "direction") if row.get(k))])), 200),
            "prompt": _clip(prompt or "", PROMPT_CHARACTERS)}
    for target, names in (("expected_answer", ("answers", "answer", "expected_answer", "target")),
                          ("reasoning_preview", ("reasoning", "thinking")),
                          ("response_preview", ("response", "completion", "output", "generation"))):
        for key in names:
            if key not in used and row.get(key) not in (None, "", []):
                item[target] = _json_text(row[key], PREVIEW_CHARACTERS)
                used.add(key)
                break
    item["metadata"] = {str(k)[:100]: (v if v is None or type(v) in (bool, int, float) else _json_text(v, METADATA_CHARACTERS))
                        for k, v in list(row.items())[:40] if k not in used and k != "title"}
    return item


def _contains(value, needle):
    """Case-insensitive search over every value (not key) of a row."""
    if type(value) in (dict, list):
        return any(_contains(child, needle) for child in (value.values() if type(value) is dict else value))
    return value is not None and needle in str(value).casefold()


def _page_rows(page, offset, limit):
    """(indexed rows, dataset size or None) of one datasets-server page."""
    total = page.get("num_rows_total")
    return ([(r.get("row_idx", offset + i), r["row"]) for i, r in enumerate(page.get("rows", [])[:limit])
             if type(r.get("row")) is dict], total if type(total) is int else None)


def _prompt_rows(value, source, trail=()):
    """Every nested object holding a text prompt in a report file."""
    if type(value) is dict:
        if type(value.get("prompt")) is str:
            yield {"title": f"{'/'.join(t for t in trail if t != 'generations') or 'prompt'} · {Path(source).stem}",
                   "source": source, "cell": "/".join(trail), **value}
            return
        for key, child in value.items():
            yield from _prompt_rows(child, source, trail + (str(key),))
    elif type(value) is list:
        for child in value:
            yield from _prompt_rows(child, source, trail)


class HFBridge:
    def __init__(self, *, get=http_get, snapshot=_snapshot, vault=_vault_token, environ=os.environ):
        self._get, self._snapshot, self._vault, self._environ = get, snapshot, vault, environ
        self._token, self._checked = None, None
        self._token_lock, self._fetch_lock, self._cache_lock = threading.Lock(), threading.Lock(), threading.Lock()
        self._paths, self._files = {}, {}

    def token(self):
        value = (self._environ.get("HF_TOKEN") or "").strip()
        if not value:
            with self._token_lock:
                if self._token is None and (self._checked is None or time.monotonic() - self._checked > 60):
                    self._token, self._checked = self._vault(), time.monotonic()
                value = self._token
        if value:
            _secrets.add(value)
        return value or None

    def presets(self):
        models, adapters, datasets = _presets()
        for row in models + adapters:
            local = self._paths.get((row["repo_id"], row.get("subfolder")))
            if local:
                row["local_path"] = local
        return {"vault_token_configured": self.token() is not None, "models": models, "adapters": adapters, "datasets": datasets}

    def fetch(self, data):
        if type(data) is not dict or set(data) - {"repo_id", "repo_type", "subfolder", "revision"}:
            raise ValueError("Fetch takes repo_id, repo_type, subfolder and revision only")
        repo_id, subfolder = _repo(data.get("repo_id")), _subfolder(data.get("subfolder"))
        revision = _name(data.get("revision"), "revision")
        repo_type = data.get("repo_type") or "model"
        if repo_type not in ("model", "dataset"):
            raise ValueError("repo_type must be model or dataset")
        # The research adapters live in a dataset repo; pickers may not say so.
        if repo_id == WELFARE:
            repo_type = "dataset"
        patterns = MODEL_FILES if subfolder or repo_type == "model" else DATASET_FILES
        # A bare pattern also matches nested files in huggingface_hub, so root
        # checkpoints exclude subfolders explicitly.
        request = {"repo_id": repo_id, "repo_type": repo_type, "revision": revision,
                   "allow_patterns": [f"{subfolder}/{p}" for p in patterns] if subfolder else patterns,
                   "ignore_patterns": ["*/*"] if repo_type == "model" and not subfolder else None}
        if not self._fetch_lock.acquire(blocking=False):
            raise ValueError("Another Hugging Face fetch is running; wait for it to finish")
        try:
            path = Path(self._snapshot(request, self.token()))
        finally:
            self._fetch_lock.release()
        path = path / subfolder if subfolder else path
        if not path.is_dir():
            raise ValueError("The requested repository folder does not exist or has no supported files")
        return self._describe(path, repo_id, repo_type, subfolder)

    def _describe(self, path, repo_id, repo_type, subfolder):
        from .app_runtime import _json
        files = [p for p in path.rglob("*") if p.is_file()]
        answer = {"path": str(path), "repo_id": repo_id, "repo_type": repo_type, "subfolder": subfolder, "files_count": len(files)}
        if (path / "adapter_config.json").is_file():
            config = _json(path / "adapter_config.json")
            answer.update(kind="lora_adapter", base_model_name_or_path=config.get("base_model_name_or_path"))
        elif (path / "config.json").is_file():
            answer.update(kind="checkpoint", family=_json(path / "config.json").get("model_type"))
        elif repo_type == "dataset" and not subfolder and files:
            answer["kind"] = "dataset"
        else:
            raise ValueError("No supported checkpoint, LoRA adapter or dataset files were found there")
        self._paths[(repo_id, subfolder)] = str(path)
        return answer

    def resolve_adapter(self, path_or_repo, subfolder=None):
        """Return (local folder, repo_id or None) for a local path or a Hub repo."""
        if type(path_or_repo) is not str or not path_or_repo.strip() or len(path_or_repo) > 4096:
            raise ValueError("path_or_repo must be a local adapter folder or owner/name")
        subfolder = _subfolder(subfolder)
        local = Path(path_or_repo).expanduser()
        if local.is_dir():
            path = (local / subfolder if subfolder else local).resolve(strict=True)
            repo = next((key[0] for key, value in self._paths.items() if Path(value) == path), None)
            return str(path), repo
        if not _REPO.match(path_or_repo):
            raise ValueError("Adapter folder does not exist, and the value is not a Hugging Face owner/name")
        return self.fetch({"repo_id": path_or_repo, "subfolder": subfolder})["path"], path_or_repo

    def _api(self, endpoint, **query):
        value = json.loads(self._get(f"https://datasets-server.huggingface.co/{endpoint}?{urlencode(query)}", self.token()))
        if type(value) is not dict:
            raise ValueError("Unexpected Hugging Face dataset response")
        return value

    def _window_search(self, dataset, config, split, needle):
        """Filter the first SEARCH_WINDOW rows locally: (matches, rows scanned, dataset size or None)."""
        matches, scanned, total = [], 0, None
        while scanned < SEARCH_WINDOW:
            length = min(MAX_PAGE, SEARCH_WINDOW - scanned)
            page = self._api("rows", dataset=dataset, config=config, split=split, offset=scanned, length=length)
            rows, total = _page_rows(page, scanned, length)
            matches += [(i, row) for i, row in rows if _contains(row, needle)]
            scanned += len(rows)
            if len(rows) < length or scanned == total:
                break
        return matches, scanned, total

    def _welfare_rows(self, config):
        with self._cache_lock:
            if config not in self._files:
                base = f"https://huggingface.co/datasets/{WELFARE}/resolve/main/"
                if config == "drugs":
                    raw = self._get(base + "drugs/index.jsonl", self.token()).decode("utf-8")
                    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
                else:
                    info = json.loads(self._get(f"https://huggingface.co/api/datasets/{WELFARE}", self.token()))
                    names = [s["rfilename"] for s in info.get("siblings", []) if s.get("rfilename", "").startswith("reports/")
                             and s["rfilename"].endswith(".json")][:MAX_REPORT_FILES]
                    if config == "generations":
                        # Judged files repeat the same generations with scores added.
                        names = [n for n in names if "generations" in n or "judged" in n]
                    rows = []
                    for name in names:
                        value = json.loads(self._get(base + quote(name), self.token()))
                        if config == "generations":
                            rows += _prompt_rows(value, name)
                        else:
                            rows.append({"id": name, "title": name.removeprefix("reports/"),
                                         **(value if type(value) is dict else {"value": value})})
                self._files[config] = rows
            return self._files[config]

    def fetch_stimulus_image(self, data):
        """Download and validate one bounded stimulus image from a curated HF dataset repo."""
        from .qwen_trace import MAX_IMAGE_BYTES, read_bounded_image_bytes

        if type(data) is not dict or set(data) - {"repo_id", "filename", "revision"}:
            raise ValueError("fetch_stimulus_image takes repo_id, filename and optional revision only")
        repo_id = _repo(data.get("repo_id"))
        filename = data.get("filename")
        revision = _name(data.get("revision"), "revision") or "main"
        if (type(filename) is not str or not _STIMULUS_PATH.match(filename)
                or ".." in filename.split("/") or filename.startswith("/")):
            raise ValueError("filename must be a relative PNG/JPEG/WEBP/BMP path without traversal")
        url = f"https://huggingface.co/datasets/{repo_id}/resolve/{quote(revision)}/{quote(filename)}"
        raw = self._get(url, self.token())
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError(f"stimulus image exceeds the {MAX_IMAGE_BYTES}-byte limit")
        validated_bytes, metadata = read_bounded_image_bytes(raw)
        return {
            "repo_id": repo_id,
            "revision": revision,
            "filename": filename,
            "bytes": validated_bytes,
            "metadata": {**metadata, "source": f"hf://datasets/{repo_id}/{filename}@{revision}"},
        }

    def dataset(self, repo_id, config=None, split=None, offset=0, limit=20, q=None):
        repo_id, config, split = _repo(repo_id), _name(config, "config"), _name(split, "split")
        if type(offset) is not int or not 0 <= offset <= 10**9 or type(limit) is not int or not 1 <= limit <= MAX_PAGE:
            raise ValueError(f"offset must be nonnegative and limit 1 to {MAX_PAGE}")
        q = (q or "").strip()
        if len(q) > 200:
            raise ValueError("search text must be at most 200 characters")
        extra = {}
        if repo_id == WELFARE:
            config, split = config if config not in (None, "default") else "generations", "train"
            if config not in ("generations", "reports", "drugs"):
                raise ValueError("Choose config generations, reports or drugs for this dataset")
            rows = list(enumerate(self._welfare_rows(config)))
            if q:
                rows = [(i, r) for i, r in rows if q.casefold() in json.dumps(r, ensure_ascii=False).casefold()]
            total, rows = len(rows), rows[offset:offset + limit]
        else:
            if config is None or split is None:
                splits = [s for s in self._api("splits", dataset=repo_id).get("splits", [])
                          if config in (None, s.get("config")) and split in (None, s.get("split"))]
                if not splits:
                    raise ValueError("No matching dataset config and split")
                config, split = splits[0]["config"], splits[0]["split"]
            query = dict(dataset=repo_id, config=config, split=split, offset=offset, length=limit)
            try:
                page = self._api("search", query=q, **query) if q else self._api("rows", **query)
            except HFStatusError as error:
                if not q or error.code != 503:
                    raise
                matches, scanned, size = self._window_search(repo_id, config, split, q.casefold())
                total, rows = len(matches), matches[offset:offset + limit]
                # total counts matches inside the scanned window, not the whole dataset.
                extra = {"search_mode": "local_window_fallback", "scanned_rows": scanned, "dataset_rows": size,
                         "search_complete": None if size is None else scanned >= size}
            else:
                rows, total = _page_rows(page, offset, limit)
                total = offset + len(rows) if total is None else total
        return {"repo_id": repo_id, "config": config, "split": split, "total": total, "offset": offset, "limit": limit, **extra,
                "items": [dataset_item(row, index) for index, row in rows]}
