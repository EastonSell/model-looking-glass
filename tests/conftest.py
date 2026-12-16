"""Offline, random-weight fixtures. No checkpoints, credentials or downloads needed."""
import gc
import http.client
import ipaddress
import json
import os
import socket
import threading

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import pytest
import torch


FAMILIES = ("gpt2", "llama", "qwen2", "qwen3", "qwen2_5_vl", "qwen3_vl")


def pytest_addoption(parser):
    parser.addoption("--run-cuda", action="store_true", help="Run optional tiny CUDA leak checks")


def pytest_configure(config):
    config.addinivalue_line("markers", "cuda: optional CUDA allocator leak check (--run-cuda)")


@pytest.fixture(scope="session", autouse=True)
def single_threaded_torch():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def offline_only(monkeypatch):
    """Permit the local HTTP test server, fail accidental network access immediately."""
    original = socket.socket.connect

    def connect(sock, address):
        host = address[0]
        try:
            allowed = ipaddress.ip_address(host).is_loopback
        except ValueError:
            allowed = host == "localhost"
        if not allowed:
            raise AssertionError("QA tests must not access external networks")
        return original(sock, address)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setenv("HF_TOKEN", "hf_QA_SYNTHETIC_TOKEN_NOT_A_CREDENTIAL")


def assert_no_hooks(model):
    registries = ("_forward_pre_hooks", "_forward_hooks", "_forward_hooks_with_kwargs",
                  "_forward_pre_hooks_with_kwargs", "_forward_hooks_always_called")
    for path, module in model.named_modules():
        for name in registries:
            assert not getattr(module, name, {}), f"Dangling {name} at {path}"
    global_module = torch.nn.modules.module
    for name in ("_global_forward_hooks", "_global_forward_pre_hooks",
                 "_global_forward_hooks_always_called", "_global_forward_hooks_with_kwargs"):
        assert not getattr(global_module, name, {}), f"Dangling {name}"


@pytest.fixture
def model_factory():
    import transformers as hf

    made = []

    def build(family, device="cpu"):
        common = dict(vocab_size=64, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=64, attention_dropout=0.0,
                      bos_token_id=1, eos_token_id=2, pad_token_id=0)
        if family == "gpt2":
            config = hf.GPT2Config(vocab_size=64, n_positions=64, n_ctx=64, n_embd=32,
                                  n_layer=2, n_head=4, bos_token_id=1, eos_token_id=2,
                                  pad_token_id=0, resid_pdrop=0., embd_pdrop=0., attn_pdrop=0.)
            cls = hf.GPT2LMHeadModel
        elif family == "qwen2_5_vl":
            config = hf.Qwen2_5_VLConfig(
                text_config={**common, "rope_parameters": {"rope_type": "default",
                             "rope_theta": 10000., "mrope_section": [1, 1, 2]}},
                vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=4,
                                   out_hidden_size=32, patch_size=2, temporal_patch_size=1,
                                   spatial_merge_size=2, window_size=8, fullatt_block_indexes=[0]),
                image_token_id=60, video_token_id=61, vision_start_token_id=62,
                vision_end_token_id=63)
            config.text_config._attn_implementation = "eager"
            cls = hf.Qwen2_5_VLForConditionalGeneration
        elif family == "qwen3_vl":
            config = hf.Qwen3VLConfig(
                text_config={**common, "head_dim": 8,
                             "rope_scaling": {"rope_type": "default", "mrope_section": [1, 1, 2]}},
                vision_config=dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2,
                                   out_hidden_size=32, patch_size=4, temporal_patch_size=2,
                                   spatial_merge_size=2, deepstack_visual_indexes=[0]),
                image_token_id=60, video_token_id=61, vision_start_token_id=62,
                vision_end_token_id=63)
            config.text_config._attn_implementation = "eager"
            cls = hf.Qwen3VLForConditionalGeneration
        else:
            prefix = {"llama": "Llama", "qwen2": "Qwen2", "qwen3": "Qwen3"}[family]
            config = getattr(hf, prefix + "Config")(**common)
            cls = getattr(hf, prefix + "ForCausalLM")
        config._attn_implementation = "eager"
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(123)
            model = cls(config).eval().requires_grad_(False).to(device)
        made.append(model)
        assert_no_hooks(model)
        return model

    yield build
    for model in made:
        assert_no_hooks(model)
    made.clear()
    gc.collect()


@pytest.fixture
def tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3,
             "hello": 4, "world": 5, "test": 6}
    vocab.update({f"token_{i}": i for i in range(7, 64)})
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]",
                                   bos_token="[BOS]", eos_token="[EOS]", unk_token="[UNK]",
                                   model_max_length=64)


@pytest.fixture
def input_ids():
    return torch.tensor([[4, 5, 6]], dtype=torch.int64)


@pytest.fixture
def lora_factory(tmp_path):
    from safetensors.torch import save_file

    def write(name="adapter", *, module="model.layers.0.self_attn.q_proj", rank=2,
              in_features=32, out_features=32, alpha=4, tensors=None, config=None):
        root = tmp_path / name
        root.mkdir(parents=True, exist_ok=True)
        generator = torch.Generator().manual_seed(99)
        a = torch.randn(rank, in_features, generator=generator) * .1
        b = torch.randn(out_features, rank, generator=generator) * .1
        weights = tensors if tensors is not None else {
            f"base_model.model.{module}.lora_A.weight": a,
            f"base_model.model.{module}.lora_B.weight": b}
        settings = dict(peft_type="LORA", task_type="CAUSAL_LM", r=rank, lora_alpha=alpha,
                        lora_dropout=0., bias="none", target_modules=[module.rsplit(".", 1)[-1]],
                        base_model_name_or_path="qa/tiny-synthetic")
        settings.update(config or {})
        (root / "adapter_config.json").write_text(json.dumps(settings), encoding="utf-8")
        save_file(weights, str(root / "adapter_model.safetensors"))
        return root, a, b

    return write


@pytest.fixture
def http_app(tmp_path):
    from looking_glass.app import AppState, create_server
    from looking_glass.app_runtime import LocalModelRuntime

    runtime = LocalModelRuntime(max_model_bytes=16 * 1024**2)
    state = AppState(runtime=runtime, export_root=tmp_path / "exports",
                     download_root=tmp_path / "downloads", lens_root=tmp_path / "lenses",
                     max_model_bytes=16 * 1024**2)
    server = create_server(state)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
    thread.start()

    def request(method, path, data=None, *, token=True, headers=None, raw=None):
        connection = http.client.HTTPConnection(*server.server_address, timeout=5)
        request_headers = {"Content-Type": "application/json"}
        if token:
            request_headers["X-MLG-Token"] = state.token if token is True else token
        request_headers.update(headers or {})
        body = raw if raw is not None else (None if data is None else json.dumps(data))
        try:
            connection.request(method, path, body=body, headers=request_headers)
            response = connection.getresponse()
            return response.status, response.read(), dict(response.getheaders())
        finally:
            connection.close()

    try:
        yield state, request
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive(), "HTTP QA server failed to stop"
        runtime.unload()
