"""Load actual local safetensors checkpoints through the app's owning runtime."""
import pytest
import torch

from conftest import FAMILIES, assert_no_hooks
from test_adapter_lifecycle import target


@pytest.mark.parametrize("family", FAMILIES)
def test_runtime_checkpoint_capture_adapter_swap_and_unload(tmp_path, model_factory, tokenizer,
                                                          lora_factory, family):
    from looking_glass.app_runtime import LocalModelRuntime
    from looking_glass.app_storage import TraceStore

    source = model_factory(family)
    checkpoint = tmp_path / "checkpoint"
    source.save_pretrained(checkpoint, safe_serialization=True)
    tokenizer.save_pretrained(checkpoint)
    name, _, width = target(source, family)
    root, _, _ = lora_factory(module=name, out_features=width,
                              config={"fan_in_fan_out": family == "gpt2"})
    runtime = LocalModelRuntime(max_model_bytes=16 * 1024**2)
    settings = {"layers": [0], "max_new_tokens": 1}
    try:
        info = runtime.load(str(checkpoint), device="cpu")
        assert info["family"] == family
        assert_no_hooks(runtime.model)
        encoded = runtime.tokenizer("hello world", return_tensors="pt")
        assert encoded["input_ids"].shape == (1, 2), (type(runtime.tokenizer).__name__, encoded)
        baseline = runtime.run("hello world", settings)
        store = TraceStore(tmp_path / "exports", max_bytes=1024**2)
        store.publish(baseline)
        layer_map = store.layer_map()
        assert layer_map["known_events"] == 3
        assert layer_map["unmapped_events"] == 0
        assert layer_map["total_layers"] == 1
        assert len(layer_map["layers"][0]["nodes"]) == 3
        binding = runtime.capture_binding()
        runtime.load_adapter(str(root), adapter_id="qa")
        assert runtime.capture_binding() is binding
        runtime.activate_adapter("qa", scale=.5)
        assert runtime.capture_binding() is not binding
        runtime.run("hello world", settings)
        assert_no_hooks(runtime.model)
        runtime.activate_adapter(None)
        restored = runtime.run("hello world", settings)
        assert len(baseline["events"]) == len(restored["events"]) > 0
        for a, b in zip(baseline["events"], restored["events"], strict=True):
            torch.testing.assert_close(a.value, b.value, rtol=0, atol=0)
        model = runtime.model
        runtime.unload()
        assert runtime.model is None
        assert runtime.adapter_state()["adapters"] == []
        assert runtime.adapter_state()["active_adapter_id"] is None
        assert_no_hooks(model)
    finally:
        runtime.unload()
