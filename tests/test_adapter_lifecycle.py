"""LoRA arithmetic, state isolation and bounded repeated-swap memory checks."""
import gc
import tracemalloc
import weakref

import pytest
import torch
from torch.nn import functional as F

from conftest import FAMILIES, assert_no_hooks


def target(model, family):
    if family == "gpt2":
        return "transformer.h.0.attn.c_attn", model.transformer.h[0].attn.c_attn, 96
    if family in ("qwen2_5_vl", "qwen3_vl"):
        return "model.language_model.layers.0.self_attn.q_proj", model.model.language_model.layers[0].self_attn.q_proj, 32
    projection = model.model.layers[0].self_attn.q_proj
    return "model.layers.0.self_attn.q_proj", projection, projection.out_features


@pytest.mark.parametrize("family", FAMILIES)
def test_lora_arithmetic_scaling_and_exact_base_restoration(model_factory, lora_factory, family):
    from looking_glass.app_adapters import AdapterManager

    model = model_factory(family)
    module_name, projection, width = target(model, family)
    root, a, b = lora_factory(module=module_name, out_features=width,
                              config={"fan_in_fan_out": family == "gpt2"})
    manager = AdapterManager()
    before = {key: value.clone() for key, value in model.state_dict().items()}
    x = torch.linspace(-1, 1, 3 * 32).reshape(1, 3, 32)
    with torch.inference_mode():
        base = projection(x).clone()
    try:
        manager.load(model, family, str(root), device="cpu", adapter_id="qa")
        assert_no_hooks(model)  # Loading and activating cannot install permanent hooks.
        manager.activate("qa", scale=.5)
        assert_no_hooks(model)
        for scale in (0., .5, 1., -1.):
            with torch.inference_mode(), manager.applied(model, "qa", scale):
                actual = projection(x)
            expected = base + F.linear(F.linear(x, a), b) * (4 / 2) * scale
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            assert_no_hooks(model)
        manager.activate(None)
        with torch.inference_mode():
            torch.testing.assert_close(projection(x), base, rtol=0, atol=0)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    finally:
        manager.clear()
    assert_no_hooks(model)


@pytest.mark.parametrize("family", FAMILIES)
def test_lora_exception_unwinds_hooks(model_factory, lora_factory, input_ids, family, monkeypatch):
    from looking_glass.app_adapters import AdapterManager

    model = model_factory(family)
    module_name, _, width = target(model, family)
    root, _, _ = lora_factory(module=module_name, out_features=width,
                              config={"fan_in_fan_out": family == "gpt2"})
    manager = AdapterManager()
    manager.load(model, family, str(root), device="cpu", adapter_id="qa")

    def fail(*args, **kwargs):
        raise RuntimeError("qa output head failed")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(model.lm_head, "forward", fail)
            with pytest.raises(RuntimeError, match="qa output head failed"):
                with torch.inference_mode(), manager.applied(model, "qa", 1.):
                    model(input_ids=input_ids, use_cache=False)
        assert_no_hooks(model)
        with torch.inference_mode():
            restored = model(input_ids=input_ids, use_cache=False).logits
        assert torch.isfinite(restored).all()
    finally:
        manager.clear()


@pytest.mark.parametrize("scale", [float("nan"), float("inf"), -float("inf")])
def test_lora_nonfinite_scale_rejected(model_factory, lora_factory, scale):
    from looking_glass.app_adapters import AdapterManager

    model = model_factory("qwen2")
    root, _, _ = lora_factory()
    manager = AdapterManager()
    try:
        manager.load(model, "qwen2", str(root), device="cpu", adapter_id="qa")
        with pytest.raises((ValueError, TypeError)):
            manager.activate("qa", scale=scale)
        assert_no_hooks(model)
    finally:
        manager.clear()


@pytest.mark.parametrize("family", ["qwen2_5_vl", "qwen3_vl"])
@pytest.mark.parametrize("legacy_prefix", ["model.layers", "model.model.layers", "language_model.model.layers", "model.language_model.layers"])
def test_qwen_vl_legacy_adapter_paths_resolve(model_factory, lora_factory, family, legacy_prefix):
    from looking_glass.app_adapters import AdapterManager

    model = model_factory(family)
    root, _, _ = lora_factory(module=legacy_prefix + ".0.self_attn.q_proj")
    manager = AdapterManager()
    try:
        manager.load(model, family, str(root), device="cpu", adapter_id="qa")
        with manager.applied(model, "qa", 1.):
            assert model.model.language_model.layers[0].self_attn.q_proj._forward_hooks
        assert_no_hooks(model)
    finally:
        manager.clear()


@pytest.mark.parametrize("case", ["wrong_width", "missing_b", "nonfinite", "unknown_target", "dora", "pickle_only"])
def test_bad_adapter_is_rejected_atomically(model_factory, lora_factory, case, monkeypatch):
    from looking_glass.app_adapters import AdapterManager

    model = model_factory("qwen2")
    good, _, _ = lora_factory(name="good")
    options = {"name": "bad"}
    if case == "wrong_width":
        options["in_features"] = 33
    elif case == "missing_b":
        options["tensors"] = {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(2, 32)}
    elif case == "nonfinite":
        options["tensors"] = {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.full((2, 32), float("nan")),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.ones(32, 2)}
    elif case == "unknown_target":
        options["module"] = "model.layers.99.self_attn.q_proj"
    elif case == "dora":
        options["config"] = {"use_dora": True}
    bad, _, _ = lora_factory(**options)
    if case == "pickle_only":
        (bad / "adapter_model.safetensors").unlink()
        (bad / "adapter_model.bin").write_bytes(b"QA: pickle must never be loaded")

    def reject_pickle(*args, **kwargs):
        pytest.fail("Adapter loader invoked torch.load")

    monkeypatch.setattr(torch, "load", reject_pickle)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    manager = AdapterManager()
    try:
        manager.load(model, "qwen2", str(good), device="cpu", adapter_id="good")
        manager.activate("good", scale=.5)
        previous = manager.state()
        with pytest.raises((ValueError, TypeError, OSError)):
            manager.load(model, "qwen2", str(bad), device="cpu", adapter_id="bad")
        assert manager.state() == previous
        assert_no_hooks(model)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    finally:
        manager.clear()


def test_adapter_cannot_be_applied_to_another_base_instance(model_factory, lora_factory):
    from looking_glass.app_adapters import AdapterManager

    model, other = model_factory("qwen2"), model_factory("qwen2")
    root, _, _ = lora_factory()
    manager = AdapterManager()
    try:
        manager.load(model, "qwen2", str(root), device="cpu", adapter_id="qa")
        with pytest.raises(ValueError, match="another"):
            with manager.applied(other, "qa", 1.):
                pytest.fail("Cross-model adapter was accepted")
        assert_no_hooks(model)
        assert_no_hooks(other)
    finally:
        manager.clear()


def live_tensor_bytes():
    """Count live storage rather than RSS, which includes the allocator's reusable cache."""
    gc.collect()
    storages = {}
    for obj in gc.get_objects():
        if type(obj) in (torch.Tensor, torch.nn.Parameter) and obj.device.type == "cpu":
            storage = obj.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
    return sum(storages.values())


def swap_cycles(model, manager, root, ids, *, count, device):
    for _ in range(count):
        manager.load(model, "qwen2", str(root), device=device, adapter_id="qa-a")
        manager.load(model, "qwen2", str(root), device=device, adapter_id="qa-b")
        for selected in ("qa-a", "qa-b", None):
            manager.activate(selected)
            with torch.inference_mode(), manager.applied(model, selected, 1.):
                output = model(input_ids=ids, use_cache=False)
            output_ref = weakref.ref(output.logits)
            del output
            assert output_ref() is None, "An output tensor survived the scoped forward"
            assert_no_hooks(model)
        manager.unload("qa-a")
        manager.unload("qa-b")
        assert not manager.state()["adapters"]


def test_repeated_swaps_release_cpu_tensors_and_python_state(model_factory, lora_factory, input_ids):
    from looking_glass.app_adapters import AdapterManager

    model = model_factory("qwen2")
    root, _, _ = lora_factory()
    manager = AdapterManager()
    try:
        swap_cycles(model, manager, root, input_ids, count=3, device="cpu")
        tensor_baseline = live_tensor_bytes()
        tracemalloc.start()
        python_baseline = tracemalloc.get_traced_memory()[0]
        swap_cycles(model, manager, root, input_ids, count=64, device="cpu")
        gc.collect()
        python_growth = tracemalloc.get_traced_memory()[0] - python_baseline
        assert live_tensor_bytes() <= tensor_baseline + 4096
        assert python_growth < 2 * 1024**2
    finally:
        tracemalloc.stop()
        manager.clear()


@pytest.mark.cuda
def test_repeated_swaps_release_cuda_allocations(request, model_factory, lora_factory, input_ids):
    if not request.config.getoption("--run-cuda"):
        pytest.skip("Enable optional VRAM check with --run-cuda")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    from looking_glass.app_adapters import AdapterManager

    model = model_factory("qwen2", device="cuda:0")
    root, _, _ = lora_factory()
    ids = input_ids.to("cuda:0")
    manager = AdapterManager()
    try:
        swap_cycles(model, manager, root, ids, count=3, device="cuda:0")
        gc.collect()
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        swap_cycles(model, manager, root, ids, count=64, device="cuda:0")
        gc.collect()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() <= baseline + 4096
        assert_no_hooks(model)
    finally:
        manager.clear()
