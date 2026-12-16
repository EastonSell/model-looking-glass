"""Independent dense NumPy oracles for the bounded residual-writer diagnostic."""
import copy
import json

import numpy as np
import pytest
import torch

from looking_glass import residual_writer_projection as projection
from test_readout_rotation import provenance


def run(a, b, f, **options):
    width = b.shape[0]
    sp, _ = provenance(width, outputs=list(range(f.shape[0])), scope=(
        "full_output" if f.shape[0] == width else "selected_output_approximation"))
    wp = dict(model_fingerprint=sp["model_fingerprint"], adapter_fingerprint="synthetic-adapter",
              module_path="model.layers.2.mlp.down_proj")
    options = {"writer_provenance": wp, "sensitivity_provenance": sp, "source_layer": 2, **options}
    return projection.project_residual_writer(a, b, f, **options)


def samples(n):
    return dict(sample_ids=[f"s{i}" for i in range(n)], sample_weights=[1.] * n,
                sample_set_hash="ordered-input-token-hash",
                measurement="condition base; module inputs x; dh=adapter-minus-base block delta")


def dense_metric(w, f, cutoffs):
    g = f.T @ f
    e, v = np.linalg.eigh(g)
    # G's ambient eigensolver can turn the known implicit null directions of
    # rectangular F into tiny positive eigenvalues. Do not count those at c=0.
    e[:max(0, f.shape[1] - f.shape[0])] = 0.
    denominator = np.sum(w * w)
    if not denominator:
        return None, [None] * len(cutoffs)
    sensitivity = np.trace(w.T @ g @ w) / denominator
    fractions = [np.sum((v[:, e > c * e[-1]].T @ w) ** 2) / denominator for c in cutoffs]
    return sensitivity, fractions


@pytest.mark.parametrize("module", ["mlp.down_proj", "self_attn.o_proj"])
@pytest.mark.parametrize("scale", [1., -2., .01])
def test_random_rectangular_factors_match_independent_dense_oracles(module, scale):
    rng = np.random.default_rng(37)
    a, b, f, h, dh = [torch.from_numpy(rng.normal(size=shape))
                       for shape in ((3, 7), (6, 3), (4, 6), (5, 7), (5, 6))]
    sp, _ = provenance(6, prompts=2, outputs=[0, 3], scope="selected_output_approximation")
    sp["prompt_weights"], sp["output_weights"] = [3., 1.], [.5, 2.]
    f *= torch.tensor([.75 * .5, .75 * 2., .25 * .5, .25 * 2.]).double().sqrt()[:, None]
    metadata = samples(5)
    metadata["sample_weights"] = [1., 2., 3., 4., 5.]
    weights = torch.arange(1., 6., dtype=torch.float64).sqrt() / np.sqrt(15.)
    h, dh = h * weights[:, None], dh * weights[:, None]
    cutoffs = [0., 1e-8, .1, .5]
    answer = run(a, b, f, multiplier=.7, scale=scale, relative_cutoffs=cutoffs,
                 sensitivity_provenance=sp, input_factor=h, captured_dh_factor=dh,
                 sample_provenance=metadata, writer_provenance=dict(
                     model_fingerprint=sp["model_fingerprint"], adapter_fingerprint="a-hash",
                     module_path=f"model.layers.2.{module}"))
    w = .7 * scale * (b.numpy() @ a.numpy())
    for key, matrix in (("isotropic", w), ("input_weighted", w @ h.numpy().T), ("empirical_dh", dh.numpy().T)):
        energy, fractions = dense_metric(matrix, f.numpy(), cutoffs)
        result = answer[key]
        assert result["energy_denominator"] == pytest.approx(np.sum(matrix ** 2), rel=2e-13)
        assert result["normalized_sensitivity_energy"] == pytest.approx(energy, rel=2e-13)
        for point, fraction in zip(result["curves"], fractions):
            assert point["active_energy_fraction"] == pytest.approx(fraction, abs=2e-14)
            assert point["low_sensitivity_energy_fraction"] == pytest.approx(1. - fraction, abs=2e-14)
    assert answer["behavioral_verification"] == "not_evaluated"
    assert ("MLP_transport_omitted" in answer["projection_scope"]) == (module == "self_attn.o_proj")
    json.dumps(answer, allow_nan=False)


def test_prompt_gating_changes_covariance_projection_and_matches_direct_dh():
    # Isotropic W writes equally into the active first axis and null second axis.
    a = torch.eye(2, dtype=torch.float64)
    b = torch.tensor([[1., 0.], [0., 1.], [0., 0.], [0., 0.]], dtype=torch.float64)
    f = torch.tensor([[3., 0., 0., 0.]], dtype=torch.float64)
    h = torch.tensor([[0., 1.]], dtype=torch.float64)
    dh = (b @ a @ h.T).T
    answer = run(a, b, f, input_factor=h, captured_dh_factor=dh, sample_provenance=samples(1),
                 relative_cutoffs=[1e-8])
    assert answer["isotropic"]["normalized_sensitivity_energy"] == 4.5
    assert answer["isotropic"]["curves"][0]["low_sensitivity_energy_fraction"] == .5
    assert answer["input_weighted"]["normalized_sensitivity_energy"] == 0.
    assert answer["input_weighted"]["curves"][0]["low_sensitivity_energy_fraction"] == 1.
    assert answer["empirical_comparison"][0]["empirical_minus_isotropic_low_sensitivity_fraction"] == .5
    assert answer["empirical_comparison"][0]["empirical_minus_input_weighted_low_sensitivity_fraction"] == 0.


@pytest.mark.parametrize("case", ["A", "B", "scale", "multiplier", "covariance", "capture"])
def test_zero_energy_returns_explicit_nulls(case):
    a, b, f = torch.eye(2).double(), torch.eye(4, 2).double(), torch.eye(4).double()
    h, dh = torch.eye(2).double(), torch.eye(2, 4).double()
    options = dict(input_factor=h, captured_dh_factor=dh, sample_provenance=samples(2))
    if case == "A":
        a.zero_()
    elif case == "B":
        b.zero_()
    elif case in ("scale", "multiplier"):
        options[case] = 0.
    elif case == "covariance":
        h.zero_()
    else:
        dh.zero_()
    result = run(a, b, f, **options)
    key = "empirical_dh" if case == "capture" else "input_weighted" if case == "covariance" else "isotropic"
    assert result[key]["energy_denominator"] == 0.
    assert result[key]["normalized_sensitivity_energy"] is None
    assert result[key]["undefined_reason"] == "zero_energy"
    assert all(c["active_energy_fraction"] is c["low_sensitivity_energy_fraction"] is None
               for c in result[key]["curves"])


def test_zero_sensitivity_is_defined_for_nonzero_update_and_tail_includes_implicit_null():
    a, b = torch.eye(2).double(), torch.eye(8, 2).double()
    result = run(a, b, torch.zeros(1, 8).double())
    assert result["implicit_zero_eigenvalues"] == 7
    assert result["isotropic"]["normalized_sensitivity_energy"] == 0.
    assert all(c["supported_rank"] == 0 and c["low_sensitivity_energy_fraction"] == 1.
               for c in result["isotropic"]["curves"])


def test_exact_factor_cancellation_cannot_report_an_arbitrary_orientation():
    a = torch.tensor([[1., 2., 3.], [1., 2., 3.]], dtype=torch.float64)
    b = torch.tensor([[1., -1.], [2., -2.], [3., -3.], [4., -4.]], dtype=torch.float64)
    assert np.sum((b.numpy() @ a.numpy()) ** 2) == 0.
    metric = run(a, b, torch.eye(4).double())["isotropic"]
    assert metric["normalized_sensitivity_energy"] is None
    assert metric["undefined_reason"] in ("zero_energy", "below_numerical_resolution")


@pytest.mark.parametrize("factor_gauge", [1e-150, 1., 1e150])
@pytest.mark.parametrize("scale", [1e-60, 1e60])
def test_small_updates_and_reciprocal_factor_gauges_keep_defined_ratios(factor_gauge, scale):
    a = torch.eye(2).double() * factor_gauge
    b = torch.eye(4, 2).double() / factor_gauge
    metric = run(a, b, torch.diag(torch.tensor([3., 2., 1., 0.])).double(), scale=scale)["isotropic"]
    assert metric["undefined_reason"] is None
    assert metric["normalized_sensitivity_energy"] == pytest.approx(6.5)
    assert metric["energy_denominator"] == pytest.approx(2. * scale ** 2, rel=1e-13, abs=0.)


@pytest.mark.parametrize("factor", ["update", "sensitivity", "covariance", "capture"])
def test_unrepresentable_energy_fails_explicitly(factor):
    a, b, f = torch.eye(2).double(), torch.eye(4, 2).double(), torch.eye(4).double()
    options = {}
    if factor == "update":
        options["scale"] = 1e200
    elif factor == "sensitivity":
        f *= 1e200
    else:
        options["sample_provenance"] = samples(2)
        options["input_factor" if factor == "covariance" else "captured_dh_factor"] = torch.ones(
            2, 2 if factor == "covariance" else 4).double() * 1e200
    with pytest.raises(ValueError, match="float64 range"):
        run(a, b, f, **options)


@pytest.mark.parametrize("prefix", ["", "model.", "model.language_model.", "model.language_model.model.",
                                  "base_model.model.model."])
def test_standard_decoder_prefixes_and_adapted_lens_identity_are_recorded(prefix):
    _, sp = provenance(4)
    wp = dict(model_fingerprint=sp["model_fingerprint"], adapter_fingerprint="writer-weights",
              module_path=prefix + "layers.2.self_attn.o_proj")
    result = run(torch.eye(2).double(), torch.eye(4, 2).double(), torch.eye(4).double(),
                 writer_provenance=wp, sensitivity_provenance=sp)
    assert result["sensitivity_provenance"]["condition"] == sp["condition"]
    assert result["writer_provenance"]["adapter_fingerprint"] == "writer-weights"


@pytest.mark.parametrize("bounds", [[0, 1], [1, 3], [0, 3]])
def test_singular_rank_slice_matches_dense_truncation(bounds):
    rng = np.random.default_rng(700)
    a, b, f = [torch.from_numpy(rng.normal(size=shape)) for shape in ((3, 7), (5, 3), (3, 5))]
    result = run(a, b, f, rank_slice=bounds, scale=-2.)
    u, s, vh = np.linalg.svd(-2. * b.numpy() @ a.numpy(), full_matrices=False)
    part = slice(*bounds)
    w = (u[:, part] * s[part]) @ vh[part]
    expected, _ = dense_metric(w, f.numpy(), result["relative_cutoffs"])
    assert result["rank_slice"] == bounds
    assert result["isotropic"]["energy_denominator"] == pytest.approx(np.sum(w * w))
    assert result["isotropic"]["normalized_sensitivity_energy"] == pytest.approx(expected)


def test_precision_and_cutoff_curve_retains_every_point_including_tied_cluster():
    f = torch.diag(torch.tensor([3., 3., 1., 0.], dtype=torch.float64))
    result = run(torch.eye(2).double(), torch.eye(4, 2).double(), f,
                 relative_cutoffs=[0., 1e-8, 1. / 9., .9])
    assert [p["supported_rank"] for p in result["isotropic"]["curves"]] == [3, 3, 2, 2]
    assert all(p["active_energy_fraction"] == pytest.approx(1.) for p in result["isotropic"]["curves"])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_float_factors_are_copied_and_measured_in_float64(dtype):
    a, b, f = torch.eye(2).to(dtype), torch.eye(4, 2).to(dtype), torch.diag(torch.tensor([3., 2., 1., 0.])).to(dtype)
    result = run(a, b, f)
    assert result["isotropic"]["normalized_sensitivity_energy"] == pytest.approx(6.5)


@pytest.mark.parametrize("failure", [False, True])
def test_inputs_grad_buffers_and_metadata_preserved(monkeypatch, failure):
    a, b, f = torch.eye(2).double(), torch.eye(4, 2).double(), torch.eye(4).double()
    h, dh = torch.eye(2).double(), torch.eye(2, 4).double()
    tensors = [a, b, f, h, dh]
    for tensor in tensors:
        tensor.requires_grad_()
        tensor.grad = torch.ones_like(tensor)
    before = [t.detach().clone() for t in tensors]
    gradients = [t.grad for t in tensors]
    sp, _ = provenance(4)
    metadata = samples(2)
    saved = copy.deepcopy((sp, metadata))
    if failure:
        def fail(*args, **kwargs):
            raise RuntimeError("injected SVD failure")
        monkeypatch.setattr(torch.linalg, "svd", fail)
        with pytest.raises(RuntimeError, match="injected"):
            run(a, b, f, sensitivity_provenance=sp, input_factor=h, captured_dh_factor=dh,
                sample_provenance=metadata)
    else:
        run(a, b, f, sensitivity_provenance=sp, input_factor=h, captured_dh_factor=dh,
            sample_provenance=metadata)
    for tensor, prior, gradient in zip(tensors, before, gradients):
        torch.testing.assert_close(tensor.detach(), prior, rtol=0, atol=0)
        assert tensor.grad is gradient and bool((tensor.grad == 1.).all()) and tensor.requires_grad
    assert (sp, metadata) == saved


def test_no_ambient_square_update_covariance_or_projector_is_materialized():
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten

    class NoDense(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            leaves, _ = tree_flatten(result)
            assert all(not torch.is_tensor(t) or tuple(t.shape) not in ((1024, 1024), (1024, 2048), (2048, 2048))
                       for t in leaves)
            return result

    a, b, f = torch.zeros(2, 2048).double(), torch.zeros(1024, 2).double(), torch.zeros(3, 1024).double()
    a[:, :2], b[:2], f[:, :3] = torch.eye(2), torch.eye(2), torch.eye(3)
    h, dh = torch.zeros(4, 2048).double(), torch.zeros(4, 1024).double()
    h[:, 0], dh[:, 0] = 1., 1.
    with NoDense():
        answer = run(a, b, f, input_factor=h, captured_dh_factor=dh, sample_provenance=samples(4))
    assert answer["isotropic"]["normalized_sensitivity_energy"] == 1.


@pytest.mark.parametrize("case", ["input_side", "mlp_o_proj", "vision", "layer", "base_identity", "A_B",
    "width", "scope", "nan", "complex", "int", "rank", "cutoff", "scale", "slice", "samples", "H_width",
    "D_width", "zero_sample", "zero_F", "budget", "rows"])
def test_invalid_inputs_preflight_before_decomposition(monkeypatch, case):
    a, b, f = torch.eye(2).double(), torch.eye(4, 2).double(), torch.eye(4).double()
    sp, _ = provenance(4)
    wp = dict(model_fingerprint=sp["model_fingerprint"], adapter_fingerprint="weights", module_path="model.layers.2.mlp.down_proj")
    options = dict(writer_provenance=wp, sensitivity_provenance=sp)
    if case in ("input_side", "mlp_o_proj", "vision"):
        wp["module_path"] = {"input_side": "model.layers.2.self_attn.q_proj", "mlp_o_proj": "model.layers.2.mlp.o_proj",
                             "vision": "visual.layers.2.mlp.down_proj"}[case]
    elif case == "layer":
        options["source_layer"] = 1
    elif case == "base_identity":
        wp["model_fingerprint"] = "other"
    elif case == "A_B":
        b = b[:, :1]
    elif case == "width":
        f = f[:, :3]
    elif case == "scope":
        sp["output_indices"], sp["output_weights"], f = [0, 1], [1., 1.], f[:2]
    elif case == "nan":
        b[0, 0] = float("nan")
    elif case == "complex":
        a = a.cdouble()
    elif case == "int":
        a = a.long()
    elif case == "rank":
        monkeypatch.setattr(projection, "MAX_RANK", 1)
    elif case == "cutoff":
        options["relative_cutoffs"] = [1.]
    elif case == "scale":
        options["scale"] = float("inf")
    elif case == "slice":
        options["rank_slice"] = [0, 3]
    elif case == "samples":
        options["input_factor"] = a
    elif case in ("H_width", "D_width", "zero_sample"):
        options["input_factor"] = torch.ones(2, 3 if case == "H_width" else 2).double()
        options["sample_provenance"] = samples(2)
        if case == "D_width":
            options["captured_dh_factor"] = torch.ones(2, 3).double()
        if case == "zero_sample":
            options["sample_provenance"]["sample_weights"] = [0., 1.]
    elif case == "zero_F":
        sp["output_weights"] = [0., 1., 1., 1.]
    elif case == "budget":
        monkeypatch.setattr(projection, "MAX_ELEMENTS", 1)
    elif case == "rows":
        monkeypatch.setattr(projection, "MAX_ROWS", 1)
    monkeypatch.setattr(torch.linalg, "svd", lambda *a, **k: pytest.fail("must preflight"))
    monkeypatch.setattr(torch.linalg, "qr", lambda *a, **k: pytest.fail("must preflight"))
    with pytest.raises(ValueError):
        run(a, b, f, **options)
