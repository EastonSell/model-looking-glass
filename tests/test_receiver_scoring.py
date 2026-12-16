import copy
import math

import pytest
import torch

from looking_glass import receiver_scoring as scoring


def declaration(tokenizer, **changes):
    spec = dict(receiver_fingerprint="a" * 64, tokenizer_fingerprint=scoring.tokenizer_fingerprint(tokenizer),
                answers=[dict(answer_id="yes", text="world test"), dict(answer_id="no", text="test")],
                preferred_ids=["yes"], boundary="joint_prefix", leading_space="prepend", bos="none",
                eos="exclude", length_normalization="sum", endpoint="preferred_mass")
    spec.update(changes)
    return scoring.register_answers(spec)


@pytest.mark.parametrize("normalization", ["sum", "mean"])
@pytest.mark.parametrize("eos", ["exclude", "append"])
def test_hand_computed_multi_token_probabilities(tokenizer, normalization, eos):
    d = declaration(tokenizer, length_normalization=normalization, eos=eos)
    prepared = scoring.prepare_answers(tokenizer, "hello", d)
    called = []
    def forward(ids):
        called.append(ids)
        return torch.log(torch.tensor([.1, .1, .1, .1, .1, .2, .3], dtype=torch.float64)).repeat(len(ids), 1)
    result = scoring.score_answers(forward, prepared, d, receiver_fingerprint="a" * 64)
    yes = math.log(.2) + math.log(.3) + (math.log(.1) if eos == "append" else 0.)
    no = math.log(.3) + (math.log(.1) if eos == "append" else 0.)
    if normalization == "mean":
        yes /= 3 if eos == "append" else 2
        no /= 2 if eos == "append" else 1
    expected = math.exp(yes) / (math.exp(yes) + math.exp(no))
    assert result["preferred_mass"] == pytest.approx(expected)
    assert result["answers"][0]["score_log_probability"] == pytest.approx(yes)
    assert result["answers"][0]["token_ids"] == [5, 6] + ([2] if eos == "append" else [])
    assert called[0] == [4, 5] + ([6] if eos == "append" else [])


def test_boundary_merge_rejected_and_explicit_separate_policy(tokenizer):
    d = declaration(tokenizer, leading_space="preserve")
    with pytest.raises(ValueError, match="merges"):
        scoring.prepare_answers(tokenizer, "hello", d)
    d = declaration(tokenizer, leading_space="preserve", boundary="separate_tokens")
    p = scoring.prepare_answers(tokenizer, "hello", d)
    assert p["sequences"][0]["input_ids"] == [4, 5, 6]


def test_collapsed_unknown_answers_rejected(tokenizer):
    d = declaration(tokenizer, answers=[dict(answer_id="yes", text="unseen1"), dict(answer_id="no", text="unseen2")])
    with pytest.raises(ValueError, match="collapse"):
        scoring.prepare_answers(tokenizer, "hello", d)


def test_bos_and_eos_policies(tokenizer):
    d = declaration(tokenizer, bos="prepend", eos="append")
    p = scoring.prepare_answers(tokenizer, "hello", d)
    assert p["sequences"][0]["input_ids"] == [1, 4, 5, 6, 2]
    assert p["sequences"][0]["answer_start"] == 2


@pytest.mark.parametrize("defect", ["nan", "vocab", "shape", "budget"])
def test_invalid_forward_output(tokenizer, defect, monkeypatch):
    d = declaration(tokenizer)
    p = scoring.prepare_answers(tokenizer, "hello", d)
    def forward(ids):
        result = torch.zeros(len(ids), 64)
        if defect == "nan": result[0, 5] = float("nan")
        if defect == "vocab": result = result[:, :4]
        if defect == "shape": result = result[None]
        return result
    if defect == "budget": monkeypatch.setattr(scoring, "MAX_LOGIT_ELEMENTS", 1)
    with pytest.raises(ValueError): scoring.score_answers(forward, p, d, receiver_fingerprint="a" * 64)


def test_tie_accuracy_and_stale_bindings(tokenizer):
    d = declaration(tokenizer, length_normalization="mean", endpoint="accuracy")
    p = scoring.prepare_answers(tokenizer, "hello", d)
    f = lambda ids: torch.zeros(len(ids), 64)
    r = scoring.score_answers(f, p, d, receiver_fingerprint="a" * 64)
    assert r["tie"] and r["accuracy"] == r["score"] == 0
    with pytest.raises(ValueError, match="receiver"): scoring.score_answers(f, p, d, receiver_fingerprint="b" * 64)
    p["sequences"][0]["input_ids"][0] = 5
    with pytest.raises(ValueError, match="fingerprint"): scoring.score_answers(f, p, d, receiver_fingerprint="a" * 64)
    tokenizer.add_tokens(["extra-token"])
    with pytest.raises(ValueError, match="tokenizer"): scoring.prepare_answers(tokenizer, "hello", d)


@pytest.mark.parametrize("key,value", [("eos", "implicit"), ("boundary", "offset_guess"), ("endpoint", "cross_model_kl"),
                                       ("preferred_ids", ["yes", "no"]), ("api_key", "secret")])
def test_policy_rejections(tokenizer, key, value):
    with pytest.raises(ValueError): declaration(tokenizer, **{key: value})


@pytest.mark.parametrize("family", ["gpt2", "llama", "qwen2", "qwen3", "qwen2_5_vl"])
def test_tiny_native_teacher_forced_oracle_and_preservation(model_factory, tokenizer, family):
    model = model_factory(family)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    d = declaration(tokenizer)
    p = scoring.prepare_answers(tokenizer, "hello", d)
    def forward(ids):
        return model(input_ids=torch.tensor([ids]), use_cache=False).logits[0]
    r = scoring.score_answers(forward, p, d, receiver_fingerprint="a" * 64)
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([[4, 5, 6]]), use_cache=False).logits[0].double().log_softmax(-1)
    assert r["answers"][0]["sum_log_probability"] == pytest.approx(float(logits[0, 5] + logits[1, 6]), abs=1e-7)
    assert all(torch.equal(state[k], v) for k, v in model.state_dict().items())
    assert not model.training


def test_spec_ownership_and_forward_failures(tokenizer):
    d = declaration(tokenizer)
    before = copy.deepcopy(d)
    p = scoring.prepare_answers(tokenizer, "hello", d)
    def fail(ids): raise RuntimeError("injected")
    with pytest.raises(RuntimeError, match="injected"): scoring.score_answers(fail, p, d, receiver_fingerprint="a" * 64)
    assert d == before


@pytest.mark.parametrize("settings", [dict(truncation=True, max_length=8), dict(padding="max_length", max_length=8),
                                     dict(truncation=True, padding="max_length", max_length=8)])
def test_fingerprint_and_answer_declaration_survive_prior_tokenizer_calls(tokenizer, settings):
    d = declaration(tokenizer)
    expected = scoring.prepare_answers(tokenizer, "hello", d)
    tokenizer(["hello world test " * 8, "hello"], **settings)
    assert scoring.tokenizer_fingerprint(tokenizer) == d["spec"]["tokenizer_fingerprint"]
    assert scoring.prepare_answers(tokenizer, "hello", d) == expected


@pytest.mark.parametrize("change", ["normalizer", "postprocessor", "special_id"])
def test_fingerprint_still_binds_tokenization_semantics(tokenizer, change):
    from tokenizers import normalizers, processors
    d = declaration(tokenizer)
    if change == "normalizer": tokenizer.backend_tokenizer.normalizer = normalizers.Lowercase()
    if change == "postprocessor":
        tokenizer.backend_tokenizer.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 2)])
    if change == "special_id": tokenizer.eos_token = tokenizer.unk_token
    with pytest.raises(ValueError, match="stale tokenizer"):
        scoring.prepare_answers(tokenizer, "hello", d)
