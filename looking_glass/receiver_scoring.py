"""Predeclared receiver-local teacher-forced answer scoring; no cross-vocab KL."""
from __future__ import annotations

import copy
import math

import torch

from . import transfer_evidence as schema
from .jacobian_lens import require

FORMAT = "model-looking-glass-receiver-score-spec-v1"
RESULT_FORMAT = "model-looking-glass-receiver-scores-v1"
MAX_TOKENS = 128
MAX_LOGIT_ELEMENTS = 4_194_304


def tokenizer_fingerprint(tokenizer):
    import hashlib
    import json

    backend = getattr(tokenizer, "backend_tokenizer", None)
    require(backend is not None and callable(getattr(backend, "to_str", None)), "requires serializable fast tokenizer")
    backend_raw = backend.to_str()
    require(len(backend_raw.encode()) <= 16 * 1024**2, "tokenizer metadata exceeds cap")
    backend_state = json.loads(backend_raw)
    # Fast-tokenizer calls mutate these execution settings. They do not define
    # the vocabulary, normalizer, pretokenizer, postprocessor or added tokens.
    backend_state.pop("truncation", None)
    backend_state.pop("padding", None)
    state = {"backend": backend_state, "special_ids": {k: getattr(tokenizer, k, None)
             for k in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id")}}
    # Large vocabulary serialization is bounded independently of spec metadata.
    raw = json.dumps(state, sort_keys=True, allow_nan=False).encode()
    require(len(raw) <= 16 * 1024**2, "tokenizer metadata exceeds cap")
    return hashlib.sha256(raw).hexdigest()


def register_answers(spec):
    schema._json(spec)
    require(type(spec) is dict and set(spec) == {"receiver_fingerprint", "tokenizer_fingerprint", "answers", "preferred_ids",
            "boundary", "leading_space", "bos", "eos", "length_normalization", "endpoint"}, "invalid scoring fields")
    require(schema._hex(spec["receiver_fingerprint"]) and schema._hex(spec["tokenizer_fingerprint"]), "invalid scoring identity")
    require(spec["boundary"] in ("joint_prefix", "separate_tokens") and spec["leading_space"] in ("preserve", "prepend")
            and spec["bos"] in ("none", "prepend") and spec["eos"] in ("exclude", "append")
            and spec["length_normalization"] in ("sum", "mean")
            and spec["endpoint"] in ("preferred_mass", "accuracy"), "invalid scoring policy")
    answers = spec["answers"]
    require(type(answers) is list and 2 <= len(answers) <= 8, "declare 2..8 answers before scoring")
    for answer in answers:
        require(type(answer) is dict and set(answer) == {"answer_id", "text"}
                and schema._text(answer["answer_id"], 128) and schema._text(answer["text"], 2048), "invalid declared answer")
        require(spec["leading_space"] != "prepend" or not answer["text"][0].isspace(), "prepend policy requires answer without leading whitespace")
    schema._ids([a["answer_id"] for a in answers], 8)
    require(len({a["text"] for a in answers}) == len(answers), "duplicate answer strings")
    schema._ids(spec["preferred_ids"], 7)
    require(set(spec["preferred_ids"]) < {a["answer_id"] for a in answers}, "preferred IDs must be a proper answer subset")
    return {"format": FORMAT, "spec": copy.deepcopy(spec), "fingerprint": schema._hash(spec)}


def validate_answers(value):
    require(type(value) is dict and set(value) == {"format", "spec", "fingerprint"} and value["format"] == FORMAT, "invalid answer envelope")
    result = register_answers(value["spec"])
    require(result == value, "answer specification fingerprint mismatch")
    return result


def prepare_answers(tokenizer, prompt, declaration):
    registered = validate_answers(declaration)
    spec = registered["spec"]
    require(schema._text(prompt, 8192), "invalid bounded prompt")
    require(tokenizer_fingerprint(tokenizer) == spec["tokenizer_fingerprint"], "stale tokenizer")
    def encode(text):
        ids = tokenizer.encode(text, add_special_tokens=False)
        require(type(ids) is list and len(ids) <= MAX_TOKENS and all(type(i) is int and i >= 0 for i in ids), "invalid bounded tokenization")
        return ids
    prefix = encode(prompt)
    bos = []
    if spec["bos"] == "prepend":
        require(type(tokenizer.bos_token_id) is int, "tokenizer has no BOS")
        bos = [tokenizer.bos_token_id]
    require(prefix or bos, "answer scoring requires a causal prompt/BOS prefix")
    sequences = []
    for answer in spec["answers"]:
        text = (" " if spec["leading_space"] == "prepend" else "") + answer["text"]
        if spec["boundary"] == "joint_prefix":
            joint = encode(prompt + text)
            require(joint[:len(prefix)] == prefix, "tokenizer merges across prompt-answer boundary; declare a delimiter or separate_tokens")
            answer_ids = joint[len(prefix):]
        else:
            answer_ids = encode(text)
        require(answer_ids, "answer tokenization is empty")
        if spec["eos"] == "append":
            require(type(tokenizer.eos_token_id) is int, "tokenizer has no EOS")
            answer_ids = answer_ids + [tokenizer.eos_token_id]
        ids = bos + prefix + answer_ids
        require(len(ids) <= MAX_TOKENS, "prompt-answer token budget exceeded")
        sequences.append({"answer_id": answer["answer_id"], "input_ids": ids, "answer_start": len(bos + prefix)})
    # Distinct strings that collapse to UNK or the same continuation are not contrasts.
    require(len({tuple(s["input_ids"]) for s in sequences}) == len(sequences), "answers collapse to identical receiver token sequences")
    result = {"spec_fingerprint": registered["fingerprint"], "prompt_fingerprint": schema._hash(prompt), "sequences": sequences}
    result["fingerprint"] = schema._hash(result)
    return result


@torch.inference_mode()
def score_answers(forward, prepared, declaration, *, receiver_fingerprint):
    """Call an explicit forward(ids)->CPU logits[sequence,vocab] per answer.

    The caller owns model lifetime/hooks/budgets. No generation or fitting occurs.
    The final answer token need not be forwarded: inputs omit it.
    """
    registered = validate_answers(declaration)
    require(receiver_fingerprint == registered["spec"]["receiver_fingerprint"], "stale receiver")
    require(type(prepared) is dict and set(prepared) == {"spec_fingerprint", "prompt_fingerprint", "sequences", "fingerprint"}
            and prepared["fingerprint"] == schema._hash({k: v for k, v in prepared.items() if k != "fingerprint"})
            and prepared["spec_fingerprint"] == registered["fingerprint"], "prepared answer fingerprint mismatch")
    sequences = prepared["sequences"]
    require(type(sequences) is list and [s.get("answer_id") for s in sequences] == [a["answer_id"] for a in registered["spec"]["answers"]], "prepared answer list mismatch")
    rows = []
    vocab_size = None
    for sequence in sequences:
        require(type(sequence) is dict and set(sequence) == {"answer_id", "input_ids", "answer_start"}, "invalid prepared sequence")
        ids, start = sequence["input_ids"], sequence["answer_start"]
        require(type(ids) is list and 2 <= len(ids) <= MAX_TOKENS and all(type(i) is int and i >= 0 for i in ids)
                and type(start) is int and 1 <= start < len(ids), "invalid prepared causal boundary")
        logits = forward(ids[:-1])
        require(torch.is_tensor(logits) and logits.device.type == "cpu" and logits.is_floating_point()
                and logits.ndim == 2 and logits.shape[0] == len(ids) - 1
                and logits.numel() <= MAX_LOGIT_ELEMENTS and max(ids) < logits.shape[1], "invalid bounded logits")
        require(vocab_size is None or vocab_size == logits.shape[1], "receiver vocabulary changed during scoring")
        vocab_size = logits.shape[1]
        selected = logits[start - 1:].double()
        require(bool(torch.isfinite(selected).all()), "nonfinite answer logits")
        lp = selected.log_softmax(-1).gather(1, torch.tensor(ids[start:])[:, None]).flatten()
        values = lp.tolist()
        total = math.fsum(values)
        normalized = total / len(values) if registered["spec"]["length_normalization"] == "mean" else total
        require(math.isfinite(total) and math.isfinite(normalized), "score overflow")
        rows.append({"answer_id": sequence["answer_id"], "token_ids": ids[start:], "token_log_probabilities": values,
                     "sum_log_probability": total, "score_log_probability": normalized})
    scores = torch.tensor([r["score_log_probability"] for r in rows], dtype=torch.float64)
    probs = scores.softmax(0).tolist()
    preferred = registered["spec"]["preferred_ids"]
    for row, probability in zip(rows, probs): row["restricted_probability"] = probability
    maxima = [r["answer_id"] for r in rows if r["score_log_probability"] == float(scores.max())]
    accuracy = float(len(maxima) == 1 and maxima[0] in preferred)
    mass = math.fsum(r["restricted_probability"] for r in rows if r["answer_id"] in preferred)
    result = {"format": RESULT_FORMAT, "spec_fingerprint": registered["fingerprint"], "prepared_fingerprint": prepared["fingerprint"],
              "receiver_fingerprint": receiver_fingerprint, "vocab_size": vocab_size, "answers": rows,
              "preferred_mass": min(1., max(0., mass)), "accuracy": accuracy,
              "score": min(1., max(0., mass)) if registered["spec"]["endpoint"] == "preferred_mass" else accuracy,
              "tie": len(maxima) > 1, "scope": "Receiver-local declared-answer contrast; raw sequence likelihoods are not calibrated across models/tokenizers."}
    result["fingerprint"] = schema._hash(result)
    return result
