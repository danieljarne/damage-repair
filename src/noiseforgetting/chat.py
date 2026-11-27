"""Chat-template facts that training and generation must agree on."""

from __future__ import annotations

from typing import Any

_PROBE = "NF_END_OF_TURN_PROBE"


def end_of_turn_id(tokenizer: Any) -> int:
    """The token that closes an assistant turn in the chat template.

    Qwen2.5: ``<|im_end|>`` (= tokenizer EOS). Gemma 4: ``<turn|>``, which is *not* the tokenizer
    EOS ``<eos>``; TRL masks completions at ``tokenizer.eos_token_id``, so using the wrong token
    would treat every finished rollout as truncated.
    """
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": "x"}, {"role": "assistant", "content": _PROBE}], tokenize=False
    )
    tail = text.split(_PROBE, 1)[1]
    special = set(tokenizer.all_special_ids) | set(getattr(tokenizer, "added_tokens_decoder", {}) or {})
    for token_id in tokenizer(tail, add_special_tokens=False).input_ids:
        if token_id in special:
            return int(token_id)
    raise RuntimeError(f"no special token closes an assistant turn in the chat template: {tail!r}")


def use_end_of_turn_as_eos(tokenizer: Any) -> int:
    """Make ``tokenizer.eos_token`` the end-of-turn token (no-op for Qwen); return its id."""
    token_id = end_of_turn_id(tokenizer)
    if tokenizer.eos_token_id != token_id:
        tokenizer.eos_token = tokenizer.convert_ids_to_tokens(token_id)
    return token_id
