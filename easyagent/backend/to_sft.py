"""Encode a flattened conversation with an assistant-only loss mask.

Why hand-rolled (DESIGN_V0_1.md §7.2): TRL's assistant_only_loss requires a
{% generation %} marker in the chat template; Qwen2.5's template does not have
one. We instead render the conversation with the tokenizer's chat template
and locate the assistant-produced token spans ourselves, setting labels=-100
everywhere else (system / user / tool messages never train).

Encoding strategy per message:
1. render conversation[:i] (prefix) and conversation[:i+1] (prefix+message)
2. tokens of message i = tokens(prefix+msg)[len(tokens(prefix)):]
This "prefix diff" is robust to whatever the chat template inserts between
roles; the message's tokens are exactly the delta.
"""

from typing import Any, Protocol

from easyagent.backend.flatten import flatten_trajectory
from easyagent.types import Trajectory

IGNORE_INDEX = -100


class Tokenizer(Protocol):
    """Minimal tokenizer surface we rely on (HF transformers chat models)."""

    def apply_chat_template(self, messages: list[dict], tokenize: bool, **kwargs) -> Any: ...


def encode_trajectory(
    trajectory: Trajectory,
    tokenizer: Any,
    max_length: int = 4096,
) -> dict[str, list[int]] | None:
    """One trajectory -> one training sample with labels.

    Returns None when the trajectory has no trainable assistant tokens
    (nothing to learn from) or overflows max_length after encoding.
    """
    conversation = flatten_trajectory(trajectory)
    if not conversation:
        return None

    add_generation_prompt = False
    try:
        full_ids = _render(tokenizer, conversation, add_generation_prompt)
    except Exception:
        return None

    labels: list[int] = []
    prev_len = 0
    for i in range(len(conversation)):
        if conversation[i].get("role") == "assistant":
            chunk = _render(tokenizer, conversation[: i + 1], add_generation_prompt)
            span = chunk[prev_len:]
            labels.extend(span)  # trainable: model-produced tokens
            prev_len = len(chunk)
        else:
            # render prefix ending here, to know where the next segment starts
            chunk = _render(tokenizer, conversation[: i + 1], add_generation_prompt)
            labels.extend([IGNORE_INDEX] * (len(chunk) - prev_len))
            prev_len = len(chunk)

    # remainder after the last message (e.g. eos appended by template)
    tail = len(full_ids) - prev_len
    if tail > 0:
        # the template's closing tokens after the last assistant message are
        # part of what the model must learn to emit (eos / im_end)
        if conversation[-1].get("role") == "assistant":
            labels.extend(full_ids[prev_len:])
        else:
            labels.extend([IGNORE_INDEX] * tail)

    if all(lb == IGNORE_INDEX for lb in labels):
        return None  # nothing trainable
    if len(full_ids) > max_length:
        return None

    return {
        "input_ids": full_ids,
        "labels": labels,
        "attention_mask": [1] * len(full_ids),
    }


def _render(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    add_generation_prompt: bool,
) -> list[int]:
    ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
    )
    if isinstance(ids, str):  # tokenizer without tokenize=True support
        raise ValueError("tokenizer must support tokenize=True in apply_chat_template")
    # Some tokenizers return BatchEncoding; normalize to flat list[int]
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return list(ids)


def encode_trajectories(
    trajectories: list[Trajectory],
    tokenizer: Any,
    max_length: int = 4096,
) -> list[dict[str, list[int]]]:
    """Batch encode; skips unencodable trajectories."""
    samples = []
    for traj in trajectories:
        sample = encode_trajectory(traj, tokenizer, max_length=max_length)
        if sample is not None:
            samples.append(sample)
    return samples


__all__ = ["IGNORE_INDEX", "encode_trajectories", "encode_trajectory"]
