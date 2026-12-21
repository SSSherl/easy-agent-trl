"""Tests for the assistant-only loss mask encoder.

We use a fake chat template that is deliberately simple and predictable:
    system -> [SYS]...[/SYS], user -> [USR]...[/USR],
    assistant -> [ASST]...[/EOS], tool -> [TOOL]...[/TOOL]
token "ids" are unique per token string, so mask spans are exactly verifiable
without downloading a real model.
"""

from easyagent import ToolResult, Trajectory, Turn
from easyagent.backend.to_sft import IGNORE_INDEX, encode_trajectory


def _tok(token: str) -> int:
    """Stable, deterministic token id per token string."""
    return abs(hash(token)) % 100000


class FakeTokenizer:
    """Deterministic token-level chat template."""

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        tokens: list[str] = []
        for m in messages:
            role, content = m["role"], m.get("content") or ""
            if role == "system":
                tokens += ["[SYS]", content, "[/SYS]"]
            elif role == "user":
                tokens += ["[USR]", content, "[/USR]"]
            elif role == "assistant":
                tokens += ["[ASST]", content, "[/EOS]"]
            elif role == "tool":
                tokens += ["[TOOL]", content, "[/TOOL]"]
        if not tokenize:
            return "".join(tokens)
        return [_tok(t) for t in tokens]


def ids_of(tokens):
    return [_tok(t) for t in tokens]


def make_traj(turns):
    return Trajectory(task_id="t", rollout_id="r", turns=turns, final_output=None)


def test_mask_single_assistant_turn():
    traj = make_traj(
        [
            Turn(
                request_messages=[{"role": "user", "content": "hi"}],
                response_message={"role": "assistant", "content": "hello"},
            )
        ]
    )
    sample = encode_trajectory(traj, FakeTokenizer())
    # full render: [USR] hi [/USR] [ASST] hello [/EOS]
    assert sample["input_ids"] == ids_of(["[USR]", "hi", "[/USR]", "[ASST]", "hello", "[/EOS]"])
    trainable = [t for t in sample["labels"] if t != IGNORE_INDEX]
    assert trainable == ids_of(["[ASST]", "hello", "[/EOS]"])
    # user context is masked
    assert sample["labels"][:3] == [IGNORE_INDEX] * 3


def test_mask_multi_turn_with_tool():
    tool_call = {"id": "c1"}
    traj = make_traj(
        [
            Turn(
                request_messages=[{"role": "user", "content": "q"}],
                response_message={"role": "assistant", "content": None, "tool_calls": [tool_call]},
                tool_results=[ToolResult(call_id="c1", name="f", content="42")],
            ),
            Turn(
                request_messages=[
                    {"role": "user", "content": "q"},
                    {"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]},
                    {"role": "tool", "tool_call_id": "c1", "content": "42"},
                ],
                response_message={"role": "assistant", "content": "answer"},
            ),
        ]
    )
    sample = encode_trajectory(traj, FakeTokenizer())
    labels = sample["labels"]
    input_ids = sample["input_ids"]

    assert len(labels) == len(input_ids)
    # both assistant segments trainable, tool segment fully masked
    asst_spans = ids_of(["[ASST]"]) + ids_of(["[/EOS]"])
    trainable_idx = [i for i, lb in enumerate(labels) if lb != IGNORE_INDEX]
    trainable_tokens = {input_ids[i] for i in trainable_idx}
    # assistant role markers are trainable
    for tok in asst_spans:
        assert tok in trainable_tokens
    # tool content is NOT trainable
    tool_tok = ids_of(["42"])[0]
    assert tool_tok not in trainable_tokens
    # user content is NOT trainable
    user_tok = ids_of(["q"])[0]
    assert user_tok not in trainable_tokens


def test_no_assistant_content_returns_none():
    # response_message with no role -> flatten appends it as assistant with
    # empty content; template still renders [ASST]/[/EOS] so training happens.
    # A truly empty trajectory yields None.
    assert encode_trajectory(make_traj([]), FakeTokenizer()) is None


def test_attention_mask_all_ones():
    traj = make_traj(
        [
            Turn(
                request_messages=[{"role": "user", "content": "hi"}],
                response_message={"role": "assistant", "content": "yo"},
            )
        ]
    )
    sample = encode_trajectory(traj, FakeTokenizer())
    assert sample["attention_mask"] == [1] * len(sample["input_ids"])
