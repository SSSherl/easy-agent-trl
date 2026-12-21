"""Flatten a multi-turn trajectory into one chat conversation.

The agent loop recorded N LLM calls; training treats the whole rollout as a
single chat transcript:

    system (if any) / user -> assistant(+tool_calls) -> tool -> assistant -> ...

Rules (DESIGN_V0_1.md §3):
- request_messages of each turn hold the FULL context the model saw. When
  flattening we append only the *new* suffix: everything after the prefix
  already covered by previous turns. This tolerates agents that rewrite or
  compress history mid-run.
- tool results become {"role": "tool", ...} messages between turns.
- assistant messages keep their tool_calls verbatim (anti retokenization
  drift: we train on what the model actually produced).
"""

from typing import Any

from easyagent.types import Trajectory


def _messages_equal(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return a.get("role") == b.get("role") and a.get("content") == b.get("content")


def _new_suffix(
    request_messages: list[dict[str, Any]],
    conversation: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return the part of request_messages not already in the conversation.

    The agent normally re-sends its whole history, whose tail is exactly
    what we appended for previous turns (assistant message + tool results).
    We count how many trailing messages of request_messages match the tail
    of `conversation` in order; anything before that is new. When the agent
    rewrote/compressed history the match count is 0 (or small) and the
    rewritten context is appended - faithful to what the model saw.
    """
    if not request_messages:
        return []
    n_matched = 0
    max_match = min(len(request_messages), len(conversation))
    for back in range(1, max_match + 1):
        if _messages_equal(request_messages[-back], conversation[-back]):
            n_matched = back
        else:
            break
    # only trust matches that start a real run from the tail; a rewritten
    # history usually breaks at the first divergence anyway
    return request_messages[: len(request_messages) - n_matched] if n_matched else request_messages


def flatten_trajectory(trajectory: Trajectory) -> list[dict[str, Any]]:
    """Convert a trajectory into a chat conversation (list of messages)."""
    conversation: list[dict[str, Any]] = []

    for turn in trajectory.turns:
        # 1. context: only messages the model had not seen before
        conversation.extend(_new_suffix(turn.request_messages, conversation))

        # 2. assistant message: what the model actually produced
        response = dict(turn.response_message)
        response.setdefault("role", "assistant")
        conversation.append(response)

        # 3. tool results as tool-role messages (one per call)
        for result in turn.tool_results:
            conversation.append(
                {
                    "role": "tool",
                    "tool_call_id": result.call_id,
                    "name": result.name,
                    "content": result.content,
                }
            )

    return conversation


def assistant_text_spans(turn_response: dict[str, Any]) -> str | None:
    """Human-readable assistant content (used for debugging and eval)."""
    content = turn_response.get("content")
    return content if isinstance(content, str) else None


__all__ = ["flatten_trajectory"]
