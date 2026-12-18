"""TracedChatCompletion: an OpenAI-shaped recorder.

Wraps any object exposing ``chat.completions.create(**kwargs)`` (the openai
SDK client, or a local stand-in) and mirrors every call into a
TraceCollector. The agent code keeps calling ``client.chat.completions.create``
exactly as before - swapping the client in is the whole integration.

The response object is returned untouched; only what the model actually sent
and received is copied into the trajectory.
"""

from typing import Any

from easyagent.collector import TraceCollector
from easyagent.types import ToolResult


def _message_to_dict(message: Any) -> dict[str, Any]:
    """Normalize an SDK message object (or dict) into a plain dict."""
    if isinstance(message, dict):
        return message
    data: dict[str, Any] = {"role": getattr(message, "role", None)}
    if getattr(message, "content", None) is not None:
        data["content"] = message.content
    if getattr(message, "tool_calls", None):
        calls = []
        for call in message.tool_calls:
            fn = call.function
            calls.append(
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": fn.name, "arguments": fn.arguments},
                }
            )
        data["tool_calls"] = calls
    return data


def _tools_to_dicts(tools: Any) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    return [t if isinstance(t, dict) else t.model_dump(exclude_none=True) for t in tools]


class TracedChatCompletions:
    """Drop-in replacement for ``client.chat.completions``."""

    def __init__(self, inner: Any, collector: TraceCollector):
        self._inner = inner
        self._collector = collector

    def create(self, **kwargs: Any) -> Any:
        request_messages = kwargs.get("messages") or []
        tools = _tools_to_dicts(kwargs.get("tools"))
        self._collector.begin_turn(
            request_messages=[_message_to_dict(m) for m in request_messages],
            tools=tools,
        )
        response = self._inner.create(**kwargs)
        choice = response.choices[0]
        self._collector.end_turn(response_message=_message_to_dict(choice.message))
        return response


class TracedChat:
    """Drop-in replacement for ``client.chat``."""

    def __init__(self, inner: Any, collector: TraceCollector):
        self.completions = TracedChatCompletions(inner.completions, collector)


class TracedOpenAIClient:
    """Wraps an OpenAI-compatible client so every call is recorded.

    Usage::

        client = TracedOpenAIClient(openai.OpenAI(base_url=...), collector)
        resp = client.chat.completions.create(...)   # recorded transparently
    """

    def __init__(self, inner: Any, collector: TraceCollector):
        self.chat = TracedChat(inner.chat, collector)
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def tool_result_from_error(call_id: str, name: str, error: Exception) -> ToolResult:
    """Uniform error tool result, so failed tool calls are recorded as
    retries (feeding reward.details['retry_count']) instead of lost."""
    return ToolResult(call_id=call_id, name=name, content=str(error), is_error=True)


__all__ = ["TracedChat", "TracedChatCompletions", "TracedOpenAIClient", "tool_result_from_error"]
