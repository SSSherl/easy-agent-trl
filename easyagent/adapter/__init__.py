"""Agent-side integration utilities (SDK mode, DESIGN_V0_1.md §4.2)."""

from easyagent.adapter.openai_client import (
    TracedChat,
    TracedChatCompletions,
    TracedOpenAIClient,
    tool_result_from_error,
)
from easyagent.adapter.runner import RunContext, Runner

__all__ = [
    "Runner",
    "RunContext",
    "TracedChat",
    "TracedChatCompletions",
    "TracedOpenAIClient",
    "tool_result_from_error",
]
