"""Tests for the traced OpenAI client wrapper."""

from easyagent.adapter.openai_client import TracedOpenAIClient, tool_result_from_error
from easyagent.collector import TraceCollector
from easyagent.types import ToolResult


class FakeMessage:
    def __init__(self, content=None, tool_calls=None):
        self.role = "assistant"
        self.content = content
        self.tool_calls = tool_calls


class FakeFunction:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments


class FakeToolCall:
    def __init__(self, id, function):
        self.id = id
        self.function = function


class FakeChoice:
    def __init__(self, message):
        self.message = message


class FakeResponse:
    def __init__(self, message):
        self.choices = [FakeChoice(message)]


class FakeCompletions:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) == 1:
            # first call: model wants a tool
            fn = FakeFunction("run_sql", '{"sql": "SELECT 1"}')
            msg = FakeMessage(content=None, tool_calls=[FakeToolCall("c1", fn)])
        else:
            msg = FakeMessage(content="the answer is 1")
        return FakeResponse(msg)


class FakeChat:
    def __init__(self, completions):
        self.completions = completions


class FakeClient:
    def __init__(self):
        self.completions_impl = FakeCompletions()
        self.chat = FakeChat(self.completions_impl)
        self.api_key = "test-key"  # attribute passthrough check


def test_traced_client_records_both_calls():
    inner = FakeClient()
    collector = TraceCollector(task_id="t1", rollout_id="r1")
    client = TracedOpenAIClient(inner, collector)

    # agent loop, exactly as it would call the real SDK
    client.chat.completions.create(
        model="qwen2.5-coder-1.5b",
        messages=[{"role": "user", "content": "how many users?"}],
        tools=[{"type": "function", "function": {"name": "run_sql"}}],
    )
    collector.attach_tool_results([ToolResult(call_id="c1", name="run_sql", content="1")])
    resp2 = client.chat.completions.create(
        model="qwen2.5-coder-1.5b",
        messages=[
            {"role": "user", "content": "how many users?"},
            {"role": "tool", "content": "1"},
        ],
    )

    traj = collector.finish(final_output=resp2.choices[0].message.content)
    assert len(traj.turns) == 2

    first = traj.turns[0]
    assert first.tools == [{"type": "function", "function": {"name": "run_sql"}}]
    assert first.request_messages[0]["content"] == "how many users?"
    assert first.response_message["tool_calls"][0]["function"]["name"] == "run_sql"
    assert first.tool_results[0].content == "1"

    second = traj.turns[1]
    assert second.response_message["content"] == "the answer is 1"
    assert traj.final_output == "the answer is 1"


def test_inner_calls_forwarded_untouched():
    inner = FakeClient()
    collector = TraceCollector(task_id="t1", rollout_id="r1")
    client = TracedOpenAIClient(inner, collector)
    client.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}])
    # inner received kwargs untouched (model key preserved)
    assert inner.completions_impl.calls[0]["model"] == "m"


def test_attribute_passthrough():
    client = TracedOpenAIClient(FakeClient(), TraceCollector("t", "r"))
    assert client.api_key == "test-key"


def test_error_tool_result_helper():
    result = tool_result_from_error("c1", "run_sql", RuntimeError("boom"))
    assert result.is_error is True
    assert "boom" in result.content
