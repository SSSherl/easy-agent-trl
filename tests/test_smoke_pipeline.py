"""End-to-end smoke test: mock agent -> runner -> collector -> JSONL -> score.

This is the M2 acceptance test: a scripted (non-LLM) agent that uses the
traced client the same way a real OpenAI-SDK agent would, producing a valid
trajectory file that the M1 reward functions can score.
"""

import json

from easyagent import Task, ToolResult
from easyagent.adapter import Runner
from easyagent.answer import extract_response
from easyagent.collector import TraceCollector
from easyagent.reward import EXACT_MATCH
from easyagent.storage import load_trajectories


class MockCompletions:
    """Scripted two-turn model: ask for schema, then answer.

    Call count is per-request-conversation: the first create() of each
    rollout asks for the schema tool, the next one answers. We track this by
    whether the incoming messages already contain a tool reply.
    """

    def __init__(self):
        pass

    def create(self, **kwargs):
        has_tool_reply = any(m.get("role") == "tool" for m in kwargs.get("messages") or [])
        if not has_tool_reply:
            tool_call = {
                "id": "c1",
                "type": "function",
                "function": {"name": "get_schema", "arguments": "{}"},
            }
            message = {"role": "assistant", "content": None, "tool_calls": [tool_call]}
        else:
            message = {"role": "assistant", "content": "<response>2</response>"}

        class _Msg:
            pass

        msg = _Msg()
        msg.role = message["role"]
        msg.content = message.get("content")
        msg.tool_calls = None
        if "tool_calls" in message:
            call = message["tool_calls"][0]

            class _Fn:
                def __init__(self, name, arguments):
                    self.name = name
                    self.arguments = arguments

            class _TC:
                def __init__(self, id, function):
                    self.id = id
                    self.function = function

            fn = _Fn(call["function"]["name"], call["function"]["arguments"])
            msg.tool_calls = [_TC(call["id"], fn)]

        class _Choice:
            def __init__(self, message):
                self.message = message

        class _Resp:
            def __init__(self, message):
                self.choices = [_Choice(message)]

        return _Resp(msg)


class MockChat:
    def __init__(self):
        self.completions = MockCompletions()


class MockClient:
    def __init__(self):
        self.chat = MockChat()


def scripted_agent(task, ctx):
    """Minimal tool-using agent loop (the demo agent's shape)."""
    client = ctx.client
    tools_executed = []

    messages = [{"role": "user", "content": task.input}]
    for _ in range(5):  # bounded loop
        response = client.chat.completions.create(model="mock", messages=messages)
        msg = response.choices[0].message
        if msg.tool_calls:
            for call in msg.tool_calls:
                result = ToolResult(call_id=call.id, name=call.function.name, content="2 users")
                tools_executed.append(result)
            ctx.collector.attach_tool_results(tools_executed)
            messages.append({"role": "tool", "content": "2 users"})
        else:
            return msg.content
    return "UNREACHABLE"


def test_full_pipeline(tmp_path):
    path = tmp_path / "traj.jsonl"
    runner = Runner(agent=scripted_agent, client=MockClient(), trajectory_path=path)

    tasks = [
        Task(id="t1", input="how many users?", ground_truth="2"),
        Task(id="t2", input="how many orders?", ground_truth="2"),
    ]
    trajectories = runner.gather(tasks)

    # gather produced valid, scored-later trajectories
    assert len(trajectories) == 2
    assert all(t.status == "success" for t in trajectories)
    assert all(len(t.turns) == 2 for t in trajectories)
    assert all(t.turns[0].tool_results[0].name == "get_schema" for t in trajectories)

    # persisted to JSONL, reloadable, and scorable by M1 rewards
    loaded = load_trajectories(path)
    assert len(loaded) == 2
    rewards = [EXACT_MATCH(task, traj) for task, traj in zip(tasks, loaded, strict=True)]
    assert all(r.score == 1.0 for r in rewards)
    assert all(r.details["tool_call_count"] == 1 for r in rewards)
    assert extract_response(loaded[0].final_output) == "2"

    # rollout ids are unique across the whole gather
    ids = [t.rollout_id for t in trajectories]
    assert len(set(ids)) == 2


def test_runner_captures_agent_crash(tmp_path):
    def broken_agent(task, ctx):
        raise ValueError("agent exploded")

    runner = Runner(agent=broken_agent, client=MockClient(), trajectory_path=tmp_path / "t.jsonl")
    traj = runner.run(Task(id="t1", input="q"))

    assert traj.status == "error"
    assert traj.final_output is None
    # no LLM call happened before the crash -> zero turns, still valid data
    assert traj.turns == []


def test_collector_direct_usage_documented_shape():
    """The collector alone (no client wrapper) still yields valid trajectories."""
    collector = TraceCollector(task_id="t1", rollout_id="r1")
    final = '<response>{"a": 1}</response>'
    collector.begin_turn(request_messages=[{"role": "user", "content": "q"}])
    collector.end_turn(response_message={"role": "assistant", "content": final})
    traj = collector.finish(final_output=final)
    assert json.loads(extract_response(traj.final_output)) == {"a": 1}
