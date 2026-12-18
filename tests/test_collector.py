"""Tests for TraceCollector turn assembly."""

import pytest

from easyagent.collector import TraceCollector
from easyagent.types import ToolResult


def test_basic_single_turn():
    c = TraceCollector(task_id="t1", rollout_id="r1")
    c.begin_turn(request_messages=[{"role": "user", "content": "q"}], tools=[{"type": "function"}])
    c.end_turn(response_message={"role": "assistant", "content": "hello"})
    traj = c.finish(final_output="hello", status="success")

    assert traj.task_id == "t1"
    assert traj.rollout_id == "r1"
    assert len(traj.turns) == 1
    assert traj.turns[0].request_messages == [{"role": "user", "content": "q"}]
    assert traj.turns[0].response_message["content"] == "hello"
    assert traj.status == "success"


def test_multi_turn_with_tools():
    c = TraceCollector(task_id="t1", rollout_id="r1")
    # turn 1: model requests a tool
    c.begin_turn(request_messages=[{"role": "user", "content": "q"}])
    c.end_turn(response_message={"role": "assistant", "tool_calls": [{"id": "c1"}]})
    c.attach_tool_results([ToolResult(call_id="c1", name="f", content="42")])
    # turn 2: model answers with the tool result in context
    c.begin_turn(
        request_messages=[{"role": "user", "content": "q"}, {"role": "tool", "content": "42"}]
    )
    c.end_turn(response_message={"role": "assistant", "content": "the answer is 42"})
    traj = c.finish(final_output="the answer is 42")

    assert len(traj.turns) == 2
    assert traj.turns[0].tool_results[0].content == "42"
    assert traj.turns[1].tool_results == []
    assert traj.turns[1].request_messages[1]["role"] == "tool"


def test_double_begin_raises():
    c = TraceCollector(task_id="t1", rollout_id="r1")
    c.begin_turn(request_messages=[])
    with pytest.raises(RuntimeError):
        c.begin_turn(request_messages=[])


def test_end_without_begin_raises():
    c = TraceCollector(task_id="t1", rollout_id="r1")
    with pytest.raises(RuntimeError):
        c.end_turn(response_message={})


def test_attach_without_closed_turn_raises():
    c = TraceCollector(task_id="t1", rollout_id="r1")
    with pytest.raises(RuntimeError):
        c.attach_tool_results([ToolResult(call_id="c", name="f", content="x")])
    c.begin_turn(request_messages=[])
    with pytest.raises(RuntimeError):
        c.attach_tool_results([ToolResult(call_id="c", name="f", content="x")])


def test_token_ids_roundtrip():
    c = TraceCollector(task_id="t1", rollout_id="r1")
    c.begin_turn(request_messages=[], prompt_token_ids=[1, 2, 3])
    c.end_turn(response_message={}, response_token_ids=[4, 5])
    traj = c.finish(final_output=None)
    assert traj.turns[0].prompt_token_ids == [1, 2, 3]
    assert traj.turns[0].response_token_ids == [4, 5]


def test_dangling_open_turn_becomes_error():
    c = TraceCollector(task_id="t1", rollout_id="r1")
    c.begin_turn(request_messages=[])
    traj = c.finish(final_output=None, status="success")
    assert traj.status == "error"


def test_events_append_only():
    c = TraceCollector(task_id="t1", rollout_id="r1")
    c.begin_turn(request_messages=[])
    c.end_turn(response_message={})
    traj = c.finish(final_output="done")
    kinds = [e["type"] for e in traj.events]
    assert kinds == ["model_request", "reward"]
