import json

import pytest
from pydantic import ValidationError

from easyagent import Reward, Task, ToolCall, ToolResult, Trajectory, Turn


def test_task_roundtrip():
    task = Task(id="t1", input="how many users?", ground_truth=42, metadata={"db": "x.sqlite"})
    data = json.loads(task.model_dump_json())
    assert Task(**data) == task


def test_task_ground_truth_optional():
    task = Task(id="t1", input="hi")
    assert task.ground_truth is None
    assert task.metadata == {}


def test_tool_call_and_result():
    call = ToolCall(call_id="c1", name="run_sql", arguments={"sql": "SELECT 1"})
    result = ToolResult(call_id="c1", name="run_sql", content="1", is_error=False)
    assert call.name == result.name == "run_sql"
    assert result.is_error is False


def test_turn_defaults():
    turn = Turn(
        request_messages=[{"role": "user", "content": "hi"}],
        response_message={"role": "assistant", "content": "hello"},
    )
    assert turn.tools is None
    assert turn.tool_results == []
    assert turn.prompt_token_ids is None
    assert turn.response_token_ids is None


def test_turn_with_tool_flow():
    tool_call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "run_sql", "arguments": "{}"},
    }
    turn = Turn(
        request_messages=[{"role": "user", "content": "q"}],
        response_message={"role": "assistant", "content": None, "tool_calls": [tool_call]},
        tool_results=[ToolResult(call_id="c1", name="run_sql", content="1")],
    )
    assert turn.tool_results[0].call_id == "c1"


def test_trajectory_defaults_and_status():
    traj = Trajectory(task_id="t1", rollout_id="r1")
    assert traj.turns == []
    assert traj.status == "success"
    assert traj.reward is None
    assert traj.events == []
    with pytest.raises(ValidationError):
        Trajectory(task_id="t1", rollout_id="r1", status="weird")


def test_trajectory_roundtrip_full():
    traj = Trajectory(
        task_id="t1",
        rollout_id="r1",
        turns=[
            Turn(
                request_messages=[{"role": "user", "content": "q"}],
                response_message={"role": "assistant", "content": "a"},
                tool_results=[ToolResult(call_id="c1", name="f", content="ok")],
            )
        ],
        final_output="<response>42</response>",
        status="success",
        reward=Reward(score=1.0, details={"tool_call_count": 1}),
        events=[{"type": "reward", "data": {"score": 1.0}}],
    )
    data = json.loads(traj.model_dump_json())
    assert Trajectory(**data) == traj


def test_reward_details_mutable():
    reward = Reward(score=0.5, details={"tool_call_count": 3})
    assert reward.score == 0.5
    reward.details["note"] = "x"
    assert reward.details["note"] == "x"
