"""Tests for conversation flattening."""

from easyagent import ToolResult, Trajectory, Turn
from easyagent.backend.flatten import flatten_trajectory


def make_traj(turns):
    return Trajectory(task_id="t1", rollout_id="r1", turns=turns, final_output=None)


def test_single_turn_no_tools():
    traj = make_traj(
        [
            Turn(
                request_messages=[
                    {"role": "system", "content": "be helpful"},
                    {"role": "user", "content": "hi"},
                ],
                response_message={"role": "assistant", "content": "hello"},
            )
        ]
    )
    conv = flatten_trajectory(traj)
    assert conv == [
        {"role": "system", "content": "be helpful"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]


def test_multi_turn_with_tool():
    tool_call = {"id": "c1"}
    traj = make_traj(
        [
            Turn(
                request_messages=[
                    {"role": "user", "content": "how many users?"},
                ],
                response_message={"role": "assistant", "content": None, "tool_calls": [tool_call]},
                tool_results=[ToolResult(call_id="c1", name="run_sql", content="2")],
            ),
            Turn(
                request_messages=[
                    {"role": "user", "content": "how many users?"},
                    {"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]},
                    {"role": "tool", "tool_call_id": "c1", "content": "2"},
                ],
                response_message={"role": "assistant", "content": "there are 2"},
            ),
        ]
    )
    conv = flatten_trajectory(traj)
    assert len(conv) == 4
    assert conv[0]["role"] == "user"
    assert conv[1]["role"] == "assistant" and "tool_calls" in conv[1]
    assert conv[2] == {"role": "tool", "tool_call_id": "c1", "name": "run_sql", "content": "2"}
    assert conv[3]["content"] == "there are 2"


def test_rewritten_history_tolerated():
    """Agent compressed history between turns: the rewritten context is
    appended faithfully (match run breaks at divergence, so nothing is
    silently dropped)."""
    traj = make_traj(
        [
            Turn(
                request_messages=[
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": "long question ..."},
                ],
                response_message={"role": "assistant", "content": "a1"},
            ),
            Turn(
                request_messages=[
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": "compressed summary"},
                ],
                response_message={"role": "assistant", "content": "a2"},
            ),
        ]
    )
    conv = flatten_trajectory(traj)
    assert conv == [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "long question ..."},
        {"role": "assistant", "content": "a1"},
        {"role": "system", "content": "s"},
        {"role": "user", "content": "compressed summary"},
        {"role": "assistant", "content": "a2"},
    ]


def test_standard_history_deduplicated():
    """The common case: agent re-sends full history, tail matches exactly."""
    traj = make_traj(
        [
            Turn(
                request_messages=[
                    {"role": "user", "content": "q"},
                ],
                response_message={"role": "assistant", "content": "a1"},
            ),
            Turn(
                request_messages=[
                    {"role": "user", "content": "q"},
                    {"role": "assistant", "content": "a1"},
                ],
                response_message={"role": "assistant", "content": "a2"},
            ),
        ]
    )
    conv = flatten_trajectory(traj)
    assert conv == [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a1"},
        {"role": "assistant", "content": "a2"},
    ]


def test_empty_trajectory():
    assert flatten_trajectory(make_traj([])) == []


def test_assistant_role_defaulted():
    traj = make_traj(
        [Turn(request_messages=[], response_message={"content": "no role"})]
    )
    conv = flatten_trajectory(traj)
    assert conv[-1]["role"] == "assistant"
