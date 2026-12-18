"""Tests for JSONL persistence."""

from easyagent import ToolResult, Trajectory, Turn
from easyagent.storage import append_trajectory, load_trajectories, save_trajectories


def make_traj(rollout_id="r1", final_output="<response>42</response>"):
    return Trajectory(
        task_id="t1",
        rollout_id=rollout_id,
        turns=[
            Turn(
                request_messages=[{"role": "user", "content": "q"}],
                response_message={"role": "assistant", "content": "a"},
                tool_results=[ToolResult(call_id="c1", name="f", content="ok")],
            )
        ],
        final_output=final_output,
        status="success",
    )


def test_save_and_load_roundtrip(tmp_path):
    path = tmp_path / "traj.jsonl"
    trajs = [make_traj("r1"), make_traj("r2"), make_traj("r3")]
    save_trajectories(trajs, path)
    loaded = load_trajectories(path)
    assert loaded == trajs


def test_append_creates_and_grows(tmp_path):
    path = tmp_path / "nested" / "traj.jsonl"
    append_trajectory(make_traj("r1"), path)
    append_trajectory(make_traj("r2"), path)
    loaded = load_trajectories(path)
    assert [t.rollout_id for t in loaded] == ["r1", "r2"]


def test_load_skips_blank_lines(tmp_path):
    path = tmp_path / "traj.jsonl"
    content = make_traj("r1").model_dump_json() + "\n\n" + make_traj("r2").model_dump_json() + "\n"
    path.write_text(content, encoding="utf-8")
    loaded = load_trajectories(path)
    assert len(loaded) == 2


def test_empty_file(tmp_path):
    path = tmp_path / "traj.jsonl"
    save_trajectories([], path)
    assert load_trajectories(path) == []
