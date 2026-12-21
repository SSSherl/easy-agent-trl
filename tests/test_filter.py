"""Tests for rejection sampling filter."""

from easyagent import Reward, Trajectory
from easyagent.backend.filter import filter_trajectories


def traj(task_id, rollout_id, score):
    t = Trajectory(task_id=task_id, rollout_id=rollout_id, turns=[], final_output="x")
    if score is not None:
        t.reward = Reward(score=score)
    return t


def test_threshold_keeps_good():
    trajs = [traj("t1", "r1", 1.0), traj("t1", "r2", 0.0)]
    kept, stats = filter_trajectories(trajs, threshold=1.0)
    assert [t.rollout_id for t in kept] == ["r1"]
    assert stats["kept"] == 1


def test_fallback_top1_when_all_bad():
    trajs = [traj("t1", "r1", 0.2), traj("t1", "r2", 0.5)]
    kept, stats = filter_trajectories(trajs, threshold=1.0)
    assert [t.rollout_id for t in kept] == ["r2"]
    assert stats["tasks_with_fallback"] == 1


def test_max_per_task_cap():
    trajs = [traj("t1", f"r{i}", 1.0) for i in range(5)]
    kept, stats = filter_trajectories(trajs, threshold=0.5, max_per_task=2)
    assert len(kept) == 2
    assert stats["kept"] == 2


def test_unscored_dropped():
    trajs = [traj("t1", "r1", 1.0), traj("t1", "r2", None)]
    kept, stats = filter_trajectories(trajs, threshold=1.0)
    assert [t.rollout_id for t in kept] == ["r1"]
    assert stats["unscored"] == 1


def test_multi_task_independent():
    trajs = [
        traj("t1", "r1", 1.0),
        traj("t1", "r2", 0.0),
        traj("t2", "r3", 0.0),
        traj("t2", "r4", 0.1),
    ]
    kept, _ = filter_trajectories(trajs, threshold=1.0)
    ids = {t.rollout_id for t in kept}
    assert ids == {"r1", "r4"}  # r1 passes; t2 falls back to its best


def test_empty_input():
    kept, stats = filter_trajectories([], threshold=1.0)
    assert kept == []
    assert stats["total"] == 0
