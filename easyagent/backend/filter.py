"""Rejection sampling: keep good trajectories, drop the rest.

Rules (DESIGN_V0_1.md §7.1), all configurable:
- reward >= threshold: keep
- if a task ends up with nothing kept, keep its best trajectory anyway
  (top-1 fallback) so no task is entirely lost - a hard task still teaches
  "the least bad way we know".
- optional cap: keep at most `max_per_task` per task (best first).
"""

from collections import defaultdict

from easyagent.types import Trajectory


def filter_trajectories(
    trajectories: list[Trajectory],
    threshold: float = 1.0,
    max_per_task: int | None = None,
) -> tuple[list[Trajectory], dict]:
    """Return (kept_trajectories, stats).

    Trajectories without a reward are dropped (they were never scored).
    """
    by_task: dict[str, list[Trajectory]] = defaultdict(list)
    scored = [t for t in trajectories if t.reward is not None]
    unscored = len(trajectories) - len(scored)

    for traj in scored:
        by_task[traj.task_id].append(traj)

    kept: list[Trajectory] = []
    tasks_dropped = 0
    fallback_used = 0

    for _task_id, trajs in by_task.items():
        trajs.sort(key=lambda t: t.reward.score, reverse=True)
        above = [t for t in trajs if t.reward.score >= threshold]
        if above:
            batch = above[:max_per_task] if max_per_task else above
            kept.extend(batch)
        else:
            # fallback: keep the single best attempt for this task
            kept.append(trajs[0])
            fallback_used += 1
        if not above and (max_per_task == 0):
            tasks_dropped += 1

    stats = {
        "total": len(trajectories),
        "scored": len(scored),
        "unscored": unscored,
        "kept": len(kept),
        "tasks": len(by_task),
        "tasks_with_fallback": fallback_used,
    }
    return kept, stats


__all__ = ["filter_trajectories"]
