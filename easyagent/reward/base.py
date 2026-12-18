"""Reward function protocol.

A RewardFn scores a finished trajectory. It must be deterministic and cheap;
it never runs a model in v0.1 (LLM-as-a-judge is a v0.2 slot for open-ended
tasks where programmatic verification is impossible - see DESIGN_V0_1.md §6.1).
"""

from collections.abc import Callable
from typing import Any

from easyagent.types import Reward, Task, Trajectory

RewardFn = Callable[..., Reward]


def score(task: Task, trajectory: Trajectory, fn: RewardFn, **kwargs: Any) -> Reward:
    """Apply a reward function with the shared contract:

    - Pure function of (task, trajectory).
    - Malformed output must not raise; return score 0.0 with an error note in
      details instead (a broken trajectory is a failed attempt, not a bug).
    """
    return fn(task, trajectory, **kwargs)


__all__ = ["RewardFn", "score"]
