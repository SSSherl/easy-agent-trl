"""JSONL persistence for trajectories.

One Trajectory per line, UTF-8, append-friendly. This is the interchange
format between gather (collect) and train (convert/filter) steps, so it must
stay stable.
"""

from pathlib import Path

from easyagent.types import Trajectory


def save_trajectories(trajectories: list[Trajectory], path: str | Path) -> None:
    """Write trajectories to a JSONL file (overwrites)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for traj in trajectories:
            f.write(traj.model_dump_json() + "\n")


def append_trajectory(trajectory: Trajectory, path: str | Path) -> None:
    """Append a single trajectory (for streaming collection runs)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(trajectory.model_dump_json() + "\n")


def load_trajectories(path: str | Path) -> list[Trajectory]:
    """Read trajectories from a JSONL file. Blank lines are skipped."""
    path = Path(path)
    trajectories = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                trajectories.append(Trajectory.model_validate_json(line))
    return trajectories


__all__ = ["append_trajectory", "load_trajectories", "save_trajectories"]
