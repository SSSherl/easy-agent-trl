"""easy-agent-trl: lightweight adapter layer connecting existing agents to a TRL training loop."""

from easyagent.types import (
    Reward,
    Task,
    ToolCall,
    ToolResult,
    Trajectory,
    Turn,
)

__version__ = "0.1.0"

__all__ = [
    "Reward",
    "Task",
    "ToolCall",
    "ToolResult",
    "Trajectory",
    "Turn",
]
