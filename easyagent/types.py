"""Core data model: the single source of truth for the whole project.

Human summary:
- Task        one question/problem given to an agent.
- Turn        one LLM call: what the model saw, said, and which tools fired.
- ToolCall    a tool invocation requested by the model.
- ToolResult  what the tool returned.
- Trajectory  the full recording of one rollout (ordered turns + final answer).
- Reward      one score plus per-item details.

Design notes (see docs/DESIGN_V0_1.md):
- A Turn is atomic around the LLM call; tool results attach to the turn that
  triggered them. This makes loss masking trivial later: tokens produced by the
  model train, tokens returned by tools do not.
- Trajectory is shared by SFT (v0.1) and online RL (v0.3) - no SFT-only shortcuts.
- token id fields are optional from day one so online RL can slot in later
  without a schema migration.
"""

from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    """A tool invocation requested by the model."""

    call_id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    """What a tool returned (or the error it raised)."""

    call_id: str
    name: str
    content: str
    is_error: bool = False


class Turn(BaseModel):
    """One LLM call plus the tool results it triggered.

    request_messages is the full context the model saw this turn (system,
    history, prior tool results). response_message is the assistant message
    the model produced (content and/or tool_calls), in OpenAI message format.
    """

    request_messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    response_message: dict[str, Any]
    tool_results: list[ToolResult] = Field(default_factory=list)
    # Exact token ids from the serving engine when available (anti
    # retokenization-drift). Optional in v0.1; consumed by online RL in v0.3.
    prompt_token_ids: list[int] | None = None
    response_token_ids: list[int] | None = None


class Reward(BaseModel):
    """A score plus details.

    score is the primary signal (task success / rule result).
    details holds process metrics (tool_call_count, retry_count, duration)
    and per-item breakdowns; it never overrides `score`.
    """

    score: float
    details: dict[str, Any] = Field(default_factory=dict)


TrajectoryStatus = Literal["success", "failed", "error", "timeout"]


class Trajectory(BaseModel):
    """The full recording of one rollout.

    One task sampled N times yields N trajectories with distinct rollout_ids.
    """

    task_id: str
    rollout_id: str
    turns: list[Turn] = Field(default_factory=list)
    final_output: str | None = None
    status: TrajectoryStatus = "success"
    reward: Reward | None = None
    events: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Task(BaseModel):
    """One problem given to the agent."""

    id: str
    input: Any
    ground_truth: Any | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
