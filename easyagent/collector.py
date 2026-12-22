"""TraceCollector: assembles turns into a trajectory.

The recording model (DESIGN_V0_1.md §3): a Turn is atomic around one LLM
call. The agent (or its wrapped client) reports the start of each LLM call;
the tool results triggered by that call are attached to the same turn.

Usage in an agent loop:

    collector = TraceCollector(task_id=..., rollout_id=...)
    turn = collector.begin_turn(request_messages=..., tools=...)
    ... model responds ...
    collector.end_turn(response_message=...)          # no tool calls -> done
    ... tools run ...
    collector.attach_tool_results(results)            # tool outputs recorded
    ... next begin_turn ...
    trajectory = collector.finish(final_output=..., status="success")
"""

import itertools
import time
from typing import Any

from pydantic import BaseModel

from easyagent._invariants import check_inv02_no_silent_success, check_inv04_attach_bounds
from easyagent.types import ToolResult, Trajectory, Turn


class _OpenTurn(BaseModel):
    turn: Turn
    started_at: float


class TraceCollector:
    """Accumulates one Trajectory. Not thread-safe: one collector per rollout."""

    def __init__(self, task_id: str, rollout_id: str):
        self.task_id = task_id
        self.rollout_id = rollout_id
        self._turns: list[Turn] = []
        self._events: list[dict[str, Any]] = []
        self._open: _OpenTurn | None = None
        self._turn_counter = itertools.count()

    @property
    def has_open_turn(self) -> bool:
        return self._open is not None

    def begin_turn(
        self,
        request_messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        prompt_token_ids: list[int] | None = None,
    ) -> None:
        """Record that an LLM call started. Must be closed with end_turn()."""
        if self._open is not None:
            raise RuntimeError("previous turn not closed: call end_turn() first")
        self._open = _OpenTurn(
            turn=Turn(
                request_messages=request_messages,
                tools=tools,
                response_message={},  # filled by end_turn
                prompt_token_ids=prompt_token_ids,
            ),
            started_at=time.time(),
        )
        self._events.append(
            {"type": "model_request", "turn_index": next(self._turn_counter), "ts": time.time()}
        )

    def end_turn(
        self,
        response_message: dict[str, Any],
        response_token_ids: list[int] | None = None,
    ) -> None:
        """Close the open turn with the assistant message the model produced."""
        if self._open is None:
            raise RuntimeError("no open turn: call begin_turn() first")
        turn = self._open.turn
        turn.response_message = response_message
        turn.response_token_ids = response_token_ids
        self._turns.append(turn)
        self._open = None

    def attach_tool_results(self, results: list[ToolResult]) -> None:
        """Attach tool outputs to the most recent (just closed) turn."""
        if self._open is not None:
            raise RuntimeError("turn still open: call end_turn() before attaching tool results")
        if not self._turns:
            raise RuntimeError("no completed turn to attach tool results to")
        self._turns[-1].tool_results.extend(results)

    def finish(
        self,
        final_output: str | None,
        status: str = "success",
        metadata: dict[str, Any] | None = None,
    ) -> Trajectory:
        """Seal the trajectory. The collector should not be reused afterwards."""
        had_open = self._open is not None
        if had_open:
            # A dangling turn means the agent died mid-call; keep what we have.
            status = "error"
            self._open = None
        self._events.append({"type": "reward", "ts": time.time(), "note": "pending"})
        trajectory = Trajectory(
            task_id=self.task_id,
            rollout_id=self.rollout_id,
            turns=self._turns,
            final_output=final_output,
            status=status,  # type: ignore[arg-type]
            events=self._events,
            metadata=metadata or {},
        )
        # Runtime mirror of TLA+ invariants (fail-fast on design drift)
        check_inv02_no_silent_success(status, had_open)
        check_inv04_attach_bounds(trajectory)
        return trajectory


__all__ = ["TraceCollector"]
