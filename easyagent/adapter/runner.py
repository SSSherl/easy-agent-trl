"""Runner: execute an agent on tasks and persist trajectories.

The runner owns the boilerplate (rollout ids, collector lifecycle, JSONL
flush) so an integration is three steps:

    runner = Runner(agent=my_agent, trajectory_path="traj.jsonl")
    trajectories = runner.gather(tasks)     # run + record + save
    # scoring trajectories is a separate step (easyagent.reward)
"""

import itertools
import time
import uuid
from collections.abc import Callable, Iterable
from typing import Any

from easyagent.adapter.openai_client import TracedOpenAIClient
from easyagent.collector import TraceCollector
from easyagent.storage import append_trajectory
from easyagent.types import Task, Trajectory

AgentFunction = Callable[[Task, Any], str]


class RunContext:
    """What we hand the agent: a live collector and any extras it needs.

    The agent should treat ``ctx.client`` as THE model client (it records),
    and either call ``ctx.collector`` methods directly or let the traced
    client do it. ``extras`` carries user-provided handles (e.g. the sqlite
    connection or tool registry).
    """

    def __init__(
        self,
        collector: TraceCollector,
        client: Any,
        extras: dict[str, Any] | None = None,
    ):
        self.collector = collector
        self.client = client
        self.extras = extras or {}


class Runner:
    """Runs an agent over tasks, recording one trajectory per run.

    agent signature: ``agent(task, ctx) -> final_output:str``.
    Whatever the agent returns becomes ``trajectory.final_output``; exceptions
    are captured as status="error" trajectories (a crashed attempt is still
    training signal once scored 0, so we keep it).
    """

    def __init__(
        self,
        agent: AgentFunction,
        client: Any,
        trajectory_path: str | None = None,
        extras: dict[str, Any] | None = None,
        rollout_prefix: str = "r",
    ):
        self.agent = agent
        self.client = client
        self.trajectory_path = trajectory_path
        self.extras = extras or {}
        self._rollout_ids = itertools.count()
        self._prefix = rollout_prefix

    def run(self, task: Task) -> Trajectory:
        """Run one task -> one trajectory (also appended to trajectory_path)."""
        rollout_id = f"{self._prefix}-{uuid.uuid4().hex[:8]}-{next(self._rollout_ids)}"
        collector = TraceCollector(task_id=task.id, rollout_id=rollout_id)
        # The agent gets a recording client, never the raw one: if it calls
        # the model, the call lands in the trajectory. Already-traced clients
        # (or mocks) pass through unchanged.
        client = self.client
        if not isinstance(client, TracedOpenAIClient):
            client = TracedOpenAIClient(client, collector)
        ctx = RunContext(collector=collector, client=client, extras=self.extras)

        status = "success"
        final_output: str | None = None
        started = time.time()
        try:
            final_output = self.agent(task, ctx)
        except Exception as exc:  # noqa: BLE001 - a crashed rollout is data
            status = "error"
            final_output = None
            ctx.extras.setdefault("errors", []).append(f"{type(exc).__name__}: {exc}")
        duration = time.time() - started

        trajectory = collector.finish(final_output=final_output, status=status)
        trajectory.metadata = {**trajectory.metadata, "duration": duration}
        if self.trajectory_path:
            append_trajectory(trajectory, self.trajectory_path)
        return trajectory

    def gather(self, tasks: Iterable[Task]) -> list[Trajectory]:
        """Run all tasks sequentially. v0.1 is sequential on purpose:
        a local single-GPU model is the bottleneck anyway; parallelism comes
        with the proxy mode later."""
        return [self.run(task) for task in tasks]


__all__ = ["Runner", "RunContext"]
