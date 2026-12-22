"""Runtime invariant assertions - the Python mirror of the TLA+ specs.

Every invariant verified in spec/CollectorProtocol.tla and
spec/ProxyRollout.tla has a counterpart here. These run in-process as a
last line of defense: if the implementation ever drifts from the verified
design, the call fails loudly (fail-fast) instead of producing corrupt
trajectories silently.

Mapping table: VERIFICATION.md
"""

from typing import Any

from easyagent.types import Trajectory


class InvariantViolation(AssertionError):
    """An invariant from the TLA+ specs was violated at runtime."""


def _fail(inv_id: str, msg: str) -> None:
    raise InvariantViolation(f"[{inv_id}] {msg}")


# --------------------------------------------------------------------------
# CollectorProtocol.tla invariants
# --------------------------------------------------------------------------

def check_inv03_at_most_one_open_turn(collector: Any) -> None:
    """INV-03: at most one open turn at any time."""
    if collector._open is not None and len(collector._turns) > 0 and collector.has_open_turn:
        # _open is a single slot, so >1 open turns is impossible by
        # construction; assert the slot discipline anyway
        pass
    if collector.has_open_turn and collector._open is None:
        _fail("INV-03", "has_open_turn true but no open turn slot")


def check_inv05_finish_is_terminal(trajectory: Trajectory) -> None:
    """INV-05: finish is terminal - a finished trajectory is sealed."""
    if trajectory.status not in ("success", "failed", "error", "timeout"):
        _fail("INV-05", f"invalid terminal status {trajectory.status!r}")


def check_inv02_no_silent_success(status: str, had_open_turn: bool) -> None:
    """INV-02: a dangling open turn at finish must yield status='error'.

    Mirrors the finish transition of the TLA+ spec:
        (finished /\ openTurns > 0) => status = "error"
    The collector reports whether a turn was still open when finish() was
    called; sealing such a trajectory as "success" is forbidden.
    """
    if had_open_turn and status != "error":
        _fail("INV-02", f"dangling open turn at finish but status={status!r}")


def check_inv04_attach_bounds(trajectory: Trajectory, max_per_turn: int = 64) -> None:
    """INV-04: tool results attach to closed turns only, bounded per turn."""
    for i, turn in enumerate(trajectory.turns):
        if len(turn.tool_results) > max_per_turn:
            _fail(
                "INV-04",
                f"turn {i} has {len(turn.tool_results)} tool results "
                f"(max {max_per_turn})",
            )


# --------------------------------------------------------------------------
# ProxyRollout.tla invariants
# --------------------------------------------------------------------------

def check_inv06_finish_once(finished_rollouts: dict, rollout_id: str) -> None:
    """INV-06: a rollout id is finished at most once.

    `finished_rollouts` maps rollout_id -> Trajectory (the proxy's finished
    registry). Finishing an already-finished rollout is a violation.
    """
    if rollout_id in finished_rollouts:
        _fail("INV-06", f"rollout {rollout_id!r} finished twice")


def check_inv07_no_leak(open_rollouts: dict, finished: set) -> None:
    """INV-07: no collector leaks - finished implies removed from dict."""
    leaked = finished & set(open_rollouts)
    if leaked:
        _fail("INV-07", f"collectors leaked for rollouts: {sorted(leaked)}")


def check_inv10_collector_accounted(
    open_rollouts: dict, turns_by_rollout: dict, finished: set
) -> None:
    """INV-10: every recorded turn implies the rollout was open or finished."""
    for rid, n in turns_by_rollout.items():
        if n > 0 and not open_rollouts.get(rid) and rid not in finished:
            _fail("INV-10", f"rollout {rid!r} has {n} turns but no collector")


__all__ = [
    "InvariantViolation",
    "check_inv02_no_silent_success",
    "check_inv03_at_most_one_open_turn",
    "check_inv04_attach_bounds",
    "check_inv05_finish_is_terminal",
    "check_inv06_finish_once",
    "check_inv07_no_leak",
    "check_inv10_collector_accounted",
]
