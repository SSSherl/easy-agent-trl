"""Tests for runtime invariant assertions (mirror of TLA+ specs).

Each test proves the Python invariant checker catches what the TLA+ spec
forbids - the link between spec/ and implementation.
"""

import pytest

from easyagent._invariants import (
    InvariantViolation,
    check_inv02_no_silent_success,
    check_inv04_attach_bounds,
    check_inv05_finish_is_terminal,
    check_inv06_finish_once,
    check_inv07_no_leak,
    check_inv10_collector_accounted,
)
from easyagent.collector import TraceCollector
from easyagent.types import ToolResult, Trajectory


def good_trajectory() -> Trajectory:
    c = TraceCollector(task_id="t", rollout_id="r")
    c.begin_turn(request_messages=[{"role": "user", "content": "q"}])
    c.end_turn(response_message={"role": "assistant", "content": "a"})
    c.attach_tool_results([ToolResult(call_id="c1", name="f", content="x")])
    return c.finish(final_output="a", status="success")


class TestCollectorInvariants:
    def test_inv02_catches_dangling_success(self):
        # drift: a turn was open at finish but status was sealed as success
        with pytest.raises(InvariantViolation, match="INV-02"):
            check_inv02_no_silent_success(status="success", had_open_turn=True)

    def test_inv02_passes_clean_trajectory(self):
        check_inv02_no_silent_success(status="success", had_open_turn=False)

    def test_inv02_passes_error_with_open_turn(self):
        check_inv02_no_silent_success(status="error", had_open_turn=True)

    def test_inv02_collector_finish_with_dangling_turn_is_error(self):
        """The collector itself converts dangling turns to error (spec rule)."""
        c = TraceCollector(task_id="t", rollout_id="r")
        c.begin_turn(request_messages=[])
        traj = c.finish(final_output=None, status="success")  # collector overrides
        assert traj.status == "error"

    def test_inv04_catches_tool_flood(self):
        traj = good_trajectory()
        flood = [ToolResult(call_id=f"c{i}", name="f", content="x") for i in range(100)]
        traj.turns[0].tool_results = flood
        with pytest.raises(InvariantViolation, match="INV-04"):
            check_inv04_attach_bounds(traj, max_per_turn=64)

    def test_inv05_rejects_bad_status(self):
        traj = good_trajectory()
        traj.status = "weird"
        with pytest.raises(InvariantViolation, match="INV-05"):
            check_inv05_finish_is_terminal(traj)


class TestProxyInvariants:
    def test_inv06_catches_double_finish(self):
        finished = {"r1": None}
        with pytest.raises(InvariantViolation, match="INV-06"):
            check_inv06_finish_once(finished, "r1")

    def test_inv06_allows_unknown_rollout(self):
        check_inv06_finish_once({}, "r9")

    def test_inv07_catches_leak(self):
        with pytest.raises(InvariantViolation, match="INV-07"):
            check_inv07_no_leak({"r1": "collector"}, {"r1"})

    def test_inv07_passes_clean_state(self):
        check_inv07_no_leak({"r2": "collector"}, {"r1"})

    def test_inv10_catches_orphan_turns(self):
        with pytest.raises(InvariantViolation, match="INV-10"):
            check_inv10_collector_accounted({}, {"r1": 3}, set())

    def test_inv10_passes_accounted_turns(self):
        check_inv10_collector_accounted({"r1": "c"}, {"r1": 3}, set())
        check_inv10_collector_accounted({}, {"r1": 3}, {"r1"})


class TestProxyFinishHook:
    def test_finish_twice_raises_invariant(self):
        """Integration: proxy.finish() enforces INV-06 at runtime.

        The second finish raises InvariantViolation inside the request
        handler; FastAPI surfaces it as a 500 rather than silently
        recording a duplicate trajectory (fail-fast beats fail-wrong).
        """
        from fastapi.testclient import TestClient

        from easyagent.adapter.proxy import create_app

        app = create_app(upstream_base_url="http://unused.test")
        with TestClient(app, raise_server_exceptions=True) as client:
            rid = "twice-test"
            client.post(
                f"/proxy/rollout/{rid}/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "q"}]},
            )
            r1 = client.post(f"/rollout/{rid}/finish", json={"final_output": "x"})
            assert r1.status_code == 200
            with pytest.raises(InvariantViolation, match="INV-06"):
                client.post(f"/rollout/{rid}/finish", json={"final_output": "x"})
