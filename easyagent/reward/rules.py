"""Built-in rule-based reward functions (v0.1).

Rule-based grading only: deterministic, free, and impossible to game.
Used for tasks with verifiable ground truth; LLM judging is a v0.2 slot for
open-ended tasks (DESIGN_V0_1.md §6.1).
"""

from easyagent.answer import extract_response, normalize_answer
from easyagent.reward.base import RewardFn
from easyagent.types import Reward, Task, Trajectory, Turn


def _count_metrics(turns: list[Turn]) -> dict[str, int]:
    """Process metrics recorded in reward.details (Claude cookbook insight):
    tool calls and retries. They never change the main score."""
    tool_calls = 0
    retries = 0
    for turn in turns:
        results = turn.tool_results or []
        tool_calls += len(results)
        retries += sum(1 for r in results if r.is_error)
    return {"tool_call_count": tool_calls, "retry_count": retries}


class ExactMatchReward:
    """Compare the final answer with ground_truth (both strings).

    The agent's final answer is extracted from the <response> envelope;
    a missing envelope scores 0. Numeric strings are normalized so "2.0"
    matches "2" and comma-grouped numbers still match.
    """

    def __call__(self, task: Task, trajectory: Trajectory, **kwargs) -> Reward:
        metrics = _count_metrics(trajectory.turns)
        expected = task.ground_truth
        got = trajectory.final_output

        if expected is None:
            return Reward(score=0.0, details={**metrics, "error": "task has no ground_truth"})
        if got is None:
            return Reward(score=0.0, details={**metrics, "error": "no final_output"})

        got_extracted = extract_response(got)
        if got_extracted == "NOT_FOUND":
            return Reward(score=0.0, details={**metrics, "error": "missing <response> envelope"})

        score = 1.0 if normalize_answer(got_extracted) == normalize_answer(str(expected)) else 0.0
        return Reward(
            score=score,
            details={**metrics, "expected": str(expected), "got": got_extracted},
        )


def _as_row_set(result: str) -> frozenset[tuple[str, ...]]:
    """Parse a CSV-ish table string into an order-insensitive row set.

    Rows are line-separated, columns are pipe-separated. A single header-like
    first line (a line whose cells are all non-numeric while later rows have
    numeric cells) is dropped; column values are kept as-is so that string
    comparisons stay strict. Row order is ignored: result sets in SQL are
    unordered unless ORDER BY is requested (kept simple in v0.1).
    """
    lines = [line.strip() for line in (result or "").strip().splitlines() if line.strip()]
    if not lines:
        return frozenset()
    rows = [tuple(cell.strip() for cell in line.split("|")) for line in lines]

    def _is_number(cell: str) -> bool:
        try:
            float(cell)
            return True
        except ValueError:
            return False

    has_header = len(rows) > 1 and all(not _is_number(c) for c in rows[0]) and any(
        _is_number(c) for row in rows[1:] for c in row
    )
    # A single-row result where some cell is numeric cannot be a header row,
    # but a single text-only cell may still be data (e.g. SELECT name ...).
    if len(rows) == 1 and _is_number(rows[0][-1]):
        return frozenset(rows)
    data = rows[1:] if has_header else rows
    return frozenset(data)


class SqlResultMatchReward:
    """Grade by executing the final SQL against the task's database.

    Expects task.metadata to carry:
    - "db_path": path to the SQLite file the agent also ran against
    - "ground_truth_result": the correct result table as a CSV-ish string
      ("name|age" header + rows); compared order-insensitively.

    The executed SQL is taken from the last tool call named in
    task.metadata["sql_tool"] (default "run_sql"). Empty/failed/missing SQL
    all score 0.
    """

    def __call__(self, task: Task, trajectory: Trajectory, **kwargs) -> Reward:
        import sqlite3

        metrics = _count_metrics(trajectory.turns)
        db_path = task.metadata.get("db_path")
        expected_result = task.metadata.get("ground_truth_result")
        sql_tool = task.metadata.get("sql_tool", "run_sql")

        if not db_path or expected_result is None:
            return Reward(
                score=0.0,
                details={
                    **metrics,
                    "error": "task metadata missing db_path or ground_truth_result",
                },
            )

        sql = None
        for turn in reversed(trajectory.turns):
            for call in reversed(turn.response_message.get("tool_calls") or []):
                name = call.get("function", {}).get("name")
                if name == sql_tool:
                    args = call.get("function", {}).get("arguments") or {}
                    if isinstance(args, str):
                        import json

                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {}
                    sql = args.get("sql") or args.get("query")
                    break
            if sql:
                break

        if not sql:
            return Reward(score=0.0, details={**metrics, "error": f"no {sql_tool} call found"})

        try:
            conn = sqlite3.connect(db_path)
            try:
                cursor = conn.execute(sql)
                actual = "\n".join("|".join(str(cell) for cell in row) for row in cursor.fetchall())
            finally:
                conn.close()
        except sqlite3.Error as exc:
            return Reward(score=0.0, details={**metrics, "error": f"sql failed: {exc}", "sql": sql})

        expected_rows = _as_row_set(expected_result)
        actual_rows = _as_row_set(actual)
        score = 1.0 if actual_rows == expected_rows else 0.0
        return Reward(
            score=score,
            details={
                **metrics,
                "sql": sql,
                "rows_matched": len(actual_rows & expected_rows),
                "rows_expected": len(expected_rows),
            },
        )


EXACT_MATCH = ExactMatchReward()
SQL_RESULT_MATCH = SqlResultMatchReward()

__all__ = [
    "EXACT_MATCH",
    "SQL_RESULT_MATCH",
    "ExactMatchReward",
    "RewardFn",
    "SqlResultMatchReward",
]
