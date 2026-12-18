import json
import sqlite3

import pytest

from easyagent import Reward, Task, ToolResult, Trajectory, Turn
from easyagent.reward import EXACT_MATCH, SQL_RESULT_MATCH


def make_traj(final_output=None, tool_calls=None, tool_results=None):
    calls = tool_calls or []
    return Trajectory(
        task_id="t1",
        rollout_id="r1",
        turns=[
            Turn(
                request_messages=[{"role": "user", "content": "q"}],
                response_message={"role": "assistant", "content": "thinking", "tool_calls": calls},
                tool_results=tool_results or [],
            )
        ],
        final_output=final_output,
        status="success",
    )


class TestExactMatch:
    def test_correct(self):
        task = Task(id="t", input="q", ground_truth="42")
        traj = make_traj(final_output="<response>42</response>")
        reward = EXACT_MATCH(task, traj)
        assert reward.score == 1.0

    def test_numeric_normalization(self):
        task = Task(id="t", input="q", ground_truth="2")
        traj = make_traj(final_output="<response>2.0</response>")
        assert EXACT_MATCH(task, traj).score == 1.0

        task2 = Task(id="t", input="q", ground_truth="11614.72")
        traj2 = make_traj(final_output="<response>11,614.72</response>")
        assert EXACT_MATCH(task2, traj2).score == 1.0

    def test_wrong_answer(self):
        task = Task(id="t", input="q", ground_truth="42")
        traj = make_traj(final_output="<response>43</response>")
        reward = EXACT_MATCH(task, traj)
        assert reward.score == 0.0
        assert reward.details["got"] == "43"

    def test_case_insensitive(self):
        task = Task(id="t", input="q", ground_truth="Alice")
        traj = make_traj(final_output="<response>alice</response>")
        assert EXACT_MATCH(task, traj).score == 1.0

    def test_missing_envelope_scores_zero(self):
        task = Task(id="t", input="q", ground_truth="42")
        traj = make_traj(final_output="the answer is 42")
        reward = EXACT_MATCH(task, traj)
        assert reward.score == 0.0
        assert reward.details["error"] == "missing <response> envelope"

    def test_no_final_output(self):
        task = Task(id="t", input="q", ground_truth="42")
        traj = make_traj(final_output=None)
        assert EXACT_MATCH(task, traj).score == 0.0

    def test_no_ground_truth(self):
        task = Task(id="t", input="q")
        traj = make_traj(final_output="<response>42</response>")
        assert EXACT_MATCH(task, traj).score == 0.0

    def test_details_include_metrics(self):
        task = Task(id="t", input="q", ground_truth="42")
        traj = Trajectory(
            task_id="t",
            rollout_id="r1",
            turns=[
                Turn(
                    request_messages=[],
                    response_message={"role": "assistant"},
                    tool_results=[
                        ToolResult(call_id="c1", name="f", content="ok"),
                        ToolResult(call_id="c2", name="f", content="boom", is_error=True),
                    ],
                )
            ],
            final_output="<response>42</response>",
        )
        reward = EXACT_MATCH(task, traj)
        assert reward.details["tool_call_count"] == 2
        assert reward.details["retry_count"] == 1


class TestSqlResultMatch:
    @pytest.fixture()
    def db(self, tmp_path):
        path = tmp_path / "test.sqlite"
        conn = sqlite3.connect(path)
        conn.execute("CREATE TABLE users (id INTEGER, name TEXT, age INTEGER)")
        conn.executemany(
            "INSERT INTO users VALUES (?, ?, ?)",
            [(1, "Alice", 30), (2, "Bob", 25), (3, "Carol", 35)],
        )
        conn.commit()
        conn.close()
        return str(path)

    def make_sql_task(self, db, ground_truth_result):
        return Task(
            id="t",
            input="q",
            metadata={"db_path": db, "ground_truth_result": ground_truth_result},
        )

    def sql_call(self, sql):
        return [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "run_sql", "arguments": json.dumps({"sql": sql})},
            }
        ]

    def test_correct(self, db):
        task = self.make_sql_task(db, "name|age\nAlice|30\nBob|25")
        traj = make_traj(tool_calls=self.sql_call("SELECT name, age FROM users WHERE age < 31"))
        reward = SQL_RESULT_MATCH(task, traj)
        assert reward.score == 1.0

    def test_row_order_insensitive(self, db):
        task = self.make_sql_task(db, "name|age\nAlice|30\nBob|25")
        sql = "SELECT name, age FROM users WHERE age < 31 ORDER BY name DESC"
        traj = make_traj(tool_calls=self.sql_call(sql))
        assert SQL_RESULT_MATCH(task, traj).score == 1.0

    def test_wrong_rows(self, db):
        task = self.make_sql_task(db, "name|age\nAlice|30")
        traj = make_traj(tool_calls=self.sql_call("SELECT name, age FROM users WHERE age > 28"))
        reward = SQL_RESULT_MATCH(task, traj)
        assert reward.score == 0.0
        assert reward.details["rows_matched"] == 1
        assert reward.details["rows_expected"] == 1

    def test_sql_error_scores_zero(self, db):
        task = self.make_sql_task(db, "name|age\nAlice|30")
        traj = make_traj(tool_calls=self.sql_call("SELECT nope FROM missing_table"))
        reward = SQL_RESULT_MATCH(task, traj)
        assert reward.score == 0.0
        assert reward.details["error"].startswith("sql failed")

    def test_no_sql_call(self, db):
        task = self.make_sql_task(db, "name|age\nAlice|30")
        traj = make_traj()
        reward = SQL_RESULT_MATCH(task, traj)
        assert reward.score == 0.0
        assert "no run_sql call" in reward.details["error"]

    def test_string_arguments_accepted(self, db):
        task = self.make_sql_task(db, "name|age\nAlice|30")
        args = '{"sql": "SELECT name, age FROM users WHERE age = 30"}'
        calls = [
            {"id": "c1", "type": "function", "function": {"name": "run_sql", "arguments": args}}
        ]
        traj = make_traj(tool_calls=calls)
        assert SQL_RESULT_MATCH(task, traj).score == 1.0

    def test_missing_metadata(self):
        task = Task(id="t", input="q")
        traj = make_traj(tool_calls=self.sql_call("SELECT 1"))
        assert SQL_RESULT_MATCH(task, traj).score == 0.0

    def test_custom_tool_name(self, db):
        task = Task(
            id="t",
            input="q",
            metadata={
                "db_path": db,
                "ground_truth_result": "1",
                "sql_tool": "query_db",
            },
        )
        calls = [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "query_db", "arguments": json.dumps({"sql": "SELECT 1"})},
            }
        ]
        traj = make_traj(tool_calls=calls)
        assert SQL_RESULT_MATCH(task, traj).score == 1.0

    def test_process_metrics_present(self, db):
        task = self.make_sql_task(db, "name|age\nAlice|30")
        result = ToolResult(call_id="c1", name="run_sql", content="Alice|30", is_error=False)
        traj = make_traj(
            tool_calls=self.sql_call("SELECT name, age FROM users WHERE age = 30"),
            tool_results=[result],
        )
        reward = SQL_RESULT_MATCH(task, traj)
        assert reward.details["tool_call_count"] == 1


def test_reward_fn_protocol_satisfied():
    assert callable(EXACT_MATCH)
    assert callable(SQL_RESULT_MATCH)
    assert isinstance(Reward(score=1.0).score, float)
