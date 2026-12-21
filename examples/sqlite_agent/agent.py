"""SQLite demo agent: the end-to-end example (DESIGN_V0_1.md §8).

A minimal tool-using agent - deliberately simple so that post-training gains
are attributable to the model, not framework complexity. ~60 lines, no
framework, just the standard OpenAI-style loop.
"""

import json
import sqlite3
from typing import Any

from easyagent.types import ToolResult

MAX_STEPS = 6

SYSTEM_PROMPT = """You are a SQL assistant. Answer the user's question about the database.

Rules:
1. Inspect the schema first (get_schema), then run SQL (run_sql).
2. When you know the final answer, reply with ONLY the answer wrapped in
   <response>...</response> tags - no explanations, no units, just the value.
3. Never invent data; query the database."""


def list_tables(db_path: str) -> str:
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        return json.dumps([r[0] for r in rows])
    finally:
        conn.close()


def get_schema(db_path: str, table: str) -> str:
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
        cols = [{"name": r[1], "type": r[2]} for r in rows]
        return json.dumps({table: cols})
    except sqlite3.Error as exc:
        return f"error: {exc}"
    finally:
        conn.close()


def run_sql(db_path: str, sql: str) -> str:
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(sql).fetchall()
        return "\n".join("|".join(str(c) for c in row) for row in rows) or "(empty)"
    except sqlite3.Error as exc:
        return f"error: {exc}"
    finally:
        conn.close()


TOOLS_SPEC = [
    {
        "type": "function",
        "function": {
            "name": "list_tables",
            "description": "List all tables in the database. Returns a JSON array.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_schema",
            "description": "Get column names and types of one table.",
            "parameters": {
                "type": "object",
                "properties": {"table": {"type": "string", "description": "table name"}},
                "required": ["table"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": "Execute a read-only SQL query and return rows as pipe-separated text.",
            "parameters": {
                "type": "object",
                "properties": {"sql": {"type": "string", "description": "the SQL query"}},
                "required": ["sql"],
            },
        },
    },
]


def _execute(db_path: str, name: str, arguments: str) -> ToolResult:
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else (arguments or {})
    except json.JSONDecodeError:
        args = {}
    try:
        if name == "list_tables":
            content = list_tables(db_path)
        elif name == "get_schema":
            content = get_schema(db_path, args.get("table", ""))
        elif name == "run_sql":
            content = run_sql(db_path, args.get("sql", ""))
        else:
            content = f"error: unknown tool {name}"
        return ToolResult(call_id="", name=name, content=content)
    except Exception as exc:  # noqa: BLE001 - tool errors are recorded, not raised
        return ToolResult(call_id="", name=name, content=str(exc), is_error=True)


def sqlite_agent(task, ctx) -> str:
    """The agent loop. `ctx.client` is the traced OpenAI-compatible client;
    db path comes in via ctx.extras['db_path']."""
    db_path = ctx.extras["db_path"]
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task.input},
    ]

    for _ in range(MAX_STEPS):
        response = ctx.client.chat.completions.create(
            model=ctx.extras.get("model", "Standard"),
            messages=messages,
            tools=TOOLS_SPEC,
        )
        message = response.choices[0].message
        tool_calls = getattr(message, "tool_calls", None)

        if not tool_calls:
            return message.content or ""

        for call in tool_calls:
            result = _execute(db_path, call.function.name, call.function.arguments)
            result.call_id = call.id
            ctx.collector.attach_tool_results([result])
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.function.name,
                                "arguments": call.function.arguments,
                            },
                        }
                    ],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result.content,
                }
            )

    return "MAX_STEPS_EXCEEDED"


__all__ = ["TOOLS_SPEC", "sqlite_agent"]
