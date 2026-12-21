"""Evaluation: run the task set against a model, report success rate.

Two entry points:
- eval_gather.py: collect trajectories + score them (evaluation mode)
- (training itself lives in easyagent.backend.train)

Usage:
    uv run python examples/sqlite_agent/eval_gather.py \
        --base-url https://cccn.apac.bosch.com:37495/vm-model/v1 \
        --api-key <key> --model Standard --limit 5
"""

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))

from agent import sqlite_agent  # noqa: E402
from setup_data import DB_PATH, TASKS_PATH  # noqa: E402

from easyagent import Task  # noqa: E402
from easyagent.adapter import Runner  # noqa: E402
from easyagent.answer import NOT_FOUND  # noqa: E402


def load_tasks(limit: int | None = None) -> list[Task]:
    tasks = []
    for line in TASKS_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            data = json.loads(line)
            tasks.append(Task(**data))
    return tasks[:limit] if limit else tasks


def score(trajectories) -> list[dict]:
    """Exact-match score on the <response> envelope (mirrors training reward)."""
    from easyagent.answer import extract_response, normalize_answer

    ground_truths = {}
    for line in TASKS_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            data = json.loads(line)
            ground_truths[data["id"]] = data["ground_truth"]

    results = []
    for traj in trajectories:
        expected = ground_truths.get(traj.task_id)
        got = traj.final_output or ""
        extracted = extract_response(got)
        ok = extracted != NOT_FOUND and normalize_answer(extracted) == normalize_answer(
            str(expected)
        )
        tool_calls = sum(len(t.tool_results) for t in traj.turns)
        retries = sum(1 for t in traj.turns for r in t.tool_results if r.is_error)
        results.append(
            {
                "task_id": traj.task_id,
                "score": 1.0 if ok else 0.0,
                "expected": str(expected),
                "got": extracted if extracted != NOT_FOUND else None,
                "tool_calls": tool_calls,
                "retries": retries,
                "status": traj.status,
            }
        )
    return results


def report(results: list[dict]) -> str:
    total = len(results)
    correct = sum(r["score"] for r in results)
    avg_calls = sum(r["tool_calls"] for r in results) / max(total, 1)
    retries = sum(r["retries"] for r in results)
    lines = [
        "# Evaluation Report",
        "",
        f"- Accuracy: {int(correct)}/{total} ({100 * correct / max(total, 1):.1f}%)",
        f"- Avg tool calls per task: {avg_calls:.2f}",
        f"- Total tool errors (retries): {retries}",
        "",
        "| task | ok | expected | got | tool_calls |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        mark = "Y" if r["score"] else "N"
        got = (r["got"] or "-")[:40].replace("|", "/")
        exp = r["expected"][:40].replace("|", "/")
        lines.append(f"| {r['task_id']} | {mark} | {exp} | {got} | {r['tool_calls']} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default=os.environ.get("AGENT_LLM_BASE_URL", "https://cccn.apac.bosch.com:37495/vm-model/v1"))
    parser.add_argument("--api-key", default=os.environ.get("AGENT_LLM_API_KEY", ""))
    parser.add_argument("--model", default=os.environ.get("AGENT_LLM_MODEL", "Standard"))
    parser.add_argument("--limit", type=int, default=None, help="only first N tasks")
    parser.add_argument("--out", default=str(HERE / "eval_before.jsonl"))
    parser.add_argument("--report", default=str(HERE / "report_before.md"))
    args = parser.parse_args()

    if not args.api_key:
        parser.error("--api-key or AGENT_LLM_API_KEY required")

    if not DB_PATH.exists() or not TASKS_PATH.exists():
        from setup_data import main as setup_main

        setup_main()

    from openai import OpenAI

    raw_client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    runner = Runner(
        agent=sqlite_agent,
        client=raw_client,  # Runner wraps it with TracedOpenAIClient itself
        trajectory_path=args.out,
        extras={"db_path": str(DB_PATH), "model": args.model},
    )

    tasks = load_tasks(args.limit)
    print(f"running {len(tasks)} tasks against {args.model} ...")
    trajectories = runner.gather(tasks)

    results = score(trajectories)
    text = report(results)
    Path(args.report).write_text(text, encoding="utf-8")
    print(text)
    print(f"\ntrajectories: {args.out}\nreport: {args.report}")


if __name__ == "__main__":
    main()
