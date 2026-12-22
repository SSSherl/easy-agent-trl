"""Compare two evaluation runs (before/after training) -> comparison report.

Reads two trajectory JSONL files (produced by eval_gather.py), rescores both
against the task set, and emits a markdown comparison: overall accuracy,
per-task deltas, process metrics (tool calls, retries).
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from eval_gather import score  # noqa: E402

from easyagent.storage import load_trajectories  # noqa: E402


def compare(before_path: Path, after_path: Path, tasks_path: Path | None = None) -> str:
    if tasks_path:
        global TASKS_PATH
        import eval_gather as eg

        eg.TASKS_PATH = tasks_path

    before_trajs = load_trajectories(before_path)
    after_trajs = load_trajectories(after_path)
    before = {r["task_id"]: r for r in score(before_trajs)}
    after = {r["task_id"]: r for r in score(after_trajs)}

    task_ids = sorted(set(before) | set(after))
    n = len(task_ids)
    b_correct = sum(before[t]["score"] for t in task_ids if t in before)
    a_correct = sum(after[t]["score"] for t in task_ids if t in after)
    b_calls = sum(before[t]["tool_calls"] for t in task_ids if t in before) / max(n, 1)
    a_calls = sum(after[t]["tool_calls"] for t in task_ids if t in after) / max(n, 1)
    b_retries = sum(before[t]["retries"] for t in task_ids if t in before)
    a_retries = sum(after[t]["retries"] for t in task_ids if t in after)

    lines = [
        "# Before / After Training Comparison",
        "",
        f"- Before: {int(b_correct)}/{n} ({100 * b_correct / max(n, 1):.1f}%)",
        f"- After:  {int(a_correct)}/{n} ({100 * a_correct / max(n, 1):.1f}%)",
        f"- Delta:  {100 * (a_correct - b_correct) / max(n, 1):+.1f} pp",
        f"- Avg tool calls: {b_calls:.2f} -> {a_calls:.2f}",
        f"- Tool errors (retries): {b_retries} -> {a_retries}",
        "",
        "| task | before | after |",
        "|---|---|---|",
    ]
    for t in task_ids:
        b = before.get(t)
        a = after.get(t)
        lines.append(
            f"| {t} | {'Y' if b and b['score'] else 'N'} | {'Y' if a and a['score'] else 'N'} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", required=True, help="trajectory JSONL before training")
    parser.add_argument("--after", required=True, help="trajectory JSONL after training")
    parser.add_argument("--out", default="report_compare.md")
    args = parser.parse_args()

    text = compare(Path(args.before), Path(args.after))
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    print(f"\nsaved: {args.out}")


if __name__ == "__main__":
    main()
