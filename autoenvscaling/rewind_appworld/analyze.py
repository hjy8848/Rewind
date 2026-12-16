"""Summarize the official scores and measured costs of a paired AppWorld pilot."""

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from math import ceil
from pathlib import Path
from statistics import median

from autoenvscaling.rewind.runtime import load_jsonl_rows


def distribution(values):
    values = sorted(values)
    if not values:
        return None
    return {"p50": median(values), "p90": values[ceil(0.9 * len(values)) - 1], "max": values[-1]}


def analyze(records, *, group_size, elapsed=None):
    # A resumed run can contain several attempts at a sample. Use the most recent result.
    unique = {(row["task_id"], row["k"], row["sample"]): row for row in records}
    by_start = defaultdict(list)
    for row in unique.values():
        by_start[row["k"]].append(row)
    result = {}
    for k, rows in sorted(by_start.items()):
        groups = defaultdict(list)
        ok = [row for row in rows if row["status"] == "ok"]
        for row in ok:
            groups[row["task_id"]].append(row["success"])
        complete = [rewards for rewards in groups.values() if len(rewards) == group_size]
        turns = [turn for row in ok for turn in row["turn_log"]]
        result[k] = {
            "attempted": len(rows), "scored": len(ok), "successes": sum(row["success"] for row in ok),
            "statuses": dict(Counter(row["status"] for row in rows)),
            "groups_expected": len({row["task_id"] for row in rows}),
            "groups_complete": len(complete),
            "groups_with_variance": sum(any(rewards) and not all(rewards) for rewards in complete),
            "per_task": {task: {"successes": sum(rewards), "scored": len(rewards)}
                         for task, rewards in sorted(groups.items())},
            "turns_per_episode": distribution(row["turns"] for row in ok),
            "output_tokens_per_episode": distribution(row["completion_tokens"] for row in ok),
            "max_context_tokens_per_episode": distribution(
                max((turn["prompt_tokens"] + turn["completion_tokens"] for turn in row["turn_log"]), default=0)
                for row in ok
            ),
            "input_tokens": sum(row["prompt_tokens"] for row in ok),
            "output_tokens": sum(row["completion_tokens"] for row in ok),
            "turn_seconds": distribution(turn["seconds"] for turn in turns),
            "episode_wall_seconds": distribution(row["wall_s"] for row in ok),
            "worker_wall_seconds": distribution(row["elapsed_s"] for row in rows),
            "turn_kinds": dict(Counter(turn["kind"] for turn in turns)),
            "finish_reasons": dict(Counter(turn["finish_reason"] for turn in turns)),
        }
    totals = {"unique_rollouts": len(unique), "starts": result}
    if elapsed and elapsed > 0:
        totals["wall_seconds"] = elapsed
        totals["rollouts_per_minute"] = 60 * len(unique) / elapsed
        totals["scored_rollouts_per_minute"] = 60 * sum(row["scored"] for row in result.values()) / elapsed
        totals["scored_output_tokens_per_second"] = sum(row["output_tokens"] for row in result.values()) / elapsed
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--group-size", type=int, default=4)
    args = parser.parse_args()
    root = args.directory
    rows = load_jsonl_rows(root / "rollouts.jsonl", allow_truncated_tail=True)
    end_file = root / "finished_at.txt"
    elapsed = None
    if end_file.is_file():
        elapsed = (datetime.fromisoformat(end_file.read_text().strip())
                   - datetime.fromisoformat((root / "started_at.txt").read_text().strip())).total_seconds()
    print(json.dumps(analyze(rows, group_size=args.group_size, elapsed=elapsed), indent=2))


if __name__ == "__main__":
    main()
