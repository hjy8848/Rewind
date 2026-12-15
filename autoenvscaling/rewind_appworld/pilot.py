"""Base-model pilot: success, turns, tokens and time at k=0 versus later validated starts."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from autoenvscaling.rewind.runtime import append_jsonl, load_jsonl_rows

from .rollout import RolloutSpec, run_many
from .solver import EpisodeConfig


def select_specs(rows, *, root, url, model, samples, max_tasks, starts, episode, api_timeout):
    """k=0 for every chosen task, plus its later validated starts (up to `starts` of them)."""
    specs = []
    usable = [row for row in rows if "error" not in row and len(row.get("starts", [])) > 1][:max_tasks]
    for row in usable:
        later = row["starts"][1:][:starts]
        for start in [row["starts"][0], *later]:
            for sample in range(samples):
                specs.append(RolloutSpec(
                    task_id=row["task_id"], statement=start["statement"], source_sha256=row["source_sha256"],
                    state_sha256=start["state_sha256"], k=start["k"], root=root, url=url, model=model,
                    sample=sample, seed=1000 * sample, api_timeout=api_timeout, episode=episode))
    return specs


def summarize(records):
    groups = defaultdict(list)
    for record in records:
        groups["k0" if record["k"] == 0 else "later"].append(record)
    out = {}
    for name, items in groups.items():
        scored = [r for r in items if r["status"] == "ok"]
        n = max(len(scored), 1)
        out[name] = {
            "rollouts": len(items), "scored": len(scored),
            "infra": {s: sum(r["status"] == s for r in items) for s in sorted({r["status"] for r in items}) if s != "ok"},
            "success": round(sum(r["success"] for r in scored) / n, 4),
            "mean_turns": round(sum(r["turns"] for r in scored) / n, 2),
            "invalid_code": sum(r["invalid_code"] for r in scored),
            "execution_errors": sum(r["execution_errors"] for r in scored),
            "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in scored) / n),
            "mean_completion_tokens": round(sum(r["completion_tokens"] for r in scored) / n),
            "mean_wall_s": round(sum(r["wall_s"] for r in scored) / n, 1),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="AppWorld root with official train data")
    parser.add_argument("--oracle", type=Path, required=True, help="oracle.jsonl from scan.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--url", required=True, help="OpenAI-compatible base URL, e.g. http://host:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--starts", type=int, default=1, help="later starts per task")
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--wall-timeout", type=float, default=900)
    parser.add_argument("--api-timeout", type=int, default=30)
    args = parser.parse_args()
    episode = EpisodeConfig(max_turns=args.max_turns, max_tokens=args.max_tokens, thinking=not args.no_thinking)
    rows = load_jsonl_rows(args.oracle)
    specs = select_specs(rows, root=args.root, url=args.url, model=args.model, samples=args.samples,
                         max_tasks=args.tasks, starts=args.starts, episode=episode, api_timeout=args.api_timeout)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "rollouts.jsonl"
    done = {(r["task_id"], r["k"], r["sample"]) for r in load_jsonl_rows(path, allow_truncated_tail=True)
            if r["status"] == "ok"} if path.is_file() else set()
    todo = [s for s in specs if (s.task_id, s.k, s.sample) not in done]
    print(f"{len(specs)} rollouts, {len(todo)} to run", flush=True)
    for record in run_many(todo, workers=args.workers, wall_timeout=args.wall_timeout):
        append_jsonl(path, record, fsync=True)
        print(record["task_id"], f"k={record['k']}", record["status"], record.get("success"), flush=True)
    summary = summarize(load_jsonl_rows(path))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
