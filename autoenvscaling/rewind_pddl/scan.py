"""Measure the frozen Solver at k=0 and across the oracle starts of hard tasks."""

import argparse
import asyncio
import itertools
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import fmean, quantiles
from time import monotonic

from autoenvscaling.rewind.evaluation.tb21_runner import task_bootstrap_ci
from autoenvscaling.rewind.ledger import BudgetLedger

from .data import ipc, manifest
from .runtime import Rollouts, make_task, write_rows
from .solver.client import Client
from .solver.episode import EpisodeConfig


def mean(trials):
    scores = [trial.reward for trial in trials if trial.reward is not None]
    if not scores:
        raise RuntimeError("No scored Solver attempts")
    return fmean(scores)


async def scan(args):
    with manifest.process_mode("scan"):
        entries = manifest.load(args.data, split=args.split)
    rng = Random(args.seed)
    ledger = BudgetLedger(args.out / "budget.jsonl", "pddl-scan", 0, gpus=args.gpus)
    rollouts = Rollouts(args.out / "scan.jsonl", ledger, concurrency=args.concurrency,
                        memory_mb=args.planner_memory_mb or None)
    cfg = EpisodeConfig(max_actions_per_turn=args.actions_per_turn, thinking=args.thinking == "on",
                        obfuscate=args.obfuscate, max_tokens_per_turn=args.max_tokens_per_turn,
                        executor=args.executor)
    scope = f"{args.model}:{args.actions_per_turn}:{args.thinking}:{args.obfuscate}"
    curves = []
    async with Client(args.endpoint, args.model, concurrency=args.concurrency) as client:
        for domain in args.domains.split(","):
            rows = [e for e in entries if e.domain == domain]
            rng.shuffle(rows)
            if len(rows) < args.per_domain:
                raise ValueError(f"{domain}: expected {args.per_domain} scan problems, found {len(rows)}")
            for entry in rows[:args.per_domain]:
                with manifest.process_mode("scan"):
                    task = await make_task(args.data, entry, ledger, memory_mb=args.planner_memory_mb or None)
                if task is None:
                    curves.append({"task_id": entry.path, "domain": domain, "planner_failed": True})
                    continue
                t0 = monotonic()
                runs = {0: await rollouts.draw(task, 0, args.repeats, client, cfg,
                                               phase="eval", seed=args.seed, scope=scope)}
                if mean(runs[0]) < 0.25 and not args.k0_only:
                    results = await asyncio.gather(*(rollouts.draw(
                        task, k, args.repeats, client, cfg, phase="eval", seed=args.seed, scope=scope,
                    ) for k in task.startable_k[1:]))
                    runs.update(zip(task.startable_k[1:], results, strict=True))
                metrics = [{"k": k, "n": sum(t.reward is not None for t in trials), "mean": mean(trials)}
                           for k, trials in runs.items()]
                attempts = [trial for group in runs.values() for trial in group]
                elapsed = monotonic() - t0
                curves.append({"task_id": task.task_id, "domain": domain, "obfuscate": args.obfuscate,
                               "n_steps": task.n_steps, "probes": metrics, "wall_s": elapsed,
                               "actions": sum(trial.n_actions for trial in attempts),
                               "turns": [len(trial.turns) for trial in attempts],
                               **{key: [sum(turn["usage"][key] for turn in trial.turns)
                                        for trial in attempts] for key in
                                  ("prompt_tokens", "completion_tokens", "reasoning_tokens")}})
                write_rows(args.out / "curves.jsonl", curves)
    write_rows(args.out / "curves.jsonl", curves)
    (args.out / "report.md").write_text(report(curves, k0_only=args.k0_only))


def report(curves, *, k0_only=False):
    grouped = defaultdict(list)
    for row in curves:
        grouped[row["domain"]].append(row)
    sections = ["# PDDL zero-training scan"]
    for domain, all_rows in grouped.items():
        rows = [row for row in all_rows if "probes" in row]
        hard = [row for row in rows if row["probes"][0]["mean"] < 0.25]
        rescue = [row for row in hard if any(0.25 <= p["mean"] <= 0.75 for p in row["probes"][1:])]
        cliffs = []
        for row in rows:
            points = row["probes"]
            positions = [right["k"] / row["n_steps"] for left, right in itertools.pairwise(points)
                         if left["mean"] >= 0.5 and right["mean"] <= 0.1]
            if positions:
                cliffs.append(positions)
        ci = task_bootstrap_ci([float(row in hard) for row in rows])
        seconds = sum(row["wall_s"] for row in rows)
        label = "obfuscated" if rows and rows[0]["obfuscate"] else "original"
        details = [f"## {domain} ({label})", f"- Planned: {len(rows)}/{len(all_rows)}",
                   f"- Hard at k=0: {len(hard)}/{len(rows)}, 95% CI {ci}",
                   f"- Recovered: {len(rescue)}/{len(hard)}" if not k0_only else "- Positive k not sampled",
                   f"- Cliffs: {len(cliffs)}/{len(rows)}, k/n positions {cliffs}",
                   f"- End-to-end actions per second: {sum(r['actions'] for r in rows) / seconds:.3f}"
                   if seconds else "- No measured actions"]
        for key in ("turns", "prompt_tokens", "completion_tokens", "reasoning_tokens"):
            values = [value for row in rows for value in row[key]]
            if values:
                p90 = quantiles(values, n=10, method="inclusive")[-1] if len(values) > 1 else values[0]
                details.append(f"- {key}: mean={fmean(values):.2f}, P90={p90:.2f}")
        if rows:
            details.append(f"- Mean task wall seconds: {fmean(row['wall_s'] for row in rows):.2f}")
        sections.append("\n".join(details))
    return "\n\n".join(sections) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/pddl"))
    parser.add_argument("--domains", default=",".join(ipc.CORE))
    parser.add_argument("--split", choices=["scan"], default="scan")
    parser.add_argument("--per-domain", type=int, default=100)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--actions-per-turn", type=int, default=1)
    parser.add_argument("--max-tokens-per-turn", type=int, default=9192)
    parser.add_argument("--executor", choices=["autoplanbench", "native"], default="autoplanbench")
    parser.add_argument("--thinking", choices=["on", "off"], default="on")
    parser.add_argument("--obfuscate", action="store_true")
    parser.add_argument("--k0-only", action="store_true")
    parser.add_argument("--concurrency", type=int, default=256)
    parser.add_argument("--planner-memory-mb", type=int, default=2048)
    parser.add_argument("--gpus", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    asyncio.run(scan(args))


if __name__ == "__main__":
    main()
