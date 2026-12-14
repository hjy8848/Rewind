"""Evaluation-only access to official IPC problems."""

import argparse
import asyncio
import json
import tomllib
from dataclasses import replace
from pathlib import Path
from statistics import fmean

from autoenvscaling.rewind.ledger import BudgetLedger

from .data import ipc, manifest
from .pddl.parser import parse_domain
from .runtime import Rollouts, make_task, write_rows
from .solver.client import Client
from .solver.episode import EpisodeConfig


def prepare_holdout(source: Path, root: Path) -> None:
    ipc.verify_source(source)
    with manifest.process_mode("eval"):
        root.mkdir(parents=True, exist_ok=True)
        journal = root / "official-test.partial.jsonl"
        previous = {entry.path: entry for entry in manifest.recover(journal)}
        entries = []
        for name in ipc.CORE + ipc.GENERALIZATION:
            original = source / name / "domain.pddl"
            domain = parse_domain(original)
            destination = root / name / "domain.pddl"
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(original.read_bytes())
            for difficulty in ipc.DIFFICULTIES:
                tests = sorted((source / name / "testing" / difficulty).glob("*.pddl"))
                if not tests:
                    raise FileNotFoundError(f"No official test problems for {name}/{difficulty}")
                for path in tests:
                    relative = Path(name) / "test" / difficulty / path.name
                    entry = previous.get(relative.as_posix())
                    if entry is None:
                        entry = ipc.copy_entry(path, root, relative, domain,
                                               difficulty=difficulty, generator="official")
                        manifest.append(journal, entry)
                    else:
                        manifest.read_problem(root, entry)
                    entries.append(entry)
        manifest.write(root / "official-test.jsonl", entries)


async def evaluate(args) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    with args.base.open("rb") as stream:
        cfg = EpisodeConfig(**tomllib.load(stream)["episode"])
    ledger = BudgetLedger(args.out / "budget.jsonl", "pddl-eval", 0, gpus=args.gpus)
    rollouts = Rollouts(args.out / "rollouts.jsonl", ledger, concurrency=args.concurrency,
                        memory_mb=args.planner_memory_mb or None)
    scores = []
    with manifest.process_mode("eval"):
        entries = [row for row in manifest.load(args.data, split="test")
                   if row.difficulty in (ipc.DIFFICULTIES if args.hard else ipc.DIFFICULTIES[:2])]
        async with Client(args.endpoint, args.model, concurrency=args.concurrency) as client:
            for entry in entries:
                task = await make_task(args.data, entry, ledger,
                                       memory_mb=args.planner_memory_mb or None)
                for obfuscate in (False, True) if entry.domain in ipc.CORE else (False,):
                    attempts = [] if task is None else await rollouts.draw(
                        task, 0, 4, client, replace(cfg, obfuscate=obfuscate),
                        phase="eval", seed=args.seed, scope=f"{args.checkpoint}:{obfuscate}",
                    )
                    rewards = [t.reward for t in attempts if t.reward is not None]
                    scores.append({"task_id": entry.path, "domain": entry.domain,
                                   "difficulty": entry.difficulty, "obfuscate": obfuscate,
                                   "scores": rewards, "mean": fmean(rewards) if len(rewards) == 4 else None})
                    write_rows(args.out / "scores.jsonl", scores)
    summary = {}
    for row in scores:
        key = (row["domain"], row["obfuscate"])
        summary.setdefault(key, []).append(row)
    result = {"checkpoint": args.checkpoint, "domains": [
        {"domain": name, "obfuscate": variant, "complete": len(values), "total": len(rows),
         "mean": fmean(values) if values else None}
        for (name, variant), rows in summary.items()
        for values in [[row["mean"] for row in rows if row["mean"] is not None]]
    ]}
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


def compare(left: Path, right: Path, seed: int) -> dict:
    from autoenvscaling.rewind.evaluation.tb21_runner import paired_bootstrap_ci

    def groups(path):
        result = {}
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["mean"] is not None:
                result.setdefault((row["domain"], row["obfuscate"]), {})[row["task_id"]] = row["mean"]
        return result

    first, second = groups(left), groups(right)
    return {f"{domain}/{obfuscate}": paired_bootstrap_ci(
        first[(domain, obfuscate)], second[(domain, obfuscate)], seed=seed, samples=10_000,
    ) for domain, obfuscate in sorted(first.keys() & second.keys())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("prepare-holdout")
    command.add_argument("--ipc", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    run = commands.add_parser("run")
    run.add_argument("--data", type=Path, default=Path("data/pddl"))
    run.add_argument("--base", type=Path, default=Path("cmd/rewind_pddl/base.toml"))
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--endpoint", required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--checkpoint", required=True)
    run.add_argument("--hard", action="store_true")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--gpus", type=int, default=0)
    run.add_argument("--planner-memory-mb", type=int, default=2048)
    run.add_argument("--concurrency", type=int, default=256)
    pairs = commands.add_parser("compare")
    pairs.add_argument("--left", type=Path, required=True)
    pairs.add_argument("--right", type=Path, required=True)
    pairs.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.command == "prepare-holdout":
        prepare_holdout(args.ipc.resolve(), args.out.resolve())
    elif args.command == "run":
        asyncio.run(evaluate(args))
    else:
        print(json.dumps(compare(args.left, args.right, args.seed), indent=2))


if __name__ == "__main__":
    main()
