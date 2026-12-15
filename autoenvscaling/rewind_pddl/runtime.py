"""Durable records and shared accounting for PDDL experiments."""

import asyncio
import json
import os
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import time

from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.rewind.runtime import append_jsonl, load_jsonl_rows
from autoenvscaling.rewind.schemas import BudgetEvent
from autoenvscaling.rewind.training.bottleneck import discard_partial_line

from . import planner
from .data import manifest
from .pddl.parser import parse_domain, parse_problem
from .rewind.task import PDDLTask
from .solver.episode import PDDLTrajectory, run_episode


def seed_for(*parts) -> int:
    return int.from_bytes(sha256(repr(parts).encode()).digest()[:4]) % (2**31)


def write_rows(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


async def make_task(root: Path, entry: manifest.Entry, ledger: BudgetLedger,
                    *, timeout_s: float = 60, memory_mb: int | None = 2048) -> PDDLTask | None:
    path = manifest.read_problem(root, entry)
    domain_path = root / entry.domain / "domain.pddl"
    domain = parse_domain(domain_path)
    problem = parse_problem(path, domain)
    started = time()
    with ledger.measure("validate"):
        plan = await asyncio.to_thread(planner.solve, domain_path, path,
                                       timeout_s=timeout_s, memory_mb=memory_mb)
    append_jsonl(ledger.path.parent / "planner_calls.jsonl",
                 {"task": entry.path, "phase": "validate", "wall_s": time() - started,
                  "found_plan": plan is not None}, fsync=True)
    if not plan:
        return None
    return PDDLTask(f"{entry.domain}/{entry.difficulty}/{path.stem}", entry.domain, path, domain, problem, plan)


def load_task_table(path: Path) -> list[dict]:
    """Rows of a frozen task table (one JSON object per line: domain, path, sha256, plan, ...)."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if len({row["path"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate problems in task table {path}")
    return rows


async def make_task_from_row(root: Path, row: dict, ledger: BudgetLedger | None = None) -> PDDLTask | None:
    """Build a task from a table row, using its stored reference plan instead of calling the planner.

    The problem file must be a train-split file whose bytes match the table's hash; the plan is
    re-validated by PDDLTask (it must reach the goal), so a stale table fails loudly.
    """
    relative = Path(row["path"])
    path = (root / relative).resolve()
    if relative.is_absolute() or relative.parts[:2] != (row["domain"], "train") \
            or not path.is_relative_to(root.resolve()):
        raise ValueError(f"Task table row is not a train problem: {row['path']}")
    if sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(f"Task table hash mismatch: {row['path']}")
    domain = parse_domain(root / row["domain"] / "domain.pddl")
    problem = parse_problem(path, domain)
    plan = [tuple(action) for action in row["plan"]]
    return PDDLTask(row["task_id"], row["domain"], path, domain, problem, plan)


class Rollouts:
    def __init__(self, path: Path, ledger: BudgetLedger, *, concurrency: int = 256,
                 memory_mb: int | None = 2048):
        self.path, self.ledger = path, ledger
        self.memory_mb = memory_mb
        self._gate = asyncio.Semaphore(concurrency)
        discard_partial_line(path)
        self._rows = {row["key"]: row for row in load_jsonl_rows(path)}

    async def draw(self, task, k, count, client, cfg, *, phase, seed, scope):
        return await asyncio.gather(*(self.one(task, k, client, cfg, phase=phase,
                                               seed=seed_for(seed, task.task_id, scope, k, i),
                                               symbol_seed=seed, scope=scope) for i in range(count)))

    async def one(self, task, k, client, cfg, *, phase, seed, symbol_seed, scope):
        key = f"{scope}:{task.task_id}:{k}:{seed}"
        if cfg.executor != "native" or cfg.max_tokens_per_turn != 2048:
            key += f":{cfg.executor}:{cfg.max_tokens_per_turn}"
        if cfg.budget_cap:
            key += f":cap{cfg.budget_cap}"
        if key in self._rows:
            return PDDLTrajectory(**self._rows[key]["trajectory"])
        def check(domain, problem, state):
            started = time()
            result = planner.solve_from_state(domain, problem, state, memory_mb=self.memory_mb)
            append_jsonl(self.path.parent / "planner_calls.jsonl",
                         {"task": task.task_id, "phase": phase, "wall_s": time() - started,
                          "status": result.status}, fsync=True)
            return result

        async with self._gate:
            with self.ledger.measure(phase):
                result = await run_episode(
                    task, k, client, cfg, seed, symbol_seed=symbol_seed,
                    plan_check=check,
                )
        usage = [turn["usage"] for turn in result.turns]
        self.ledger.record(BudgetEvent(
            timestamp=time(), exp_name=self.ledger.exp_name, phase=phase, rollouts=1,
            api_prompt_tokens=sum(item["prompt_tokens"] for item in usage),
            api_completion_tokens=sum(item["completion_tokens"] for item in usage),
            api_cost_usd=sum(item["cost_usd"] for item in usage),
        ))
        row = {"key": key, "scope": scope, "trajectory": asdict(result)}
        append_jsonl(self.path, row, fsync=True)
        self._rows[key] = row
        return result
