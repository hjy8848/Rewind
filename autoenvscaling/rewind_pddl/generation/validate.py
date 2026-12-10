"""Shared candidate validation and protected split metadata."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .. import planner
from ..data.manifest import canonical_hash
from ..pddl.executor import Executor
from ..pddl.parser import parse_problem_text
from ..rewind.task import PDDLTask


class Rejected(ValueError):
    """A trainable PDDL problem was not submitted."""


class Validation:
    def __init__(self, data: Path, config: dict):
        # The manifest supplies hashes and sizes. This path never opens test PDDL files.
        entries = [json.loads(line) for line in (data / "manifest.jsonl").read_text().splitlines()]
        self.config = config
        self.hashes: dict[str, set[str]] = {}
        self.medium_max: dict[str, int] = {}
        for entry in entries:
            domain = entry["domain"]
            self.hashes.setdefault(domain, set()).add(entry["canonical_hash"])
            if (entry["split"], entry["difficulty"]) == ("test", "medium"):
                previous = self.medium_max.get(domain, 0)
                self.medium_max[domain] = max(entry["n_objects"], previous)

    async def check(self, source, parent, pool, *, task_id, output, depth=0, parent_id=None):
        try:
            problem = parse_problem_text(source, parent.model)
        except (ValueError, TypeError, RuntimeError) as error:
            raise Rejected(f"Invalid PDDL: {error}") from error
        if len(problem.objects) > self.medium_max[parent.domain]:
            raise Rejected("Object count exceeds the medium problem limit")
        digest = canonical_hash(problem)
        if digest in self.hashes[parent.domain] or any(
            canonical_hash(pool.task(entry).problem) == digest
            for entry in pool.entries.values() if pool.task(entry).domain == parent.domain
        ):
            raise Rejected("Problem repeats a train, scan, held-out or admitted task")
        if Executor(parent.model, problem).goal_reached(problem.init):
            raise Rejected("The initial state already satisfies the goal")
        with TemporaryDirectory(prefix="rewind-pddl-generated-") as tmp:
            path = Path(tmp) / "problem.pddl"
            path.write_text(source)
            domain = pool.data / parent.domain / "domain.pddl"
            plan = await asyncio.to_thread(planner.solve, domain, path,
                                           timeout_s=self.config["solve_timeout_s"])
        if not plan:
            raise Rejected("Fast Downward found no plan within the budget")
        if not self.config["plan_len_min"] <= len(plan) <= self.config["plan_len_max"]:
            raise Rejected(f"Oracle plan length {len(plan)} is outside the permitted range")
        try:
            task = PDDLTask(task_id, parent.domain, output, parent.model, problem, plan,
                            depth=depth, parent_bottleneck_id=parent_id)
        except ValueError as error:
            raise Rejected(str(error)) from error
        return task
