"""Connect tool-call tasks to the existing REWIND loop.

Calibration, start search, staircase, pool reviews, promotion, the bottleneck state machine and the
veRL update/receipt protocol are all inherited from `rewind_pddl`; only the task pool, the
endpoint client, group building and the exercise assignment differ.
"""

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import asdict
from hashlib import sha256

from autoenvscaling.pool import ACTIVE, RESERVE
from autoenvscaling.rewind.schemas import StaircaseState
from autoenvscaling.rewind_pddl.rewind.groups import task_id_from_group
from autoenvscaling.rewind_pddl.rewind.loop import LoopConfig, PDDLLoop
from autoenvscaling.rewind_pddl.rewind.pool import Entry, PDDLPool
from autoenvscaling.rewind_pddl.solver.client import Client
from autoenvscaling.trajectories.schema import Assignment

from .env import ToolLibrary
from .oracle import InvalidTask, build_task
from .ordinary import OrdinarySynthesis, SynthesisConfig, seats_for_new
from .rollouts import make_group
from .solver import ToolTrajectory
from .targeted import TargetedConfig, TargetedPractice

# Experiment arm -> (LoopConfig.mode of the shared loop, whether new tasks are generated)
ARMS = {
    "static": ("b1", False),       # k = 0 only, fixed pool
    "b1": ("b1", True),            # k = 0 only + ordinary synthesis
    "b2": ("rewind", True),        # + REWIND start states
    "ours": ("bottleneck", True),  # + bottleneck-driven synthesis
    "targeted": ("rewind", True),  # b2 + targeted practice (targeted.py), in place of `ours`' bottlenecks
}


def spec_digest(spec: dict) -> str:
    keys = ("servers", "instruction", "initial", "calls")
    return sha256(json.dumps({k: spec[k] for k in keys}, sort_keys=True).encode()).hexdigest()


def slim_failure(row: dict) -> dict:
    """A failed attempt as the Proposer needs it: the generated turns only, without token IDs."""
    return {**row, "messages": row["messages"][row["prompt_messages"]:], "prompt_messages": 0, "turns": []}


class ToolCallPool(PDDLPool):
    """`table` holds the initial specs; snapshots store only their digests, and generated tasks in full."""

    def __init__(self, capacity: int, library: ToolLibrary, table: dict[str, dict], *,
                 extra_capacity: int = 0):
        super().__init__(capacity, library, extra_capacity=extra_capacity)
        self.table = table
        self.targeted: dict | None = None  # targeted practice and ordinary synthesis save and
        self.synthesis: dict | None = None  # restore their state with the pool
        self.new_task_share = 0.0

    def seats_for_new(self) -> int:
        return seats_for_new(self)

    def promote(self):
        """Waiting tasks take open seats, except those kept for new tasks."""
        kept = self.seats_for_new() if self.new_task_share else 0
        for entry in self.entries.values():
            if self.open_slots() <= kept:
                break
            if entry.status == RESERVE:
                entry.status = ACTIVE

    def snapshot(self) -> dict:
        # The loop keeps whole trajectories; written every step for every task, they dominate the file.
        for entry in self.entries.values():
            entry.recent_failures = [slim_failure(row) for row in entry.recent_failures]
        tasks = {}
        for task_id, task in self._tasks.items():
            tasks[task_id] = ({"initial_table": spec_digest(self.table[task_id])}
                              if task_id in self.table else task.spec())
        return {
            "entries": [asdict(e) for e in self.entries.values()],
            "tasks": tasks,
            "tool_modules": dict(self.data.extra_paths),
            "staircase": {tid: state.model_dump(mode="json") for tid, state in self.staircase.items()},
            "cached": {tid: [version, [asdict(t) for t in trials]]
                       for tid, (version, trials) in self.cached.items()},
            "targeted": self.targeted,
            "synthesis": self.synthesis,
        }

    def restore(self, snapshot):
        self.targeted, self.synthesis = snapshot.get("targeted"), snapshot.get("synthesis")
        for server, path in snapshot.get("tool_modules", {}).items():
            self.data.add_server(server, path)
        self._tasks.clear()
        for task_id, spec in snapshot["tasks"].items():
            if "initial_table" in spec:
                digest, spec = spec["initial_table"], self.table.get(task_id)
                if spec is None or spec_digest(spec) != digest:
                    raise ValueError(f"The initial task table changed for {task_id}")
            try:
                self._tasks[task_id] = build_task(self.data, spec)
            except InvalidTask as exc:
                print(f"[restore] skipping {task_id}: {exc}", flush=True)
        self.entries = {row["task_id"]: Entry(**row) for row in snapshot["entries"] if row["task_id"] in self._tasks}
        self.staircase = {tid: StaircaseState.model_validate(row)
                          for tid, row in snapshot["staircase"].items() if tid in self._tasks}
        self.cached = {tid: (version, [ToolTrajectory(**t) for t in trials])
                       for tid, (version, trials) in snapshot["cached"].items() if tid in self._tasks}


async def task_from_spec(library, spec, ledger=None):
    try:
        with ledger.measure("validate"):
            return build_task(library, spec)
    except InvalidTask as exc:
        print(f"[initialize] skipping {spec['task_id']}: {exc}", flush=True)
        return None


def assignment_builder(record, _parent_dir):
    return Assignment(record.bottleneck_id, record.task_id,
                      record.probe_full_successes / record.probe_rollouts,
                      direction="bottleneck", domain="toolcall",
                      extra={"bottleneck_id": record.bottleneck_id, "k_b": record.k_b,
                             "k_star": record.k_star, "k_b_full_successes": record.probe_full_successes,
                             "k_star_full_success_rate": record.k_star_full_success_rate})


@asynccontextmanager
async def solver_client(endpoint):
    async with Client(endpoint.base_url, endpoint.model, key_env=endpoint.api_key_env,
                      return_token_ids=True) as client:
        yield client


class ToolCallLoop(PDDLLoop):
    make_group = staticmethod(make_group)

    def __init__(self, cfg: LoopConfig, pool, trainer, rollouts, ledger, out, *,
                 client_factory=solver_client, generate=None, targeted: TargetedConfig | None = None,
                 synthesis: SynthesisConfig | None = None):
        if not cfg.online_calibration:
            raise ValueError("Tool-call training calibrates online")
        super().__init__(cfg, pool, trainer, rollouts, ledger, out,
                         client_factory=client_factory, generate=generate)
        if self.bottleneck is not None:
            self.bottleneck.assignment_builder = assignment_builder
        self.targeted = self.synthesis = None
        if targeted is not None and targeted.enabled:
            self.targeted = TargetedPractice(targeted, self, generate.config, generate.client_factory,
                                             holdout=generate.holdout)
        if synthesis is not None and synthesis.try_first and generate is not None:
            if self.bottleneck is not None:
                raise ValueError("The bottlenecks of `ours` need the background Generator (try_first = false)")
            self.synthesis = OrdinarySynthesis(synthesis, self, generate.config, generate.client_factory,
                                               holdout=generate.holdout)
            self.generate = None  # replaced
            pool.new_task_share = synthesis.new_task_share

    def save(self):
        for name in ("targeted", "synthesis"):
            if part := getattr(self, name):
                setattr(self.pool, name, part.dump())
        super().save()

    async def collect(self, client, step, *, attempt: int = 0):
        """Exercise groups first, in their reserved slots; ordinary groups fill the rest of the batch."""
        groups = await super().collect(client, step, attempt=attempt)
        if self.targeted is None or not groups:
            return groups
        practice = await self.targeted.practise(client, step)
        limit = self.cfg.max_groups_per_batch or self.cfg.envs_per_batch
        return practice + groups[:limit - len(practice)]

    def accept(self, receipt):
        if self.targeted is not None and receipt["step"] == self.step + 1:
            self.targeted.credit([task_id_from_group(g) for g in receipt["group_ids"]])
        super().accept(receipt)

    async def maintain(self):
        # The worker stops serving after the last update, so the last retests run one step earlier.
        parts = [part for part in (self.targeted, self.synthesis) if part is not None]
        if parts and self.step < self.cfg.total_steps:
            handle = await self.trainer.acquire()
            async with self.client_factory(handle.endpoint) as client:
                await asyncio.gather(*(part.step(client) for part in parts))
            self.save()
        await super().maintain()
