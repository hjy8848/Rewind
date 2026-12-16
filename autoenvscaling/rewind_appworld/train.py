"""Run AppWorld seeds through PDDL's online collection and the existing veRL bridge."""

import argparse
import asyncio
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from statistics import fmean
from time import time

from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.rewind.runtime import append_jsonl, load_jsonl_rows
from autoenvscaling.rewind.schemas import BudgetEvent, StaircaseState
from autoenvscaling.rewind.training.bottleneck import discard_partial_line
from autoenvscaling.rewind_pddl.rewind.loop import LoopConfig, PDDLLoop
from autoenvscaling.rewind_pddl.rewind.pool import Entry, PDDLPool
from autoenvscaling.rewind_pddl.runtime import seed_for
from autoenvscaling.training.verl.bridge import VerlBridgeTrainer
from autoenvscaling.trajectories.export import RLGroup, RLSample

from .rollout import RolloutSpec, run_one
from .solver import EpisodeConfig, training_rows
from .world import train_ids


@dataclass
class Task:
    task_id: str
    source_sha256: str
    starts: dict
    n_steps: int
    depth: int = 0
    parent_bottleneck_id: str | None = None

    @property
    def startable_k(self):
        return sorted(self.starts)


class Pool(PDDLPool):
    def __init__(self, root, tasks):
        super().__init__(len(tasks), root)
        self.manifest = {task.task_id: task for task in tasks}

    def snapshot(self):
        return {
            "entries": [vars(entry) for entry in self.entries.values()],
            "staircase": {tid: state.model_dump(mode="json") for tid, state in self.staircase.items()},
            "tasks": {tid: [task.source_sha256, task.starts] for tid, task in self._tasks.items()},
        }

    def restore(self, snapshot):
        for tid, (source, starts) in snapshot["tasks"].items():
            task = self.manifest[tid]
            if task.source_sha256 != source or task.starts != {int(k): start for k, start in starts.items()}:
                raise ValueError(f"AppWorld seed manifest changed for {tid}")
            self._tasks[tid] = task
        self.entries = {row["task_id"]: Entry(**row) for row in snapshot["entries"]}
        self.staircase = {tid: StaircaseState.model_validate(row) for tid, row in snapshot["staircase"].items()}


@dataclass
class Trial:
    trajectory_id: str
    task_id: str
    k: int
    reward: float | None
    episode: dict = field(repr=False)


class Rollouts:
    def __init__(self, root, out, ledger, *, workers, timeout):
        self.root, self.path, self.ledger = root, out / "rollouts.jsonl", ledger
        self.workers, self.timeout = workers, timeout
        self.slots = asyncio.Semaphore(workers)
        discard_partial_line(self.path)
        self.next_draw = len(load_jsonl_rows(self.path))

    async def draw(self, task, k, count, endpoint, cfg, *, phase, seed, scope):
        start = task.starts[k]
        draw = self.next_draw
        self.next_draw += 1
        specs = []
        for sample in range(count):
            sample_seed = seed_for(seed, scope, task.task_id, k, draw, sample)
            specs.append(RolloutSpec(
                task.task_id, start["statement"], task.source_sha256, start["state_sha256"], k,
                str(self.root), endpoint.base_url, endpoint.model, sample=sample, seed=sample_seed,
                return_token_ids=True, episode=replace(cfg, seed=sample_seed),
            ))

        async def run(spec):
            async with self.slots:
                row = await asyncio.to_thread(run_one, spec, wall_timeout=self.timeout)
            append_jsonl(self.path, {"scope": scope, "draw": draw, **row}, fsync=True)
            self.ledger.record(BudgetEvent(
                timestamp=time(), exp_name=self.ledger.exp_name, phase=phase, rollouts=1,
                api_prompt_tokens=row.get("prompt_tokens", 0), api_completion_tokens=row.get("completion_tokens", 0),
            ))
            if row["status"] == "ok" and any(
                turn["prompt_token_ids"] is None or turn["response_token_ids"] is None
                or len(turn["prompt_token_ids"]) != turn["prompt_tokens"]
                or len(turn["response_token_ids"]) != turn["completion_tokens"]
                for turn in row["turn_log"]
            ):
                raise RuntimeError("The AppWorld endpoint did not return the sampled IDs reported by usage")
            reward = float(row["success"]) if row["status"] == "ok" else None
            return Trial(spec.experiment, task.task_id, k, reward, row)

        return await asyncio.gather(*(run(spec) for spec in specs))


def make_group(task_id, k, step, trials):
    scored = [trial for trial in trials if trial.reward is not None]
    if any(trial.task_id != task_id or trial.k != k for trial in scored):
        raise ValueError("One AppWorld group must contain one task and one starting point")
    rewards = [trial.reward for trial in scored]
    if len(scored) != len(trials) or len(set(rewards)) < 2:
        return None
    group_id = f"{task_id}@k{k}@s{step}"
    baseline = fmean(rewards)
    samples = []
    for trial in scored:
        advantage = trial.reward - baseline
        for row in training_rows(trial.episode, group_id=group_id, advantage=advantage):
            if "response_token_ids" not in row:
                raise RuntimeError("The AppWorld rollout endpoint omitted sampled token IDs")
            tokens = {"prompt": row["prompt_token_ids"], "response": row["response_token_ids"]}
            samples.append(RLSample(trial.trajectory_id, trial.reward, advantage, row["messages"],
                                    metadata={"appworld_rollout_tokens": tokens, "k": k}))
    return RLGroup(group_id, "solver", rewards, samples) if samples else None


class AppWorldLoop(PDDLLoop):
    make_group = staticmethod(make_group)


@asynccontextmanager
async def solver_endpoint(endpoint):
    yield endpoint


async def train(args):
    os.environ["APPWORLD_ROOT"] = str(args.root.resolve())
    allowed = set(train_ids(difficulty=1))
    rows = load_jsonl_rows(args.oracle)
    requested = set(args.task_id)
    tasks = [Task(row["task_id"], row["source_sha256"], {s["k"]: s for s in row["starts"]},
                  row["expert_steps"])
             for row in rows if row.get("replayed") and row["task_id"] in allowed and row["starts"]
             and (not requested or row["task_id"] in requested)]
    if requested - {task.task_id for task in tasks}:
        raise ValueError("Requested AppWorld tasks must be verified Easy training tasks")
    if not tasks:
        raise ValueError("No verified Easy train tasks in the AppWorld Oracle manifest")

    async def from_manifest(root, entry, ledger):
        return entry

    cfg = LoopConfig(mode=args.mode, online_calibration=True, parallel_collect=True, adaptive_wave=True,
                     total_steps=args.steps, pool_capacity=len(tasks), envs_per_batch=args.groups,
                     max_envs_tried=args.max_envs_tried, group_size=args.group_size,
                     episode=EpisodeConfig(max_turns=args.max_turns, max_tokens=args.max_tokens))
    ledger = BudgetLedger(args.out / "budget.jsonl", "appworld-train", args.npu_hours, gpus=args.devices)
    trainer = VerlBridgeTrainer(args.bridge, public_base_url=args.url)
    pool = Pool(args.root, tasks)
    rollouts = Rollouts(args.root.resolve(), args.out, ledger, workers=args.workers, timeout=args.wall_timeout)
    loop = AppWorldLoop(cfg, pool, trainer, rollouts, ledger, args.out, client_factory=solver_endpoint)
    try:
        await loop.run(tasks, task_factory=from_manifest)
    finally:
        await trainer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "oracle", "out", "bridge"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--url")
    parser.add_argument("--task-id", action="append", default=[])
    parser.add_argument("--mode", choices=("rewind", "b1"), default="rewind")
    for name in ("steps", "groups", "group-size", "max-envs-tried", "max-turns", "max-tokens", "workers", "devices"):
        parser.add_argument(f"--{name}", type=int, required=True)
    parser.add_argument("--wall-timeout", type=float, required=True)
    parser.add_argument("--npu-hours", type=float, required=True)
    asyncio.run(train(parser.parse_args()))


if __name__ == "__main__":
    main()
