"""Synchronous PDDL training with the existing veRL update/receipt protocol."""

import argparse
import asyncio
import tomllib
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from math import ceil
from pathlib import Path
from random import Random

from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.rewind.runtime import append_jsonl, load_jsonl_rows
from autoenvscaling.rewind.training.bottleneck import BottleneckConfig, BottleneckManager
from autoenvscaling.rewind.training.staircase_pool import StaircaseConfig, StaircaseTaskPool
from autoenvscaling.training.verl.bridge import VerlBridgeTrainer
from autoenvscaling.trajectories.export import RLGroup, RLSample

from ..data import ipc, manifest
from ..runtime import Rollouts, load_task_table, make_task, make_task_from_row, seed_for, write_rows
from ..solver.client import Client
from ..solver.episode import EpisodeConfig
from .calibrate import Calibration, calibrate
from .groups import make_group, task_id_from_group
from .pool import PDDLPool
from .review import review


@dataclass(frozen=True)
class LoopConfig:
    mode: str = "rewind"
    seed: int = 0
    domains: tuple[str, ...] = ipc.CORE
    pool_capacity: int = 128
    total_steps: int = 200
    envs_per_batch: int = 8
    group_size: int = 8
    max_envs_tried: int = 24
    generation_interval: int = 16
    review_interval: int = 16
    stale_groups: int = 6
    online_calibration: bool = False
    task_table: str = ""  # frozen short-task table (JSONL with stored plans); empty = whole train manifest
    parallel_collect: bool = False  # roll out a whole wave of envs at once and settle every one of them
    max_groups_per_batch: int = 0  # trained groups per step; 0 = envs_per_batch (surplus groups are dropped)
    adaptive_wave: bool = False  # size the wave from the recent share of envs that gave a usable group
    episode: EpisodeConfig = field(default_factory=EpisodeConfig)
    staircase: StaircaseConfig = field(default_factory=StaircaseConfig)
    bottleneck: BottleneckConfig = field(default_factory=BottleneckConfig)


@asynccontextmanager
async def solver(endpoint):
    async with Client(endpoint.base_url, endpoint.model, key_env=endpoint.api_key_env) as client:
        yield client


class PDDLLoop:
    make_group = staticmethod(make_group)

    def __init__(self, cfg, pool, trainer, rollouts, ledger, out, *, client_factory=solver, generate=None):
        self.cfg, self.pool, self.trainer = cfg, pool, trainer
        self.rollouts, self.ledger, self.out = rollouts, ledger, out
        self.client_factory, self.generate = client_factory, generate
        self.snapshot_path = out / "pool.jsonl"
        self.events_path = out / "bottleneck_events.jsonl"
        self.step = 0
        self.initialized = False
        self.pending = []
        self.maintenance = False
        self._bg_gen_task = None
        self._wave_stats = deque(maxlen=5)  # (envs run, usable groups) of the last collects
        if self.snapshot_path.exists():
            [row] = load_jsonl_rows(self.snapshot_path)
            self.step, self.initialized = row["step"], row["initialized"]
            self.maintenance = row["maintenance"]
            pool.restore(row["pool"])
            self.pending = [RLGroup(**{**group, "samples": [RLSample(**s) for s in group["samples"]]})
                            for group in row["pending"]]
            events = load_jsonl_rows(self.events_path, allow_truncated_tail=True)
            if events and len(events) > row["event_number"]:
                write_rows(self.events_path, events[:row["event_number"]])
        self.bottleneck = None
        if cfg.mode == "bottleneck":
            from ..generation.exercises import assignment_builder

            self.bottleneck = BottleneckManager(cfg.bottleneck, pool, mode="rewind",
                                                events_path=self.events_path,
                                                assignment_builder=assignment_builder)
        stair = cfg.staircase if cfg.mode != "b1" else StaircaseConfig(ablation_fixed_k=True)
        self.staircase = StaircaseTaskPool(stair, is_waiting=self.bottleneck.is_waiting
                                          if self.bottleneck else None)

    def save(self):
        write_rows(self.snapshot_path, [{
            "step": self.step, "pool": self.pool.snapshot(), "pending": [asdict(g) for g in self.pending],
            "initialized": self.initialized, "maintenance": self.maintenance,
            "event_number": self.bottleneck.event_number if self.bottleneck else 0,
        }])

    async def calibrate_candidate(self, task, client, *, scope):
        async def draw(k, n, phase):
            return await self.rollouts.draw(task, k, n, client, self.cfg.episode, phase="calibrate",
                                            seed=self.cfg.seed, scope=f"{scope}:{self.step}:{phase}")
        return await calibrate(task, draw, mode=self.cfg.mode, policy_version=self.step)

    def online_admission(self, task) -> Calibration:
        """Admit without offline rollouts; all modes start at k=0 for fair first-group calibration."""
        return Calibration(
            k_star=0, verdict="online_pending", would_b1_admit=False,
            probes=[], first_group=[], policy_version=self.step,
        )

    async def initialize(self, entries, client, *, task_factory=make_task, concurrency: int = 32):
        sem = asyncio.Semaphore(max(1, concurrency))
        # In online_calibration mode, keep extra validated seed tasks in RESERVE so retiring
        # too_easy/too_hard tasks (especially under B1) immediately promotes fresh tasks.
        max_seed = max(self.pool.capacity * 4, 256) if self.cfg.online_calibration else self.pool.capacity

        def full():
            if self.cfg.online_calibration:
                return len(self.pool.entries) >= max_seed
            return not self.pool.open_slots()

        async def _prepare(entry):
            async with sem:
                with manifest.process_mode("train"):
                    task = await task_factory(self.pool.data, entry, self.ledger)
                if task is None or task.task_id in self.pool.entries:
                    return None
                if self.cfg.online_calibration:
                    return task, self.online_admission(task)
                try:
                    return task, await self.calibrate_candidate(task, client, scope="seed")
                except Exception as exc:
                    print(f"[initialize] skipping {task.task_id}: {type(exc).__name__}: {exc}", flush=True)
                    return None

        # Work in chunks but admit strictly in `entries` order, so the active/reserve split depends
        # only on the entry order and never on which planner call happened to finish first.
        entries = list(entries)
        chunk = max(1, concurrency)
        for start in range(0, len(entries), chunk):
            if full() or self.ledger.should_stop():
                break
            for prepared in await asyncio.gather(*(_prepare(e) for e in entries[start:start + chunk])):
                if prepared is None or full():
                    continue
                task, result = prepared
                if result.admitted:
                    self.pool.admit(task, result, calibrated=not self.cfg.online_calibration)
                    self.save()
        self.initialized = True
        self.save()

    async def collect(self, client, step, *, attempt: int = 0):
        rng = Random(seed_for(self.cfg.seed, "train", step, attempt) if attempt else seed_for(self.cfg.seed, "train", step))
        priorities = self.bottleneck.priority_tasks if self.bottleneck else None
        slots = self.bottleneck.cfg.priority_slots_per_batch if self.bottleneck else 0
        groups, seen = [], set()
        while len(groups) < self.cfg.envs_per_batch and len(seen) < self.cfg.max_envs_tried:
            remaining = self.cfg.max_envs_tried - len(seen)
            needed = self.cfg.envs_per_batch - len(groups)
            wave = self.wave_size(remaining, needed) if self.cfg.parallel_collect else min(needed, remaining)
            entries = self.pool.sample(wave, rng, priority=priorities, slots=slots, exclude=seen)
            slots = 0
            if not entries:
                break
            seen.update(entry.task_id for entry in entries)
            choices = [self.staircase.sample_rollout_k(self.pool.staircase[e.task_id], rng) for e in entries]

            async def attempts(entry, k):
                task = self.pool.task(entry)
                saved = self.pool.cached.get(task.task_id)
                first = []
                if saved and self.step - saved[0] in {0, 1}:
                    first = [t for t in saved[1] if t.k == k and t.reward is not None][:self.cfg.group_size]
                if len(first) == self.cfg.group_size:
                    return first
                return first + await self.rollouts.draw(
                    task, k, self.cfg.group_size - len(first), client, self.cfg.episode,
                    phase="train", seed=self.cfg.seed, scope=f"train-{step}",
                )

            batches = await asyncio.gather(*(attempts(e, k) for e, (k, _) in zip(entries, choices, strict=True)))
            for entry, (k, primary), trials in zip(entries, choices, batches, strict=True):
                # Every env that was rolled out is settled (calibration, k*, probes): those rollouts
                # are real data from the current policy, so none of them is thrown away.
                self.pool.cached.pop(entry.task_id, None)
                state = self.pool.staircase[entry.task_id]
                scored = [t.reward for t in trials if t.reward is not None]
                if not scored:
                    continue
                probe = not primary and state.pending_probe_k == k
                mean = sum(scored) / len(scored)
                if self.cfg.online_calibration and not entry.calibrated:
                    # First group is always at k=0 for all modes: serves as both calibration and training.
                    entry.calibrated = True
                    entry.k0_rate = mean
                    entry.would_b1_admit = 0.25 <= mean <= 0.75
                    retired = False
                    if mean > 0.75:
                        verdict = "too_easy"
                        retired = True
                        self.pool.retire(entry.task_id)
                        self.pool.promote()
                    elif mean < 0.25:
                        if self.cfg.mode == "b1":
                            verdict = "too_hard"
                            retired = True
                            self.pool.retire(entry.task_id)
                            self.pool.promote()
                        else:
                            starts = [s for s in state.startable_k if s > 0]
                            if starts:
                                verdict = "searching_k"
                                entry.searching_k = True
                                entry.search_groups = 0
                                state.k_star = starts[len(starts) // 2]
                                state.initial_k_star = state.k_star
                                state.pending_probe_k = None
                            else:
                                verdict = "unrecoverable"
                                retired = True
                                self.pool.retire(entry.task_id)
                                self.pool.promote()
                    else:
                        verdict = "in_band"
                        self.staircase.update_after_group(state, step, k, primary, scored)
                    cal_record = {
                        "step": step,
                        "task_id": entry.task_id,
                        "mode": self.cfg.mode,
                        "k0_mean": mean,
                        "would_b1_admit": entry.would_b1_admit,
                        "verdict": verdict,
                        "retired": retired,
                    }
                    append_jsonl(self.out / "online_calibration.jsonl", cal_record, fsync=True)
                    if entry.assignment_id is not None:
                        append_jsonl(self.out / "generated_task_audit.jsonl", {
                            "assignment_id": entry.assignment_id,
                            "step": step,
                            "task_id": entry.task_id,
                            "mode": self.cfg.mode,
                            "k0_mean": mean,
                            "would_b1_admit": entry.would_b1_admit,
                            "k_star": state.k_star,
                            "verdict": verdict,
                            "retired": retired,
                        }, fsync=True)
                elif self.cfg.online_calibration and entry.searching_k:
                    # Still in online start-finding phase: ends permanently on first group with any success.
                    if max(scored) > 0.0:
                        entry.searching_k = False
                        state.initial_k_star = state.k_star
                        self.staircase.update_after_group(state, step, k, primary, scored)
                    else:
                        entry.search_groups += 1
                        easier = [s for s in state.startable_k if s > state.k_star]
                        if not easier or entry.search_groups >= 4:
                            entry.searching_k = False
                            self.pool.retire(entry.task_id)
                            self.pool.promote()
                            append_jsonl(self.out / "online_calibration.jsonl", {
                                "step": step,
                                "task_id": entry.task_id,
                                "mode": self.cfg.mode,
                                "k0_mean": entry.k0_rate,
                                "would_b1_admit": entry.would_b1_admit,
                                "verdict": "unrecoverable",
                                "search_groups": entry.search_groups,
                                "retired": True,
                            }, fsync=True)
                        else:
                            state.k_star = easier[len(easier) // 2]
                            state.initial_k_star = state.k_star
                            state.pending_probe_k = None
                else:
                    self.staircase.update_after_group(state, step, k, primary, scored)
                entry.exposures += 1
                if k == 0:
                    entry.k0_rate = sum(scored) / len(scored)
                failures = [asdict(t) for t in trials if t.reward == 0]
                entry.recent_failures = (entry.recent_failures + failures)[-2:]
                if probe and self.bottleneck is not None:
                    self.bottleneck.observe_probe(state, k, [t.to_solver_trajectory() for t in trials])
                    self.bottleneck.on_parent_probe(state, k, state.k_star == k, step=self.step)
                if group := self.make_group(entry.task_id, k, step, trials):
                    groups.append(group)
        if self.cfg.parallel_collect:
            self._wave_stats.append((len(seen), len(groups)))
        # Usable groups beyond the cap were still settled above; only the first ones in sampling
        # order are trained on.
        return groups[:self.cfg.max_groups_per_batch or self.cfg.envs_per_batch]

    def wave_size(self, remaining: int, needed: int) -> int:
        """How many envs to roll out at once: all of them until we know the usable-group rate."""
        if not self.cfg.adaptive_wave or not self._wave_stats:
            return remaining
        ran = sum(r for r, _ in self._wave_stats)
        rate = max(sum(g for _, g in self._wave_stats) / max(ran, 1), 0.05)
        return max(1, min(remaining, ceil(1.25 * needed / rate)))

    def accept(self, receipt):
        if receipt["step"] != self.step + 1:
            raise ValueError(f"Unexpected training receipt for step {receipt['step']}")
        if self.bottleneck is not None:
            self.bottleneck.on_solver_update(receipt["update_index"], receipt["step"],
                                             [task_id_from_group(g) for g in receipt["group_ids"]])
        self.step = receipt["step"]
        self.pending = []
        self.maintenance = True
        self.save()
        append_jsonl(self.out / "training.jsonl", receipt, fsync=True)

    async def _drain_bg_generation(self, *, wait: bool = False):
        if self._bg_gen_task is None:
            return
        if not wait and not self._bg_gen_task.done():
            return
        try:
            results = await self._bg_gen_task
        except Exception as exc:
            print(f"[bg_generate] failed: {type(exc).__name__}: {exc}", flush=True)
            self._bg_gen_task = None
            return
        self._bg_gen_task = None
        for assignment, sample, bottleneck_id, task, cost in results:
            if task is not None and task.task_id not in self.pool.entries:
                self.pool.admit(task, self.online_admission(task),
                                assignment=assignment, calibrated=False)
            if bottleneck_id and self.bottleneck is not None:
                self.bottleneck.on_exercise_result(
                    bottleneck_id, task.task_id if task else None,
                    task is not None, sample=sample, step=self.step, api_cost_usd=cost,
                )
        self.save()

    async def maintain(self):
        await self._drain_bg_generation(wait=False)
        if self.step % self.cfg.review_interval == 0:
            retired = review(self.pool, mode=self.cfg.mode, stale_groups=self.cfg.stale_groups,
                             bottleneck=self.bottleneck)
            self.pool.promote()
            append_jsonl(self.out / "review.jsonl", {"step": self.step, "retired": retired}, fsync=True)
        if (self.generate is not None and self.step % self.cfg.generation_interval == 0
                and self.step < self.cfg.total_steps and not self.ledger.should_stop()):
            if self.cfg.online_calibration and hasattr(self.generate, "start_background"):
                await self._drain_bg_generation(wait=True)
                self._bg_gen_task = self.generate.start_background(self)
            else:
                handle = await self.trainer.acquire()
                async with self.client_factory(handle.endpoint) as client:
                    await self.generate(self, client)
        self.maintenance = False
        self.save()

    async def run(self, entries=(), *, task_factory=make_task):
        self.out.mkdir(parents=True, exist_ok=True)
        receipt = await self.trainer.recover_update(self.step)
        if receipt is not None and receipt["step"] > self.step:
            if not self.pending:
                raise RuntimeError("Worker has a newer receipt than the saved PDDL batch")
            self.accept(receipt)
        if self.maintenance:
            await self.maintain()
        if not self.initialized:
            handle = await self.trainer.acquire()
            async with self.client_factory(handle.endpoint) as client:
                await self.initialize(entries, client, task_factory=task_factory)
        while self.step < self.cfg.total_steps and not self.ledger.should_stop():
            if not self.pool.active():
                raise RuntimeError("The calibration and review pipeline left no trainable PDDL tasks")
            handle = await self.trainer.acquire()
            next_step = self.step + 1
            if not self.pending:
                max_tries = 32 if self.cfg.online_calibration else 1
                with self.ledger.measure("train"):
                    async with self.client_factory(handle.endpoint) as client:
                        for attempt in range(max_tries):
                            self.pending = await self.collect(client, next_step, attempt=attempt)
                            if self.pending or self.ledger.should_stop() or not self.pool.active():
                                break
                if not self.pending:
                    if self.ledger.should_stop():
                        break
                    raise RuntimeError(f"No group with reward variance at step {next_step}")
                self.save()
            self.trainer.solver_step = next_step
            with self.ledger.measure("train"):
                await self.trainer.submit(handle, self.pending, role="solver")
            self.accept(self.trainer.confirmed_update(handle.update_index))
            await self.maintain()
        if self._bg_gen_task is not None:
            self._bg_gen_task.cancel()
            try:
                await self._bg_gen_task
            except BaseException:
                pass
            self._bg_gen_task = None
        await self.trainer.close()


def load_config(base, condition):
    with base.open("rb") as stream:
        contents = tomllib.load(stream)
    with condition.open("rb") as stream:
        for key, value in tomllib.load(stream).items():
            contents[key] = contents.get(key, {}) | value if isinstance(value, dict) else value
    budget = contents.pop("budget")
    proposer = contents.pop("proposer")
    contents["domains"] = tuple(contents["domains"])
    ep = dict(contents["episode"])
    if "stop" in ep and isinstance(ep["stop"], list):
        ep["stop"] = tuple(ep["stop"])
    contents["episode"] = EpisodeConfig(**ep)
    contents["staircase"] = StaircaseConfig(**contents["staircase"])
    contents["bottleneck"] = BottleneckConfig(**contents["bottleneck"])
    return LoopConfig(**contents), budget, proposer


async def train(args):
    from ..generation.proposer import Generator

    cfg, budget, proposer = load_config(args.base, args.config)
    args.out.mkdir(parents=True, exist_ok=True)
    ledger = BudgetLedger(args.out / "budget.jsonl", "pddl-train", budget["gpu_hours_total"], gpus=args.gpus)
    pool = PDDLPool(cfg.pool_capacity, args.data.resolve(), extra_capacity=cfg.bottleneck.extra_capacity)
    if cfg.task_table:
        entries = [row for row in load_task_table(Path(cfg.task_table)) if row["domain"] in cfg.domains]
        factory = make_task_from_row
    else:
        entries = [e for e in manifest.load(pool.data, split="train") if e.domain in cfg.domains]
        factory = make_task
    # Same seed => same order for every arm; initialize() admits strictly in this order.
    Random(cfg.seed).shuffle(entries)
    generation = Generator(pool.data, args.out, proposer, args.proposer_endpoint)
    trainer = VerlBridgeTrainer(args.bridge_dir, public_base_url=args.public_base_url)
    loop = PDDLLoop(cfg, pool, trainer, Rollouts(args.out / "rollouts.jsonl", ledger), ledger,
                    args.out, generate=generation)
    await loop.run(entries, task_factory=factory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("cmd/rewind_pddl/base.toml"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/pddl"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bridge-dir", type=Path, required=True)
    parser.add_argument("--public-base-url")
    parser.add_argument("--proposer-endpoint")
    parser.add_argument("--gpus", type=int, required=True)
    asyncio.run(train(parser.parse_args()))


if __name__ == "__main__":
    main()
