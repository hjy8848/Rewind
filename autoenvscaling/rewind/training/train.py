"""Run a prepared REWIND training pool through upstream SelfPlayLoop."""

import argparse
import asyncio
import json
import os
import tomllib
from collections import deque
from contextlib import suppress
from dataclasses import asdict, replace
from math import ceil
from pathlib import Path
from random import Random
from typing import Protocol, TypedDict, runtime_checkable

from autoenvscaling.calibration.solver import SolverEndpoint
from autoenvscaling.config import Settings
from autoenvscaling.pool import RETIRED
from autoenvscaling.rewind.calibration.calibrator import calibrate
from autoenvscaling.rewind.evaluation.heldout_runner import (
    configure_heldout_contamination,
    load_holdout,
)
from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.rewind.oracle.validator import split_records_path
from autoenvscaling.rewind.runner import (
    DOCKER_ENVIRONMENT,
    BoundedRunner,
    DockerPublicNetworkRunner,
    offline_harbor,
)
from autoenvscaling.rewind.runtime import (
    append_jsonl,
    load_jsonl_rows,
    require_loopback_network,
)
from autoenvscaling.rewind.schemas import CalibrationResult, ParsedTask, StaircaseState
from autoenvscaling.rewind.training.b2_sft_collector import collect_sft
from autoenvscaling.rewind.training.bottleneck import (
    BottleneckConfig,
    BottleneckManager,
    discard_partial_line,
)
from autoenvscaling.rewind.training.generation import (
    ProposerStreamlineConfig,
    generation_factory,
    restore_generated,
)
from autoenvscaling.rewind.training.prompt_builder import (
    configure_solver,
    load_chat,
    prompt_hash,
    shared_proposer_prompt,
)
from autoenvscaling.rewind.training.rollout_fn import RewindPool, RolloutBridge
from autoenvscaling.rewind.training.staircase_pool import StaircaseConfig, StaircaseTaskPool
from autoenvscaling.sandbox.docker_backend import run_command
from autoenvscaling.selfplay.loop import FRONTIER, STATIC, LoopConfig, SelfPlayLoop, SolverBatch
from autoenvscaling.selfplay.schedule import GENERATE, REVIEW
from autoenvscaling.selfplay.trainer import FixedEndpointTrainer
from autoenvscaling.tasks import HarborTask
from autoenvscaling.training.miles.bridge import MilesBridgeTrainer
from autoenvscaling.training.miles.launcher import latest_checkpoint
from autoenvscaling.training.verl.bridge import VerlBridgeTrainer
from autoenvscaling.trajectories.export import write_jsonl_atomic
from autoenvscaling.trajectories.schema import SolverTrajectory, Turn
from autoenvscaling.validation.harbor_runner import HarborRunner

CONDITIONS = {"exp_b1_filter": "b1", "exp_b2_sft_rl": "b2", "exp_b3_text_hint": "b3",
              "exp_rewind": "rewind", "bottleneck": "rewind"}


def overlay(base: dict, update: dict) -> dict:
    result = dict(base)
    for key, value in update.items():
        prior = result.get(key)
        result[key] = overlay(prior, value) if isinstance(prior, dict) and isinstance(value, dict) else value
    return result


def load_training_config(base: Path, config: Path) -> dict:
    defaults = tomllib.loads(base.read_text(encoding="utf-8"))
    overrides = tomllib.loads(config.read_text(encoding="utf-8"))
    parent = overrides.pop("extends", None)
    if parent is not None:
        defaults = overlay(defaults, tomllib.loads(config.with_name(parent).read_text(encoding="utf-8")))
    return overlay(defaults, overrides)


def _read_prepared_rows(path: Path) -> list[ParsedTask]:
    tasks = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("kind") in ("rewind-training-manifest", "rewind-week1-parent"):
            continue
        if "id" in row:
            if not row["id"].endswith("/validated") or row["value"] is None:
                continue
            row = row["value"]
        parsed = ParsedTask.model_validate(row)
        if not parsed.validated_3x or parsed.empty_sol_score >= 0.5:
            raise ValueError(f"task {parsed.task_id} has not passed shared validation")
        tasks.append(parsed)
    if not tasks or len({task.task_id for task in tasks}) != len(tasks):
        raise ValueError("the prepared task list must be nonempty and have distinct IDs")
    return tasks


def export_prepared(source: Path, holdout: Path, output: Path, *, week1_model: str | None = None) -> None:
    reserved, digest = load_holdout(holdout)
    rows = [task.model_dump() for task in _read_prepared_rows(source) if task.task_id not in reserved]
    parents = []
    if week1_model is not None:
        scans = {row["id"]: row["value"] for row in load_jsonl_rows(source, allow_truncated_tail=True)}
        selected = {}
        for key, task in scans.items():
            if not key.endswith("/validated") or not task or task["task_id"] in reserved:
                continue
            baseline = scans.get(f"{key.removesuffix('/validated')}/{week1_model}/0")
            if baseline and baseline["task_id"] == task["task_id"] and baseline.get("trials"):
                selected[task["task_id"]] = baseline
        rows = [row for row in rows if row["task_id"] in selected]
        parents = [
            {"kind": "rewind-week1-parent", "source": "LiteCoder", "model": week1_model,
             "task_id": row["task_id"], "p0": selected[row["task_id"]]["mean"],
             "trials": selected[row["task_id"]]["trials"]}
            for row in rows
        ]
    if not rows:
        raise ValueError("no validated training tasks remain after excluding the holdout")
    write_jsonl_atomic(output, [
        {"kind": "rewind-training-manifest", "holdout_sha256": digest}, *rows, *parents,
    ])


def prepared_tasks(path: Path, holdout: Path) -> list[ParsedTask]:
    reserved, digest = load_holdout(holdout)
    tasks = _read_prepared_rows(path)
    duplicates = sorted(task.task_id for task in tasks if task.task_id in reserved)
    if duplicates:
        raise ValueError(f"prepared training tasks overlap the frozen holdout: {', '.join(duplicates)}")
    with path.open(encoding="utf-8") as stream:
        header = json.loads(stream.readline())
    if header != {"kind": "rewind-training-manifest", "holdout_sha256": digest}:
        raise ValueError("prepare the training manifest against this frozen holdout before training")
    return tasks


def install_week1_parent_feedback(path: Path, pool: RewindPool) -> bool:
    """Seed the proposer with archived diagnostics without changing formal calibration."""
    parents = {row["task_id"]: row for row in load_jsonl_rows(path)
               if row.get("kind") == "rewind-week1-parent"}
    for entry in pool.entries.values():
        task = pool.task(entry)
        parent = parents.get(task.task_id)
        if parent is None or pool.latest_rollouts(entry.task_id, limit=1):
            continue
        if entry.calibration is None:
            entry.calibration = {"mean": parent["p0"]}
        trials = [
            SolverTrajectory(**{
                **trial, "task_id": entry.task_id, "turns": [Turn(**t) for t in trial["turns"]],
            })
            for trial in parent["trials"]
        ]
        pool.record_rollouts(entry.task_id, trials, step=0, count_exposure=False)
    return bool(parents)


class SolverUpdateReceipt(TypedDict):
    update_index: int
    step: int
    group_ids: list[str]


@runtime_checkable
class ConfirmsSolverUpdates(Protocol):
    def confirmed_update(self, update_index: int) -> SolverUpdateReceipt: ...


class BudgetedLoop(SelfPlayLoop):
    def __init__(self, *args, ledger, adaptive_oversampling=False, bottleneck=None,
                 require_full_batch=False, background_generation=False, online_calibration=False, **kwargs):
        self.ledger = ledger
        self.adaptive_oversampling = adaptive_oversampling
        self.bottleneck = bottleneck
        self.require_full_batch = require_full_batch
        self.background_generation = background_generation
        self.online_calibration = online_calibration
        self.generation_task = None
        self.policy_lock = asyncio.Lock() if background_generation and not online_calibration else None
        super().__init__(*args, **kwargs)
        self.update_receipts = self.trainer if isinstance(self.trainer, ConfirmsSolverUpdates) else None
        self.recent_batches: deque[tuple[int, int]] = deque(maxlen=8)
        if adaptive_oversampling:
            for row in load_jsonl_rows(self.run_dir / "metrics.jsonl", allow_truncated_tail=True):
                if row["event"] == "solver_update" and row["envs_tried"]:
                    self.recent_batches.append((row["grouping"]["groups_kept"], row["envs_tried"]))
                elif row["event"] == "solver_step_empty" and row["envs_tried"]:
                    self.recent_batches.append((row["groups"]["groups_kept"], row["envs_tried"]))

    def log(self, event, **data):
        super().log(event, **data)
        if event == "solver_update" and self.bottleneck is not None:
            if self.update_receipts is not None:
                self.bottleneck.on_solver_update(**self.update_receipts.confirmed_update(data["update_index"]))
            else:
                self.bottleneck.check_training_waits(data["step"])
        if event in {"solver_update", "solver_step_empty", "proposer_update"} and self.ledger.should_stop():
            self._stop_with_current_checkpoint()

    def _stop_with_current_checkpoint(self):
        self.config.total_solver_steps = self.state.solver_steps
        self.schedule = replace(self.schedule, total_solver_steps=self.state.solver_steps)

    async def _collect_rollouts(self, endpoint, step):
        if not self.online_calibration:
            return await super().collect_solver_batch(endpoint, step)
        batch = SolverBatch()
        target = self.settings.selfplay.solver_envs_per_batch if self.require_full_batch else 1
        for _ in range(32):
            batch = await super().collect_solver_batch(endpoint, step, batch=batch)
            if len(batch.groups) >= target or self.ledger.should_stop():
                break
            kept = {group.group_id for group in batch.groups}
            available = sum(entry.task_id not in kept for entry in self.pool.active())
            if len(kept) + available < target:
                break
        return batch

    async def collect_solver_batch(self, endpoint, step):
        if self.generation_task is not None and self.generation_task.done():
            await self.generation_task
            self.generation_task = None
        if self.ledger.should_stop():
            self._stop_with_current_checkpoint()
            return SolverBatch()
        if self.bottleneck is not None:
            self.bottleneck.check_training_waits(step - 1)
        if isinstance(self.trainer, MilesBridgeTrainer) and self.trainer.confirm_updates:
            self.trainer.solver_step = step
        original_extras = self.config.oversample_envs
        if self.adaptive_oversampling and self.recent_batches:
            kept = sum(kept for kept, _ in self.recent_batches)
            tried = sum(tried for _, tried in self.recent_batches)
            # Smooth the recent rate so a short perfect streak leaves some headroom.
            rate = (kept + 1) / (tried + 2)
            target = self.settings.selfplay.solver_envs_per_batch
            extras = min(original_extras, ceil(target / rate) - target)
            self.log("solver_sampling_budget", step=step, oversample_envs=extras,
                     recent_groups_kept=kept, recent_envs_tried=tried)
            self.config.oversample_envs = extras
        try:
            if self.bottleneck is None:
                batch = await self._collect_rollouts(endpoint, step)
            else:
                priority_slots = min(self.bottleneck.cfg.priority_slots_per_batch,
                                     self.settings.selfplay.solver_envs_per_batch)
                with self.pool.sampling(
                    priority_slots, count_rollout_variance=self.update_receipts is None,
                ) as variance_groups:
                    batch = await self._collect_rollouts(endpoint, step)
                if variance_groups:
                    self.bottleneck.on_rollout_groups(step, variance_groups)
        finally:
            self.config.oversample_envs = original_extras
        if self.adaptive_oversampling and batch.envs_tried:
            self.recent_batches.append((batch.stats.groups_kept, batch.envs_tried))
        if self.ledger.should_stop():
            self._stop_with_current_checkpoint()
            batch.groups.clear()
        elif self.require_full_batch and len(batch.groups) < self.settings.selfplay.solver_envs_per_batch:
            self.log("solver_underfilled_batch", step=step, groups=len(batch.groups), envs_tried=batch.envs_tried)
            batch.groups.clear()
        return batch

    async def refresh(self, endpoint, step, events):
        if self.ledger.should_stop():
            return []
        if self.config.mode == STATIC:
            events = tuple(event for event in events if event == REVIEW)
        if self.background_generation and GENERATE in events:
            await super().refresh(endpoint, step, tuple(event for event in events if event == REVIEW))
            if self.generation_task is not None and self.generation_task.done():
                await self.generation_task
                self.generation_task = None
            if self.generation_task is None:
                self.generation_task = asyncio.create_task(self.generate(endpoint, step, train=False))
            return []
        return await super().refresh(endpoint, step, events)

    async def submit_solver(self, handle, groups):
        if self.policy_lock is None:
            await super().submit_solver(handle, groups)
        else:
            async with self.policy_lock:
                await super().submit_solver(handle, groups)

    async def run(self):
        try:
            return await super().run()
        finally:
            if self.generation_task is not None:
                self.generation_task.cancel()
                with suppress(asyncio.CancelledError):
                    await self.generation_task

    async def generate(self, endpoint, step, *, train):
        if self.bottleneck is not None:
            cfg = self.bottleneck.cfg
            assignments = self.bottleneck.take_pending(cfg.max_new_per_round)
            if assignments:
                proposer = self.proposer_spec(endpoint)
                pipeline = self.pipeline_factory(proposer, endpoint)
                result = await pipeline.run_round(
                    assignments, episodes_per_assignment=cfg.exercises_per_bottleneck,
                    round_id=f"round-{step:06d}-bn", step=step,
                )
                self.log("generate_bottleneck", step=step, round=result.summary(), pool=self.pool.summary())
                if self.ledger.should_stop():
                    self._stop_with_current_checkpoint()
                    return []
            with self.pool.sampling(0):
                return await super().generate(endpoint, step, train=train)
        return await super().generate(endpoint, step, train=train)


async def _verify_and_write_metadata(
    out: Path,
    *,
    condition: str,
    config: dict,
    holdout_digest: str,
    solver_prompt: str,
    proposer_prompt: str,
    backend: str,
    allow_commit_change: bool = False,
) -> dict:
    commit = await run_command(["git", "rev-parse", "HEAD"], timeout=10)
    if commit.returncode:
        raise ValueError("training needs a Git checkout for provenance")
    meta = {
        "condition": condition,
        "configuration": config,
        "git_commit": commit.stdout.decode().strip(),
        "holdout_sha256": holdout_digest,
        "solver_prompt_sha256": prompt_hash(solver_prompt),
        "proposer_prompt_sha256": prompt_hash(proposer_prompt),
        "backend": backend,
    }
    meta_path = out / "run_meta.json"
    if meta_path.exists():
        previous = json.loads(meta_path.read_bytes())
        if allow_commit_change:
            prev_core = {k: v for k, v in previous.items() if k not in {"git_commit", "resumed_from_commit"}}
            curr_core = {k: v for k, v in meta.items() if k != "git_commit"}
            if prev_core != curr_core:
                raise ValueError("run configuration changed; select a fresh output directory")
            if previous.get("git_commit") != meta["git_commit"]:
                meta["resumed_from_commit"] = previous.get("git_commit")
        elif previous != meta:
            raise ValueError("run configuration changed; select a fresh output directory")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def _build_trainer(args, config: dict, *, confirm_updates=False):
    if config.get("sft_collect", {}).get("enabled"):
        if not args.sft_checkpoint or latest_checkpoint(args.sft_checkpoint) is None:
            raise ValueError("B2 RL requires --sft-checkpoint pointing to a completed Miles SFT run")
        (args.out / "sft_warm_start.json").write_text(
            json.dumps({"checkpoint_dir": str(args.sft_checkpoint.resolve())}) + "\n", encoding="utf-8",
        )
    solver_timeout_s = config.get("harness", {}).get("solver_timeout_s")
    if args.dry_run_steps is not None:
        ep = SolverEndpoint.from_env()
        if solver_timeout_s is not None:
            ep = replace(ep, timeout_sec=float(solver_timeout_s))
        return FixedEndpointTrainer(ep, out_dir=args.out / "batches")
    if not args.bridge_dir:
        raise ValueError("live RL requires --bridge-dir for a configured training worker")
    if config.get("trainer_backend") == "verl":
        return VerlBridgeTrainer(args.bridge_dir, public_base_url=args.public_base_url,
                                 solver_timeout_s=solver_timeout_s)
    return MilesBridgeTrainer(args.bridge_dir, public_base_url=args.public_base_url,
                              confirm_updates=confirm_updates, solver_timeout_s=solver_timeout_s)


async def _calibrate_initial_pool(
    tasks: list[ParsedTask],
    *,
    results_path: Path,
    endpoint,
    settings: Settings,
    mode: str,
    runner,
    ledger: BudgetLedger,
    offline: bool,
    base_turns: int,
    concurrency: int,
    pool: RewindPool,
    bridge: RolloutBridge,
    trainer,
) -> None:
    previous = {row["task_id"]: row for row in load_jsonl_rows(results_path, allow_truncated_tail=True)}
    gate = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()

    async def initialize(parsed: ParsedTask):
        prior = previous.get(parsed.task_id)
        if prior is not None:
            group = prior.pop("first_group", [])
            result = CalibrationResult.model_validate(prior)
            return result, ([SolverTrajectory.from_dict(row) for row in group]
                            if result.policy_version == bridge.policy_version() else [])
        task = HarborTask(Path(parsed.task_dir))
        captured = []
        async with gate:
            if ledger.should_stop():
                return None, []
            result = await calibrate(
                task, parsed, endpoint, settings, mode=mode, runner=runner,
                ledger=ledger, offline=offline, strict=True, base_max_turns=base_turns,
                split_records=split_records_path(task, settings) if mode == "rewind" else None,
                captured_trajectories=captured,
                policy_version=bridge.policy_version(),
            )
            async with write_lock:
                append_jsonl(results_path, {**result.model_dump(),
                                           "first_group": [asdict(trial) for trial in captured]}, fsync=True)
        return result, captured

    results_by_task = await asyncio.gather(
        *(initialize(parsed) for parsed in tasks), return_exceptions=True,
    )
    for parsed, item in zip(tasks, results_by_task, strict=True):
        if isinstance(item, BaseException):
            if ledger.should_stop():
                await trainer.close()
            raise item
        result, captured = item
        if result is not None and result.admitted:
            task = HarborTask(Path(parsed.task_dir))
            entry = pool.admit(task, source="rewind", copy=False, calibration=result.model_dump())
            bridge.add_task(entry.task_id, parsed, result, initial_group=captured)


async def run(args, config):
    mode = config["calibrator"]["mode"]
    bottleneck_cfg = BottleneckConfig(**config.get("bottleneck", {})) if mode == "rewind" else BottleneckConfig()
    proposer_model = config.get("models", {}).get("proposer_model", "")
    if bottleneck_cfg.enabled and not proposer_model and not args.collect_sft:
        raise ValueError("bottleneck training requires models.proposer_model")
    proposer_cfg = ProposerStreamlineConfig.from_dict(config.get("proposer"))
    settings = Settings(work_dir=args.out)
    from autoenvscaling.config import _apply as _apply_settings
    for section in ("selfplay", "calibration"):
        if section in config and isinstance(config[section], dict):
            _apply_settings(getattr(settings, section), config[section])
    settings.sandbox.backend = config["sandbox"]["backend"]
    settings.sandbox.harbor_env = config["sandbox"]["harbor_env"]
    settings.sandbox.proposer_timeout_s = proposer_cfg.timeout_s
    settings.calibration.max_revisions = proposer_cfg.max_revisions
    heldout_src = (
        (config.get("validation") or {}).get("heldout_dataset")
        or os.environ.get("AES_VALIDATION_HELDOUT_DATASET")
    )
    if heldout_src:
        settings.validation.heldout_dataset = str(heldout_src)
    offline = settings.sandbox.harbor_env == "singularity"
    if offline:
        require_loopback_network("Singularity training must run inside the isolated Harbor worker")
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = prepared_tasks(args.prepared_tasks, args.holdout)
    held_out, holdout_digest = load_holdout(args.holdout)
    holdout_dataset = getattr(args, "holdout_dataset", None)
    holdout_meta = json.loads(args.holdout.read_bytes())
    if holdout_dataset is not None or holdout_meta.get("dataset_dir"):
        configure_heldout_contamination(
            settings,
            holdout=args.holdout,
            dataset_dirs=[holdout_dataset] if holdout_dataset is not None else [],
            dest_dir=args.out / "contamination" / "frozen-holdout",
        )
    base_turns = config.get("harness", {}).get("base_max_turns", 40)
    neutral = config.get("harness", {}).get("use_neutral_prompt", False)
    tools = json.loads(args.solver_tools.read_text(encoding="utf-8"))
    chat = load_chat(args.solver_prompt, tools, neutral=neutral)
    proposer = shared_proposer_prompt(
        args.proposer_prompt.read_text(encoding="utf-8"),
        max_turns=proposer_cfg.max_turns,
        allowed_base_images=proposer_cfg.allowed_base_images,
    )
    budget = config["budget"].get("gpu_hours_total")
    if budget is None or budget <= 0:
        raise ValueError("configure a positive budget.gpu_hours_total")
    gpus = config.get("gpus", 0)
    if args.dry_run_steps is None and not args.collect_sft and gpus < 1:
        raise ValueError("live RL requires the allocated GPU count in base.toml (gpus)")
    ledger = BudgetLedger(args.out / "budget_ledger.jsonl", args.out.name, budget, gpus=gpus)
    condition = CONDITIONS.get(args.config.stem, args.config.stem)
    await _verify_and_write_metadata(
        args.out,
        condition=condition,
        config=({**config, "bottleneck": asdict(bottleneck_cfg)} if bottleneck_cfg.enabled else
                {k: v for k, v in config.items() if k != "bottleneck"}),
        holdout_digest=holdout_digest,
        solver_prompt=chat.system_prompt,
        proposer_prompt=proposer,
        backend=settings.sandbox.harbor_env,
        allow_commit_change=getattr(args, "allow_commit_change", False),
    )
    concurrency = config.get("concurrency", {}).get("trials", 8)
    remote_workers = config.get("concurrency", {}).get("remote_workers") or []
    backend = (
        offline_harbor(args.out / "jobs", concurrency)
        if offline
        else DockerPublicNetworkRunner(
            HarborRunner(args.out / "jobs", env_type=settings.sandbox.harbor_env,
                         max_concurrent=concurrency, environment_import_path=DOCKER_ENVIRONMENT)
        )
    )
    if remote_workers and not offline:
        from autoenvscaling.rewind.remote_runner import MultiHostRunner, RemoteHarborRunner
        host_runners = [(backend, concurrency)]
        for worker_cfg in remote_workers:
            w_slots = int(worker_cfg.get("slots", concurrency))
            host_runners.append((RemoteHarborRunner(worker_cfg["url"], args.out / "jobs"), w_slots))
        runner = MultiHostRunner(host_runners)
        concurrency = runner.concurrency
    else:
        runner = BoundedRunner(backend, concurrency)
    if args.collect_sft:
        teacher = configure_solver(SolverEndpoint.from_env(), neutral=neutral)
        count = await collect_sft([HarborTask(Path(task.task_dir)) for task in tasks], teacher,
                                  runner=runner, settings=settings, ledger=ledger, out=args.out,
                                  chat=chat, attempts_per_task=args.teacher_attempts)
        print(f"B2 SFT rows: {count}")
        return int(count == 0)

    trainer = _build_trainer(args, config, confirm_updates=bottleneck_cfg.enabled)
    online = config.get("online_calibration", False)
    background = config.get("background_generation", False) and bool(proposer_model)
    if background and (not isinstance(trainer, VerlBridgeTrainer) or not proposer_cfg.disable_solver_tool):
        raise ValueError("background generation requires veRL and proposer.disable_solver_tool")
    state_path = args.out / "rollout_groups.jsonl"
    mode_config = FRONTIER if proposer_model else STATIC
    pool = RewindPool.load(args.out / "pool", capacity=config.get("pool_capacity", len(tasks)))
    pool.held_out = set(held_out)
    bottleneck = None
    if bottleneck_cfg.enabled:
        bottleneck = BottleneckManager(bottleneck_cfg, pool, mode=mode,
                                       events_path=args.out / "bottleneck_events.jsonl")
        pool.bottleneck = bottleneck
        for path in (state_path, args.out / "generated_tasks.jsonl", args.out / "generated_task_audit.jsonl"):
            discard_partial_line(path)
    elif online:
        discard_partial_line(state_path)
        discard_partial_line(args.out / "generated_tasks.jsonl")
        discard_partial_line(args.out / "generated_task_audit.jsonl")
    loop = BudgetedLoop(settings, LoopConfig(
        mode=mode_config, train_proposer=False, total_solver_steps=args.dry_run_steps or args.steps,
        max_empty_solver_steps=1 if online else LoopConfig.max_empty_solver_steps,
        proposer_model=proposer_model,
        max_concurrent_solver_envs=concurrency, solver_chat=chat, seed=config["seed"],
    ), pool=pool, trainer=trainer, run_dir=args.out, ledger=ledger,
        adaptive_oversampling=config.get("adaptive_oversampling", False), bottleneck=bottleneck,
        require_full_batch=config.get("require_full_solver_batch", False), background_generation=background,
        online_calibration=online)
    loop.schedule = replace(loop.schedule, refresh_pool=True)
    if isinstance(trainer, FixedEndpointTrainer):
        trainer.next_index = loop.state.solver_steps
    if ledger.should_stop():
        await trainer.close()
        return 0
    staircase = StaircaseTaskPool(StaircaseConfig(**config.get("staircase", {})),
                                  is_waiting=bottleneck.is_waiting if bottleneck else None)
    bridge = RolloutBridge(pool, staircase,
                           mode=mode, settings=settings, runner=runner, ledger=ledger,
                           rng=Random(config["seed"] + loop.state.solver_steps),
                           step=lambda: loop.state.solver_steps + 1, journal=state_path,
                           policy_version=lambda: loop.state.solver_steps,
                           base_max_turns=base_turns, binary=config.get("reward_mode") == "binary",
                           neutral=neutral, condition=condition, bottleneck=bottleneck,
                           online_calibration=online)
    rollout_revisions = {}
    retirements = {}
    for row in load_jsonl_rows(state_path, allow_truncated_tail=True):
        state = StaircaseState.model_validate(row["state"])
        pool.staircase[state.task_id] = state
        if state.online_reject_reason:
            retirements.setdefault(state.task_id, (row["step"], state.online_reject_reason))
        if bottleneck is not None:
            rollout_revisions[row["task_id"]] = row.get("bottleneck_event_number", 0)
    if bottleneck is not None:
        bottleneck.restore_staircase(rollout_revisions)
    restore_generated(args.out / "generated_tasks.jsonl", bridge)
    if isinstance(trainer, MilesBridgeTrainer) and trainer.confirm_updates:
        receipt = await trainer.recover_update(loop.state.solver_steps)
        if receipt is not None:
            if bottleneck is not None:
                bottleneck.on_solver_update(**receipt)
            if receipt["step"] > loop.state.solver_steps:
                loop.state.solver_steps = receipt["step"]
                loop.state.save(loop.state_path)
        if loop.state.solver_steps >= loop.config.total_solver_steps:
            await trainer.close()
            return 0
    endpoint = configure_solver((await trainer.acquire()).endpoint, neutral=neutral)
    if proposer_model:
        loop.pipeline_factory = generation_factory(settings=settings, bridge=bridge, runner=runner,
                                                   out=args.out, neutral=neutral, base_turns=base_turns,
                                                   held_out=held_out, concurrency=concurrency,
                                                   proposer_cfg=proposer_cfg, bottleneck=bottleneck,
                                                   policy_lock=loop.policy_lock, background_generation=background)
    if online:
        for parsed in tasks:
            entry = pool.admit(HarborTask(Path(parsed.task_dir)), source="rewind", copy=False)
            if entry.task_id not in bridge.tasks and entry.status != RETIRED:
                result = CalibrationResult.model_validate(entry.calibration) if entry.calibration else None
                bridge.add_task(entry.task_id, parsed, result)
        for task_id, (step, reason) in retirements.items():
            entry = pool.entries.get(task_id)
            if entry is not None and entry.status != RETIRED:
                pool._retire(entry, step, reason)
                pool.promote_reserve(step)
    else:
        await _calibrate_initial_pool(
            tasks, results_path=args.out / "calibration.jsonl", endpoint=endpoint, settings=settings,
            mode=mode, runner=runner, ledger=ledger, offline=offline, base_turns=base_turns,
            concurrency=concurrency, pool=pool, bridge=bridge, trainer=trainer,
        )
    install_week1_parent_feedback(args.prepared_tasks, pool)
    pool.save()
    loop.rollout_fn = bridge.rollout_fn
    loop.review_fn = bridge.review_fn
    if ledger.should_stop():
        await trainer.close()
    else:
        with ledger.measure("train"):
            resume_generation = bottleneck is not None and any(
                record.status == "generating" for record in bottleneck.records.values()
            )
            if resume_generation:
                await loop.generate(endpoint, loop.state.solver_steps, train=False)
            if resume_generation and ledger.should_stop():
                await trainer.close()
            else:
                await loop.run()
    totals = ledger.totals()
    efficiency = {"condition": condition, "admitted": len(pool.entries),
                  "api_cost_usd": totals.api_cost_usd, "gpu_hours": totals.gpu_seconds / 3600,
                  "n_steps": [bridge.tasks[e.task_id].n_steps for e in pool.active()
                              if e.task_id in bridge.tasks]}
    (args.out / "efficiency.jsonl").write_text(json.dumps(efficiency) + "\n", encoding="utf-8")
    return 0


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", required=True, type=Path)
    cli.add_argument("--base", type=Path, default=Path("cmd/rewind/base.toml"))
    cli.add_argument("--ablation", type=Path)
    cli.add_argument("--prepared-tasks", required=True, type=Path)
    cli.add_argument("--holdout", required=True, type=Path)
    cli.add_argument("--holdout-dataset", type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--solver-prompt", required=True, type=Path)
    cli.add_argument("--proposer-prompt", required=True, type=Path)
    cli.add_argument("--solver-tools", required=True, type=Path)
    cli.add_argument("--dry-run-steps", type=int)
    cli.add_argument("--steps", type=int)
    cli.add_argument("--bridge-dir", type=Path, help="Shared control directory for the configured worker")
    cli.add_argument("--trainer-backend", choices=("verl", "miles"))
    cli.add_argument("--trial-slots", type=int, help="Override concurrency.trials for this run")
    cli.add_argument("--public-base-url")
    cli.add_argument("--collect-sft", action="store_true")
    cli.add_argument("--teacher-attempts", type=int, default=4)
    cli.add_argument("--sft-checkpoint", type=Path, help="completed Miles SFT run to use for B2")
    cli.add_argument("--allow-commit-change", action="store_true",
                     help="allow resuming in --out after a Git commit change if config is unchanged")
    args = cli.parse_args(argv)
    if args.dry_run_steps is not None and args.dry_run_steps < 1:
        cli.error("dry-run-steps must be positive")
    if args.trial_slots is not None and args.trial_slots < 1:
        cli.error("trial-slots must be positive")
    try:
        config = load_training_config(args.base, args.config)
        if args.ablation:
            overrides = tomllib.loads(args.ablation.read_text(encoding="utf-8"))
            if overrides.get("harness", {}).get("invert_neutral_prompt"):
                overrides = {"harness": {"use_neutral_prompt": not config.get("harness", {}).get(
                    "use_neutral_prompt", False
                )}}
            config = overlay(config, overrides)
        if args.trainer_backend:
            config["trainer_backend"] = args.trainer_backend
        if args.trial_slots is not None:
            config.setdefault("concurrency", {})["trials"] = args.trial_slots
        step_limit = config.get("solver_step_limit")
        args.steps = args.steps if args.steps is not None else (step_limit or 288)
        if args.steps < 1 or (step_limit is not None and args.steps > step_limit):
            raise ValueError(f"--steps must be positive and respect solver_step_limit={step_limit}")
        return asyncio.run(run(args, config))
    except ValueError as error:
        cli.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
