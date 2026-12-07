"""Run a prepared REWIND training pool through upstream SelfPlayLoop and Miles."""

import argparse
import asyncio
import json
import tomllib
from dataclasses import replace
from pathlib import Path
from random import Random

from autoenvscaling.calibration.solver import SolverEndpoint
from autoenvscaling.config import Settings
from autoenvscaling.rewind.calibration.calibrator import calibrate
from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.rewind.runner import offline_harbor
from autoenvscaling.rewind.schemas import CalibrationResult, ParsedTask, StaircaseState
from autoenvscaling.rewind.training.b2_sft_collector import collect_sft
from autoenvscaling.rewind.training.generation import generation_factory, restore_generated
from autoenvscaling.rewind.training.prompt_builder import (
    configure_solver,
    load_chat,
    prompt_hash,
    shared_proposer_prompt,
)
from autoenvscaling.rewind.training.rollout_fn import RewindPool, RolloutBridge
from autoenvscaling.rewind.training.staircase_pool import StaircaseConfig, StaircaseTaskPool
from autoenvscaling.sandbox.docker_backend import run_command
from autoenvscaling.selfplay.loop import FRONTIER, STATIC, LoopConfig, SelfPlayLoop
from autoenvscaling.selfplay.schedule import REVIEW
from autoenvscaling.selfplay.trainer import FixedEndpointTrainer
from autoenvscaling.tasks import HarborTask
from autoenvscaling.training.miles.bridge import MilesBridgeTrainer
from autoenvscaling.training.miles.launcher import latest_checkpoint
from autoenvscaling.validation.harbor_runner import HarborRunner

CONDITIONS = {"exp_b1_filter": "b1", "exp_b2_sft_rl": "b2", "exp_b3_text_hint": "b3",
              "exp_rewind": "rewind"}


def overlay(base: dict, update: dict) -> dict:
    result = dict(base)
    for key, value in update.items():
        prior = result.get(key)
        result[key] = overlay(prior, value) if isinstance(prior, dict) and isinstance(value, dict) else value
    return result


def prepared_tasks(path: Path) -> list[ParsedTask]:
    tasks = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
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


class BudgetedLoop(SelfPlayLoop):
    def __init__(self, *args, ledger, **kwargs):
        self.ledger = ledger
        super().__init__(*args, **kwargs)

    def log(self, event, **data):
        super().log(event, **data)
        if event in {"solver_update", "solver_step_empty", "proposer_update"} and self.ledger.should_stop():
            self.config.total_solver_steps = self.state.solver_steps

    async def refresh(self, endpoint, step, events):
        if self.ledger.should_stop():
            return []
        if self.config.mode == STATIC:
            events = tuple(event for event in events if event == REVIEW)
        return await super().refresh(endpoint, step, events)


async def run(args, config):
    mode = config["calibrator"]["mode"]
    settings = Settings(work_dir=args.out)
    settings.sandbox.backend = config["sandbox"]["backend"]
    settings.sandbox.harbor_env = config["sandbox"]["harbor_env"]
    offline = settings.sandbox.harbor_env == "singularity"
    if offline and (not Path("/proc/net/dev").exists() or {
        line.partition(":")[0].strip() for line in Path("/proc/net/dev").read_text().splitlines()[2:]
    } != {"lo"}):
        raise ValueError("Singularity training must run inside the isolated Harbor worker")
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = prepared_tasks(args.prepared_tasks)
    base_turns = config.get("harness", {}).get("base_max_turns", 40)
    neutral = config.get("harness", {}).get("use_neutral_prompt", False)
    tools = json.loads(args.solver_tools.read_text(encoding="utf-8"))
    chat = load_chat(args.solver_prompt, tools, neutral=neutral)
    proposer = shared_proposer_prompt(args.proposer_prompt.read_text(encoding="utf-8"))
    budget = config["budget"].get("gpu_hours_total")
    if budget is None or budget <= 0:
        raise ValueError("configure a positive budget.gpu_hours_total")
    ledger = BudgetLedger(args.out / "budget_ledger.jsonl", args.out.name, budget)
    commit = await run_command(["git", "rev-parse", "HEAD"], timeout=10)
    if commit.returncode:
        raise ValueError("training needs a Git checkout for provenance")
    condition = CONDITIONS.get(args.config.stem, args.config.stem)
    meta = {"condition": condition, "configuration": config,
            "git_commit": commit.stdout.decode().strip(),
            "solver_prompt_sha256": prompt_hash(chat.system_prompt),
            "proposer_prompt_sha256": prompt_hash(proposer), "backend": settings.sandbox.harbor_env}
    meta_path = args.out / "run_meta.json"
    if meta_path.exists() and json.loads(meta_path.read_bytes()) != meta:
        raise ValueError("run configuration changed; select a fresh output directory")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    concurrency = config.get("concurrency", {}).get("trials", 8)
    runner = (offline_harbor(args.out / "jobs", concurrency) if offline else HarborRunner(
        args.out / "jobs", env_type=settings.sandbox.harbor_env, max_concurrent=concurrency
    ))
    if args.collect_sft:
        teacher = configure_solver(SolverEndpoint.from_env(), neutral=neutral)
        count = await collect_sft([HarborTask(Path(task.task_dir)) for task in tasks], teacher,
                                  runner=runner, settings=settings, ledger=ledger, out=args.out,
                                  chat=chat, attempts_per_task=args.teacher_attempts)
        print(f"B2 SFT rows: {count}")
        return int(count == 0)
    if config.get("sft_collect", {}).get("enabled"):
        if not args.sft_checkpoint or latest_checkpoint(args.sft_checkpoint) is None:
            raise ValueError("B2 RL requires --sft-checkpoint pointing to a completed Miles SFT run")
        (args.out / "sft_warm_start.json").write_text(
            json.dumps({"checkpoint_dir": str(args.sft_checkpoint.resolve())}) + "\n", encoding="utf-8",
        )
    if args.dry_run_steps is not None:
        trainer = FixedEndpointTrainer(SolverEndpoint.from_env(), out_dir=args.out / "batches")
    else:
        if not args.bridge_dir:
            raise ValueError("live RL requires --bridge-dir for a configured Miles worker")
        trainer = MilesBridgeTrainer(args.bridge_dir, public_base_url=args.public_base_url)
    state_path = args.out / "rollout_groups.jsonl"
    proposer_model = config.get("models", {}).get("proposer_model", "")
    mode_config = FRONTIER if proposer_model else STATIC
    pool = RewindPool.load(args.out / "pool", capacity=config.get("pool_capacity", len(tasks)))
    loop = BudgetedLoop(settings, LoopConfig(
        mode=mode_config, train_proposer=False, total_solver_steps=args.dry_run_steps or args.steps,
        proposer_model=proposer_model,
        max_concurrent_solver_envs=concurrency, solver_chat=chat, seed=config["seed"],
    ), pool=pool, trainer=trainer, run_dir=args.out, ledger=ledger)
    loop.schedule = replace(loop.schedule, refresh_pool=True)
    if isinstance(trainer, FixedEndpointTrainer):
        trainer.next_index = loop.state.solver_steps
    endpoint = configure_solver((await trainer.acquire()).endpoint, neutral=neutral)
    bridge = RolloutBridge(pool, StaircaseTaskPool(StaircaseConfig(**config.get("staircase", {}))),
                           mode=mode, settings=settings, runner=runner, ledger=ledger,
                           rng=Random(config["seed"] + loop.state.solver_steps),
                           step=lambda: loop.state.solver_steps + 1, journal=state_path,
                           base_max_turns=base_turns, binary=config.get("reward_mode") == "binary",
                           neutral=neutral, condition=condition)
    if state_path.is_file():
        for line in state_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            pool.staircase[row["task_id"]] = StaircaseState.model_validate(row["state"])
    restore_generated(args.out / "generated_tasks.jsonl", bridge)
    if proposer_model:
        loop.pipeline_factory = generation_factory(settings=settings, bridge=bridge, runner=runner,
                                                   out=args.out, neutral=neutral, base_turns=base_turns)
    results = args.out / "calibration.jsonl"
    previous = {}
    if results.is_file():
        for line in results.read_text(encoding="utf-8").splitlines():
            recorded = CalibrationResult.model_validate_json(line)
            previous[recorded.task_id] = recorded
    for parsed in tasks:
        if ledger.should_stop():
            break
        task = HarborTask(Path(parsed.task_dir))
        result = previous.get(parsed.task_id)
        if result is None:
            result = await calibrate(task, parsed, endpoint, settings, mode=mode, runner=runner,
                                     ledger=ledger, offline=offline, strict=True,
                                     base_max_turns=base_turns)
            with results.open("a", encoding="utf-8") as stream:
                stream.write(result.to_json() + "\n")
        if result.admitted:
            entry = pool.admit(task, source="rewind", copy=False, calibration=result.model_dump())
            bridge.add_task(entry.task_id, parsed, result)
    pool.save()
    loop.rollout_fn = bridge.rollout_fn
    loop.review_fn = bridge.review_fn
    if ledger.should_stop():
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
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--solver-prompt", required=True, type=Path)
    cli.add_argument("--proposer-prompt", required=True, type=Path)
    cli.add_argument("--solver-tools", required=True, type=Path)
    cli.add_argument("--dry-run-steps", type=int)
    cli.add_argument("--steps", type=int, default=288)
    cli.add_argument("--bridge-dir", type=Path, help="Miles bridge directory for the configured worker")
    cli.add_argument("--public-base-url")
    cli.add_argument("--collect-sft", action="store_true")
    cli.add_argument("--teacher-attempts", type=int, default=4)
    cli.add_argument("--sft-checkpoint", type=Path, help="completed Miles SFT run to use for B2")
    args = cli.parse_args(argv)
    if args.dry_run_steps is not None and args.dry_run_steps < 1:
        cli.error("dry-run-steps must be positive")
    try:
        config = overlay(tomllib.loads(args.base.read_text(encoding="utf-8")),
                         tomllib.loads(args.config.read_text(encoding="utf-8")))
        if args.ablation:
            overrides = tomllib.loads(args.ablation.read_text(encoding="utf-8"))
            if overrides.get("harness", {}).get("invert_neutral_prompt"):
                overrides = {"harness": {"use_neutral_prompt": not config.get("harness", {}).get(
                    "use_neutral_prompt", False
                )}}
            config = overlay(config, overrides)
        return asyncio.run(run(args, config))
    except ValueError as error:
        cli.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
