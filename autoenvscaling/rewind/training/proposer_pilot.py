"""Run a controlled N-episode B1 proposer pilot (solver tool OFF vs ON) and report metrics."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import tomllib
from pathlib import Path
from random import Random
from statistics import fmean, median, quantiles

from autoenvscaling.calibration.solver import SolverEndpoint
from autoenvscaling.config import Settings
from autoenvscaling.pipeline import ProposerSpec, plan_assignments
from autoenvscaling.rewind.evaluation.heldout_runner import (
    configure_heldout_contamination,
    load_holdout,
)
from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.rewind.runner import (
    DOCKER_ENVIRONMENT,
    BoundedRunner,
    DockerPublicNetworkRunner,
    offline_harbor,
)
from autoenvscaling.rewind.training.generation import (
    ProposerStreamlineConfig,
    generation_factory,
)
from autoenvscaling.rewind.training.rollout_fn import RewindPool, RolloutBridge
from autoenvscaling.rewind.training.staircase_pool import StaircaseConfig, StaircaseTaskPool
from autoenvscaling.rewind.training.train import (
    install_week1_parent_feedback,
    overlay,
    prepared_tasks,
)
from autoenvscaling.tasks import HarborTask
from autoenvscaling.trajectories.schema import ProposerTrajectory
from autoenvscaling.validation.harbor_runner import HarborRunner


def summarize_pilot_trajectories(
    trajectories: list[ProposerTrajectory],
    *,
    timeout_s: float,
    ledger: BudgetLedger | None = None,
    solver_tool_stats: list[dict] | None = None,
) -> dict:
    """Compute neutral pilot statistics: admission rate, wall-time distribution, API cost, timeout rate."""
    # Group by chain (assignment_id + sample) so each episode chain counts once.
    chains: dict[str, list[ProposerTrajectory]] = {}
    for traj in trajectories:
        chain_key = traj.trajectory_id.rsplit("-r", 1)[0] if "-r" in traj.trajectory_id else traj.trajectory_id
        chains.setdefault(chain_key, []).append(traj)

    total_episodes = len(chains)
    admitted = 0
    timeouts = 0
    wall_times: list[float] = []
    api_costs: list[float] = []
    prompt_tokens = 0
    completion_tokens = 0

    for items in chains.values():
        chain_wall = sum(float(t.wall_time_s or 0.0) for t in items)
        wall_times.append(chain_wall)
        chain_cost = sum(float((t.usage or {}).get("cost_usd") or 0.0) for t in items)
        api_costs.append(chain_cost)
        prompt_tokens += sum(int((t.usage or {}).get("prompt_tokens") or (t.usage or {}).get("input_tokens") or 0) for t in items)
        completion_tokens += sum(int((t.usage or {}).get("completion_tokens") or (t.usage or {}).get("output_tokens") or 0) for t in items)
        if any(
            (t.validation or {}).get("passed") and (t.calibration or {}).get("passed")
            for t in items
        ):
            admitted += 1
        if any(
            "timeout" in str((t.usage or {}).get("error") or "").lower()
            or (t.wall_time_s is not None and t.wall_time_s >= timeout_s)
            for t in items
        ):
            timeouts += 1

    sorted_times = sorted(wall_times)
    if len(sorted_times) >= 4:
        q = quantiles(sorted_times, n=4, method="inclusive")
        p25, p75 = q[0], q[2]
        p90 = quantiles(sorted_times, n=10, method="inclusive")[8]
    elif sorted_times:
        p25 = sorted_times[0]
        p75 = sorted_times[-1]
        p90 = sorted_times[-1]
    else:
        p25 = p75 = p90 = None

    tool_calls = sum(int(s.get("calls") or 0) for s in (solver_tool_stats or []))
    tool_rollouts = sum(int(s.get("rollouts") or 0) for s in (solver_tool_stats or []))
    tool_wall_s = sum(float(s.get("wall_time_s") or 0.0) for s in (solver_tool_stats or []))
    totals = ledger.totals() if ledger is not None else None

    return {
        "n_episodes": total_episodes,
        "admitted": admitted,
        "admission_rate": (admitted / total_episodes) if total_episodes else 0.0,
        "timeouts": timeouts,
        "timeout_rate": (timeouts / total_episodes) if total_episodes else 0.0,
        "wall_time_s": {
            "min": sorted_times[0] if sorted_times else None,
            "p25": p25,
            "median": median(sorted_times) if sorted_times else None,
            "p75": p75,
            "p90": p90,
            "max": sorted_times[-1] if sorted_times else None,
            "mean": fmean(sorted_times) if sorted_times else None,
            "all": wall_times,
        },
        "api_cost_usd": {
            "total": sum(api_costs),
            "mean_per_episode": fmean(api_costs) if api_costs else 0.0,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        },
        "solver_tool": {
            "calls": tool_calls,
            "rollouts": tool_rollouts,
            "wall_time_s": tool_wall_s,
            "gpu_seconds_recorded": (tool_wall_s * ledger.gpus) if ledger is not None else 0.0,
        },
        "ledger_totals": {
            "gpu_hours": (totals.gpu_seconds / 3600.0) if totals is not None else 0.0,
            "rollouts": totals.rollouts if totals is not None else 0,
            "api_cost_usd": totals.api_cost_usd if totals is not None else 0.0,
        },
    }


async def run_pilot(args) -> dict:
    base = tomllib.loads(args.base.read_text(encoding="utf-8"))
    override = tomllib.loads(args.config.read_text(encoding="utf-8"))
    config = overlay(base, override)
    proposer_cfg = ProposerStreamlineConfig.from_dict(config.get("proposer"))

    settings = Settings(work_dir=args.out)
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

    args.out.mkdir(parents=True, exist_ok=True)
    held_out, _ = load_holdout(args.holdout)
    if args.holdout_dataset is not None:
        configure_heldout_contamination(
            settings,
            holdout=args.holdout,
            dataset_dirs=[args.holdout_dataset],
            dest_dir=args.out / "contamination" / "frozen-holdout",
        )

    tasks = prepared_tasks(args.prepared_tasks, args.holdout)
    pool = RewindPool(args.out / "pool", capacity=max(len(tasks) + args.episodes, 64))
    pool.held_out = set(held_out)
    for parsed in tasks:
        pool.admit(HarborTask(Path(parsed.task_dir)), source="seed", copy=False)
    has_week1_parents = install_week1_parent_feedback(args.prepared_tasks, pool)

    gpus = int(config.get("gpus") or args.gpus)
    budget_hours = float(config.get("budget", {}).get("gpu_hours_total") or 100.0)
    ledger = BudgetLedger(args.out / "budget_ledger.jsonl", args.out.name, budget_hours, gpus=gpus)
    concurrency = int(config.get("concurrency", {}).get("trials") or args.concurrency)
    offline = settings.sandbox.harbor_env == "singularity"
    backend = (
        offline_harbor(args.out / "jobs", concurrency)
        if offline
        else DockerPublicNetworkRunner(
            HarborRunner(args.out / "jobs", env_type=settings.sandbox.harbor_env,
                         max_concurrent=concurrency, environment_import_path=DOCKER_ENVIRONMENT)
        )
    )
    runner = BoundedRunner(backend, concurrency)

    bridge = RolloutBridge(
        pool,
        StaircaseTaskPool(StaircaseConfig()),
        mode="filter_only",
        settings=settings,
        runner=runner,
        ledger=ledger,
        rng=Random(args.seed),
        step=lambda: 0,
        journal=args.out / "rollout_groups.jsonl",
        base_max_turns=int(config.get("harness", {}).get("base_max_turns", 40)),
        neutral=bool(config.get("harness", {}).get("use_neutral_prompt", False)),
        condition=args.config.stem,
    )

    solver = SolverEndpoint.from_env()
    proposer_model = args.proposer_model or config.get("models", {}).get("proposer_model")
    if not proposer_model:
        raise ValueError("specify --proposer-model or models.proposer_model in config")
    proposer = ProposerSpec(harness=args.proposer_harness, model=proposer_model)

    factory = generation_factory(
        settings=settings,
        bridge=bridge,
        runner=runner,
        out=args.out,
        neutral=bridge.neutral,
        base_turns=bridge.base_max_turns,
        held_out=held_out,
        concurrency=concurrency,
        proposer_cfg=proposer_cfg,
    )
    pipeline = factory(proposer, solver)
    assignments = plan_assignments(
        pool, [], args.episodes, round_id="pilot-000001", rng=Random(args.seed),
        solver_feedback=has_week1_parents,
    )
    result = await pipeline.run_round(assignments, episodes_per_assignment=1, round_id="pilot-000001", step=0)
    summary = summarize_pilot_trajectories(
        result.trajectories,
        timeout_s=proposer_cfg.timeout_s,
        ledger=ledger,
        solver_tool_stats=[t.usage["solver_tool"] for t in result.trajectories
                           if "solver_tool" in t.usage],
    )
    summary["config"] = args.config.stem
    summary["disable_solver_tool"] = proposer_cfg.disable_solver_tool
    summary["persist_state"] = proposer_cfg.persist_state
    (args.out / "pilot_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv=None) -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", required=True, type=Path)
    cli.add_argument("--base", type=Path, default=Path("cmd/rewind/base.toml"))
    cli.add_argument("--prepared-tasks", required=True, type=Path)
    cli.add_argument("--holdout", required=True, type=Path)
    cli.add_argument("--holdout-dataset", type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--episodes", type=int, default=10)
    cli.add_argument("--concurrency", type=int, default=2)
    cli.add_argument("--gpus", type=int, default=1)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--proposer-model", type=str)
    cli.add_argument("--proposer-harness", type=str, default="pi")
    args = cli.parse_args(argv)
    summary = asyncio.run(run_pilot(args))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
