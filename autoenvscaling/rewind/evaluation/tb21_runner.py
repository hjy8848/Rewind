"""Run Terminal-Bench 2.1 from k=0 and bootstrap over benchmark tasks."""

import argparse
import json
import tomllib
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from random import Random
from statistics import fmean, quantiles
from time import time

from autoenvscaling.evals import terminal_bench
from autoenvscaling.evals.pi_agent import PiAgent
from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.rewind.schemas import BudgetEvent
from autoenvscaling.rewind.training.prompt_builder import NEUTRAL_PROMPT

DEFAULT_BASE = Path(__file__).resolve().parents[3] / "cmd" / "rewind" / "base.toml"


def read_harness_config(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


class NeutralPiAgent(PiAgent):
    def argv(self, instruction: str) -> list[str]:
        argv = super().argv(instruction)
        return [*argv[:-1], "--append-system-prompt", NEUTRAL_PROMPT, argv[-1]]


async def _run_neutral_eval(settings):
    from harbor.job import Job

    config = terminal_bench.build_job_config(settings)
    config.agents = [terminal_bench.agent_config(
        settings, import_path="autoenvscaling.rewind.evaluation.tb21_runner:NeutralPiAgent",
    )]
    job = await Job.create(config)
    directory = Path(job.job_dir)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {**terminal_bench.manifest(settings), "use_neutral_prompt": True}
    (directory / "aes_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    await job.run()
    return directory


def task_bootstrap_ci(task_means: list[float], *, seed=0, samples=2000):
    if not task_means:
        return None
    if samples < 2:
        raise ValueError("at least two bootstrap samples are required")
    rng = Random(seed)
    means = [fmean(rng.choices(task_means, k=len(task_means))) for _ in range(samples)]
    cuts = quantiles(means, n=40, method="inclusive")
    return [cuts[0], cuts[-1]]


def paired_bootstrap_ci(
    rewind_scores: Mapping[str, float],
    b1_scores: Mapping[str, float],
    *,
    seed: int = 0,
    samples: int = 10000,
) -> dict:
    """Paired bootstrap 95% CI (default 10,000 resamples) for REWIND - B1 on shared tasks."""
    if samples < 2:
        raise ValueError("at least two bootstrap samples are required")
    common = sorted(set(rewind_scores) & set(b1_scores))
    if not common:
        return {
            "n_paired": 0,
            "rewind_mean": None,
            "b1_mean": None,
            "diff_mean": None,
            "ci95": None,
            "samples": samples,
            "seed": seed,
            "task_ids": [],
        }
    rw_vals = [float(rewind_scores[tid]) for tid in common]
    b1_vals = [float(b1_scores[tid]) for tid in common]
    diffs = [r - b for r, b in zip(rw_vals, b1_vals, strict=True)]
    rng = Random(seed)
    boot_means = [fmean(rng.choices(diffs, k=len(diffs))) for _ in range(samples)]
    cuts = quantiles(boot_means, n=40, method="inclusive")
    return {
        "n_paired": len(common),
        "rewind_mean": fmean(rw_vals),
        "b1_mean": fmean(b1_vals),
        "diff_mean": fmean(diffs),
        "ci95": [cuts[0], cuts[-1]],
        "samples": samples,
        "seed": seed,
        "task_ids": common,
    }


def compare_reports(
    rewind_report: dict,
    b1_report: dict,
    *,
    seed: int = 0,
    samples: int = 10000,
) -> dict:
    """Compare REWIND vs B1 evaluation reports via task-paired bootstrap 95% CI."""
    rw_tasks = {t["task_id"]: t for t in rewind_report.get("tasks", []) if t.get("mean") is not None}
    b1_tasks = {t["task_id"]: t for t in b1_report.get("tasks", []) if t.get("mean") is not None}
    overall = paired_bootstrap_ci(
        {tid: t["mean"] for tid, t in rw_tasks.items()},
        {tid: t["mean"] for tid, t in b1_tasks.items()},
        seed=seed,
        samples=samples,
    )
    grouped: dict[str, dict] = {}
    tags = {
        tid: rw_tasks[tid].get("slice_tag") or b1_tasks[tid].get("slice_tag")
        for tid in overall["task_ids"]
    }
    if any(tags.values()):
        for tag in ("sliceable", "non_sliceable"):
            sub_ids = [tid for tid, t in tags.items() if t == tag]
            grouped[tag] = paired_bootstrap_ci(
                {tid: rw_tasks[tid]["mean"] for tid in sub_ids},
                {tid: b1_tasks[tid]["mean"] for tid in sub_ids},
                seed=seed,
                samples=samples,
            )
    return {"overall": overall, "grouped": grouped}


async def evaluate(settings: terminal_bench.EvalSettings, *, repeats=1, seed=0,
                   completed_jobs: tuple[Path, ...] = (), ledger: BudgetLedger | None = None,
                   base_config: Path = DEFAULT_BASE):
    if repeats not in (1, 5):
        raise ValueError("use one repeat for intermediate checkpoints or five for final checkpoints")
    jobs = list(completed_jobs)
    use_neutral = read_harness_config(base_config).get("harness", {}).get("use_neutral_prompt", False)
    for path in jobs:
        manifest = path / "aes_manifest.json"
        if not manifest.is_file() or json.loads(manifest.read_bytes()).get(
            "use_neutral_prompt", False
        ) != use_neutral:
            raise ValueError(f"completed evaluation {path} used a different or unrecorded harness")
    if not jobs:
        run_job = _run_neutral_eval if use_neutral else terminal_bench.run_eval
        with ledger.measure("eval") if ledger else nullcontext():
            job_dir = await run_job(replace(settings, benchmark="tb2.1", k=repeats))
        jobs.append(job_dir)
    report = terminal_bench.report(jobs, repeats, benchmark=settings.benchmark)
    scores = [task["mean"] for task in report["tasks"] if len(task["rewards"]) == repeats]
    report["k_used"] = 0
    report["use_neutral_prompt"] = use_neutral
    report["complete_task_mean"] = fmean(scores) if scores else None
    report["mean_ci95"] = task_bootstrap_ci(scores, seed=seed)
    report["ci_complete_tasks"] = len(scores)
    if ledger is not None and not completed_jobs:
        ledger.record(BudgetEvent(timestamp=time(), exp_name=ledger.exp_name, phase="eval",
                                  rollouts=report["n_attempts_scored"]+report["n_infra_errors"]
                                  + report["n_verifier_broken"]))
    return report


def write_checkpoint_report(path: Path, report: dict, *, condition: str, checkpoint: str,
                            gpu_hours_total: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({**report, "condition": condition, "checkpoint": checkpoint,
                                 "gpu_hours": gpu_hours_total}) + "\n")


def main(argv=None) -> int:
    cli = argparse.ArgumentParser(description="Paired bootstrap comparison of REWIND vs B1 reports")
    cli.add_argument("--compare-rewind", required=True, type=Path)
    cli.add_argument("--compare-b1", required=True, type=Path)
    cli.add_argument("--samples", type=int, default=10000)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args(argv)
    rewind_report = json.loads(args.compare_rewind.read_text(encoding="utf-8"))
    b1_report = json.loads(args.compare_b1.read_text(encoding="utf-8"))
    summary = compare_reports(rewind_report, b1_report, seed=args.seed, samples=args.samples)
    rendered = json.dumps(summary, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
