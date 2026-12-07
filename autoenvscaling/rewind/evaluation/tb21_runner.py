"""Run Terminal-Bench 2.1 from k=0 and bootstrap over benchmark tasks."""

import json
from dataclasses import replace
from pathlib import Path
from random import Random
from statistics import fmean, quantiles
from time import time

from autoenvscaling.evals import terminal_bench
from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.rewind.schemas import BudgetEvent


def task_bootstrap_ci(task_means: list[float], *, seed=0, samples=2000):
    if not task_means:
        return None
    if samples < 2:
        raise ValueError("at least two bootstrap samples are required")
    rng = Random(seed)
    means = [fmean(rng.choices(task_means, k=len(task_means))) for _ in range(samples)]
    cuts = quantiles(means, n=40, method="inclusive")
    return [cuts[0], cuts[-1]]


async def evaluate(settings: terminal_bench.EvalSettings, *, repeats=1, seed=0,
                   completed_jobs: tuple[Path, ...] = (), ledger: BudgetLedger | None = None):
    if repeats not in (1, 5):
        raise ValueError("use one repeat for intermediate checkpoints or five for final checkpoints")
    jobs = list(completed_jobs)
    if not jobs:
        job_dir = await terminal_bench.run_eval(replace(settings, benchmark="tb2.1", k=repeats))
        jobs.append(job_dir)
    report = terminal_bench.report(jobs, repeats, benchmark=settings.benchmark)
    scores = [task["mean"] for task in report["tasks"] if len(task["rewards"]) == repeats]
    report["k_used"] = 0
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
