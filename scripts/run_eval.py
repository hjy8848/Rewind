"""Evaluate a served checkpoint on TB 2.1 or a frozen REWIND holdout."""

import argparse
import asyncio
import json
from pathlib import Path

from autoenvscaling.evals.endpoint import EndpointSpec
from autoenvscaling.evals.terminal_bench import EvalSettings
from autoenvscaling.rewind.evaluation.heldout_runner import evaluate_heldout
from autoenvscaling.rewind.evaluation.tb21_runner import (
    DEFAULT_BASE,
    evaluate,
    read_harness_config,
    write_checkpoint_report,
)
from autoenvscaling.rewind.ledger import BudgetLedger


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs-dir", type=Path, required=True)
    parser.add_argument("--completed-job", type=Path, action="append", default=[])
    parser.add_argument("--repeats", type=int, choices=(1, 5), default=1)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--harbor-env", default="modal")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--heldout-dataset", type=Path)
    parser.add_argument("--holdout", type=Path)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--ledger-exp-name", required=True)
    args = parser.parse_args(argv)
    if bool(args.heldout_dataset) != bool(args.holdout):
        parser.error("holdout evaluation needs --heldout-dataset and --holdout together")
    if not args.ledger.is_file():
        parser.error("--ledger must point to the completed checkpoint's budget ledger")
    settings = EvalSettings(endpoint=EndpointSpec(args.model), jobs_dir=args.jobs_dir,
                            harbor_env=args.harbor_env, n_concurrent=args.concurrency)
    ledger = BudgetLedger(args.ledger, args.ledger_exp_name, 0,
                          gpus=read_harness_config(args.base)["gpus"])
    hours = ledger.totals().gpu_seconds / 3600
    kwargs = {"repeats": args.repeats, "seed": args.seed,
              "completed_jobs": tuple(args.completed_job), "ledger": ledger,
              "base_config": args.base}
    if args.heldout_dataset:
        report = asyncio.run(evaluate_heldout(settings, dataset=args.heldout_dataset,
                                              holdout=args.holdout, **kwargs))
    else:
        report = asyncio.run(evaluate(settings, **kwargs))
    write_checkpoint_report(args.out, report, condition=args.condition, checkpoint=args.checkpoint,
                            gpu_hours_total=hours)
    print(json.dumps({key: report[key] for key in ("benchmark", "complete_task_mean", "mean_ci95",
                                                    "ci_complete_tasks", "n_tasks_incomplete")}))
    return int(report["n_tasks_incomplete"] != 0 or not report["ci_complete_tasks"])


if __name__ == "__main__":
    raise SystemExit(main())
