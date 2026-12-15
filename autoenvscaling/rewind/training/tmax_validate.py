"""Validate an authored TMax pilot using Terminal REWIND's shared Oracle checks."""

import argparse
import asyncio
from pathlib import Path
from time import monotonic

from autoenvscaling.config import Settings
from autoenvscaling.rewind.evaluation.heldout_runner import load_holdout
from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.rewind.oracle.validator import validate_task
from autoenvscaling.rewind.runner import BoundedRunner, DOCKER_ENVIRONMENT
from autoenvscaling.rewind.runtime import append_jsonl
from autoenvscaling.tasks import HarborTask
from autoenvscaling.trajectories.export import write_jsonl_atomic
from autoenvscaling.validation.harbor_runner import HarborRunner


async def run(args):
    heldout, digest = load_holdout(args.holdout) if args.holdout else (set(), None)
    settings = Settings(work_dir=args.out)
    settings.sandbox.backend = settings.sandbox.harbor_env = "docker"
    args.out.mkdir(parents=True, exist_ok=True)
    ledger = BudgetLedger(args.out / "budget.jsonl", "tmax-validation", 0, gpus=0)
    runner = BoundedRunner(HarborRunner(
        args.out / "jobs", env_type="docker", max_concurrent=args.slots,
        environment_import_path=DOCKER_ENVIRONMENT,
    ), args.slots)

    async def validate(path):
        task = HarborTask(path.resolve())
        if path.name in heldout or task.task_id in heldout or task.digest() in heldout:
            return None
        try:
            started = monotonic()
            parsed = await validate_task(task, settings, runner, ledger=ledger,
                                         records=args.out / "validation" / f"{task.digest()}.jsonl",
                                         concurrency=args.slots, lazy_splits=False)
            accepted = parsed is not None and parsed.sliceable
            append_jsonl(args.out / "tasks.jsonl", {
                "task": path.name, "accepted": accepted, "wall_s": monotonic() - started,
                "n_steps": parsed.n_steps if parsed else None,
                "startable_k": parsed.startable_k if parsed else [],
            }, fsync=True)
            return parsed.model_dump() if accepted else None
        except (RuntimeError, ValueError, OSError) as error:
            append_jsonl(args.out / "errors.jsonl", {"task": path.name, "error": str(error)}, fsync=True)
            return None

    rows = [row for row in await asyncio.gather(*(validate(path) for path in args.tasks)) if row]
    if rows:
        write_jsonl_atomic(args.out / "validated.jsonl", rows)
        if digest:
            write_jsonl_atomic(args.out / "prepared.jsonl", [
                {"kind": "rewind-training-manifest", "holdout_sha256": digest}, *rows,
            ])
    print(f"Passed shared validation and has a legal rewind start: {len(rows)}/{len(args.tasks)}")
    return int(not rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tasks", nargs="+", type=Path, required=True)
    cli.add_argument("--holdout", type=Path, help="Also export the training manifest against this frozen holdout")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--slots", type=int, required=True)
    args = cli.parse_args()
    if args.slots < 1:
        cli.error("--slots must be positive")
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
