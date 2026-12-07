"""Use the same proposer and shared admission pipeline for all REWIND conditions."""

import json
import os
import shutil
from pathlib import Path
from time import time

from autoenvscaling.pipeline import GenerationPipeline, reviewer_spec
from autoenvscaling.proposer.episode import EpisodeRunner
from autoenvscaling.results import CalibrationReport, CheckResult, ValidationReport
from autoenvscaling.rewind.calibration.calibrator import calibrate
from autoenvscaling.rewind.oracle.validator import validate_task
from autoenvscaling.rewind.schemas import BudgetEvent
from autoenvscaling.rewind.training.prompt_builder import configure_solver, shared_proposer_prompt
from autoenvscaling.sandbox.apptainer_tasks import prepare_task
from autoenvscaling.tasks import HarborTask
from autoenvscaling.validation.admission import validate


class SharedEpisodeRunner(EpisodeRunner):
    async def _read_skills(self, sandbox):
        skills = dict(await super()._read_skills(sandbox))
        skills["create-task"] = shared_proposer_prompt(skills.get("create-task", ""))
        return list(skills.items())


def generation_factory(*, settings, bridge, runner, out, neutral, base_turns, held_out, concurrency):
    def factory(proposer, endpoint):
        endpoint = configure_solver(endpoint, neutral=neutral)
        reviewer = reviewer_spec(settings, proposer)
        staged = {}

        async def episode(assignment, **kwargs):
            with bridge.ledger.measure("propose"):
                trajectory = await SharedEpisodeRunner(kwargs.pop("settings")).run(assignment, **kwargs)
            usage = trajectory.usage
            bridge.ledger.record(BudgetEvent(
                timestamp=time(), exp_name=bridge.ledger.exp_name, phase="propose", rollouts=1,
                api_prompt_tokens=usage.get("prompt_tokens") or usage.get("input_tokens") or 0,
                api_completion_tokens=usage.get("completion_tokens") or usage.get("output_tokens") or 0,
                api_cost_usd=float(usage.get("cost_usd") or 0),
            ))
            return trajectory

        async def shared_validation(original, settings):
            if original.task_id in held_out:
                return ValidationReport(original.task_id, [
                    CheckResult("rewind_heldout", False, "Task ID belongs to the frozen evaluation set")
                ])
            key = original.digest()
            work = out / "generated-validation" / key
            work.mkdir(parents=True, exist_ok=True)
            task = original
            if settings.sandbox.harbor_env == "singularity":
                path = work / original.task_id
                if not (work / "prepared").exists():
                    shutil.copytree(original.path, path, dirs_exist_ok=True)
                    builds = work / f"images-{os.urandom(5).hex()}"
                    builds.mkdir()
                    with bridge.ledger.measure("validate"):
                        await prepare_task(path, builds, json.loads(os.environ["AES_APPTAINER_TASK_BASES"]))
                    (work / "prepared").touch()
                task = HarborTask(path)
            parsed = await validate_task(task, settings, runner, ledger=bridge.ledger,
                                         records=work / "validation.jsonl", concurrency=concurrency)
            if parsed is None:
                return ValidationReport(original.task_id, [
                    CheckResult("rewind_shared_validation", False, "Oracle admission or stability failed")
                ])
            with bridge.ledger.measure("validate"):
                report = await validate(task, settings, checks=("contamination", "rubric"),
                                        reviewer=reviewer)
            if report.passed:
                staged[key] = task, parsed
            return report

        async def admission(original, solver, settings):
            key = original.digest()
            task, parsed = staged[key]
            result = await calibrate(task, parsed, endpoint, settings, mode=bridge.mode,
                                     runner=runner, ledger=bridge.ledger, strict=True,
                                     offline=settings.sandbox.harbor_env == "singularity",
                                     base_max_turns=base_turns)
            if result.admitted:
                bridge.add_task(key, parsed, result, execution_path=task.path)
                path = out / "generated_tasks.jsonl"
                with path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"entry_id": key, "task": parsed.model_dump(),
                                             "calibration": result.model_dump()}) + "\n")
            ratings = next((probe.rewards for probe in result.probes if probe.k == result.k_star),
                           result.probes[0].rewards)
            rules = settings.calibration
            if not result.admitted and CalibrationReport(original.task_id, ratings, rules.band_low,
                                                         rules.band_high, rules.min_reward_std).passed:
                raise RuntimeError("admission result does not match calibration rewards")
            return CalibrationReport(original.task_id, ratings, rules.band_low, rules.band_high,
                                     rules.min_reward_std)

        return GenerationPipeline(settings, proposer=proposer, solver=endpoint, out_dir=out / "rounds",
                                  pool=bridge.pool, episode_fn=episode, validate_fn=shared_validation,
                                  calibrate_fn=admission)

    return factory


def restore_generated(path: Path, bridge):
    if not path.is_file():
        return
    from autoenvscaling.rewind.schemas import CalibrationResult, ParsedTask

    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        parsed = ParsedTask.model_validate(row["task"])
        bridge.add_task(row["entry_id"], parsed,
                        CalibrationResult.model_validate(row["calibration"]),
                        execution_path=Path(parsed.task_dir))
