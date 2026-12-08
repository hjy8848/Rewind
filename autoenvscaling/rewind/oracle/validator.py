"""Shared admission and restartable checks of candidate oracle splits."""

import asyncio
import shutil
import tempfile
import time
from pathlib import Path

from autoenvscaling.config import Settings
from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.rewind.oracle.step_parser import parse_task, strip_step_markers
from autoenvscaling.rewind.runner import split_scripts
from autoenvscaling.rewind.runtime import append_jsonl, load_jsonl_rows
from autoenvscaling.rewind.schemas import BudgetEvent, ParsedTask
from autoenvscaling.tasks import HarborTask
from autoenvscaling.validation.admission import EXECUTION_CHECKS, has_infra_error, validate
from autoenvscaling.validation.harbor_runner import (
    BUILD_ERROR_TYPES,
    ENVIRONMENT_INFRA_ERROR_TYPES,
    AgentSpec,
    TrialRunner,
)

_PROBE_ENVIRONMENT_ERRORS = ENVIRONMENT_INFRA_ERROR_TYPES | BUILD_ERROR_TYPES | {
    "RewindEnvironmentError",
}


async def validate_task(task: HarborTask, settings: Settings, runner: TrialRunner, *,
                        ledger: BudgetLedger, records: Path, strict=True,
                        timeout=120, concurrency=1) -> ParsedTask | None:
    parsed = parse_task(task)
    relative_solution = Path("solution/solve.sh")
    source = (task.path / relative_solution).read_bytes()
    reassembled = (parsed.preamble + "".join(step.script for step in parsed.steps)).encode("utf-8")
    if reassembled != strip_step_markers(source.decode("utf-8")).encode("utf-8"):
        raise ValueError(f"{task.task_id}: parsed steps changed the reference script bytes")

    records.parent.mkdir(parents=True, exist_ok=True)
    completed = {
        row["check"]: row["value"]
        for row in load_jsonl_rows(records, allow_truncated_tail=True)
    }

    journal_lock = asyncio.Lock()
    gate = asyncio.Semaphore(concurrency)

    async def save(name, value):
        async with journal_lock:
            append_jsonl(records, {"check": name, "value": value}, fsync=True)
            completed[name] = value

    def account(count):
        ledger.record(BudgetEvent(timestamp=time.time(), exp_name=ledger.exp_name,
                                  phase="validate", rollouts=count))

    if "admission" not in completed:
        with ledger.measure("validate"):
            admission = await validate(task, settings, checks=EXECUTION_CHECKS, runner=runner)
        account(sum(check.data.get("reward") is not None for check in admission.checks))
        if has_infra_error(admission):
            raise RuntimeError("upstream admission encountered an infrastructure error")
        await save("admission", admission.to_dict())
    admission = completed["admission"]
    if not admission["passed"]:
        return None
    empty = next(check["data"]["reward"] for check in admission["checks"]
                 if check["name"] == "empty_solution")

    stability_check = "reassembled-stability"
    if stability_check not in completed:
        with tempfile.TemporaryDirectory(prefix="rewind-stability-") as directory:
            staged = Path(directory) / task.path.name
            shutil.copytree(task.path, staged)
            (staged / relative_solution).write_bytes(reassembled)
            with ledger.measure("validate"):
                result = await runner.run(staged, AgentSpec.reference(), n_attempts=3,
                                          label="rewind-stability")
        account(len(result.outcomes))
        if len(result.outcomes) != 3 or any(outcome.infra_error for outcome in result.outcomes):
            raise RuntimeError("oracle stability check did not complete three valid trials")
        await save(stability_check, result.rewards)
    if completed[stability_check] != [1.0, 1.0, 1.0]:
        return None

    async def probe(k):
        label = f"suffix-{k}"
        check_key = f"isolated-{label}"
        prefix, suffix = split_scripts(parsed, k)
        if check_key not in completed:
            spec = AgentSpec(
                name="rewind-oracle-split",
                import_path="autoenvscaling.rewind.agents.oracle_split:OracleSplitAgent",
                kwargs={"mode": "suffix", "k": k, "prefix_b64": prefix,
                        "suffix_b64": suffix,
                        "prefix_timeout_sec": timeout, "strict_anti_cheat_check": strict},
                timeout_sec=2 * timeout + 10,
            )
            async with gate:
                with ledger.measure("validate"):
                    result = await runner.run(task.path, spec, label=f"rewind-{label}")
            account(len(result.outcomes))
            if not result.outcomes or result.outcomes[0].trial_dir is None:
                raise RuntimeError(f"{label} did not return a Harbor trial")
            outcome = result.outcomes[0]
            if (outcome.infra_error or outcome.failed_phase == "environment"
                    or outcome.exception_type in _PROBE_ENVIRONMENT_ERRORS):
                raise RuntimeError(f"{label} environment failure ({outcome.exception_type or 'infra'})")
            marker = outcome.trial_dir / "rewind" / "rewind-prefix-ok"
            accepted = marker.is_file() and outcome.scored and outcome.reward == 1.0
            await save(check_key, {"passed": accepted, "trial": outcome.to_dict()})
        if not completed[check_key]["passed"]:
            return False, None

        # Measure baseline empty_score(T_k) after running only prefix 0..k-1 with no solver action.
        prefix_label = f"prefix-{k}"
        prefix_key = f"isolated-{prefix_label}"
        if prefix_key not in completed:
            spec = AgentSpec(
                name="rewind-oracle-split",
                import_path="autoenvscaling.rewind.agents.oracle_split:OracleSplitAgent",
                kwargs={"mode": "prefix", "k": k, "prefix_b64": prefix,
                        "prefix_timeout_sec": timeout, "strict_anti_cheat_check": strict},
                timeout_sec=timeout + 10,
            )
            async with gate:
                with ledger.measure("validate"):
                    result = await runner.run(task.path, spec, label=f"rewind-{prefix_label}")
            account(len(result.outcomes))
            if not result.outcomes or result.outcomes[0].trial_dir is None:
                raise RuntimeError(f"{prefix_label} did not return a Harbor trial")
            outcome = result.outcomes[0]
            if (outcome.infra_error or outcome.failed_phase == "environment"
                    or outcome.exception_type in _PROBE_ENVIRONMENT_ERRORS):
                raise RuntimeError(
                    f"{prefix_label} environment failure ({outcome.exception_type or 'infra'})"
                )
            marker = outcome.trial_dir / "rewind" / "rewind-prefix-ok"
            baseline = outcome.reward if (marker.is_file() and outcome.scored and outcome.reward is not None) else None
            if baseline is None:
                raise RuntimeError(f"{prefix_label} did not produce a valid baseline score")
            await save(prefix_key, {"baseline": baseline, "trial": outcome.to_dict()})
        baseline = float(completed[prefix_key]["baseline"])
        return baseline < settings.validation.empty_max_reward, baseline

    starts = [0]
    prefix_scores: dict[int, float] = {0: empty}
    if parsed.n_steps >= 3:
        keys = range(1, parsed.n_steps)
        # Finish already-started probes and persist their verdicts on a peer fault.
        results = await asyncio.gather(*(probe(k) for k in keys), return_exceptions=True)
        for k, verdict in zip(keys, results, strict=True):
            if isinstance(verdict, BaseException):
                raise verdict
            accepted, baseline = verdict
            if baseline is not None:
                prefix_scores[k] = baseline
            if accepted:
                starts.append(k)
    return ParsedTask.model_validate({**parsed.model_dump(), "startable_k": starts,
                                      "sliceable": len(starts) > 1, "validated_3x": True,
                                      "empty_sol_score": empty,
                                      "prefix_empty_scores": prefix_scores})
