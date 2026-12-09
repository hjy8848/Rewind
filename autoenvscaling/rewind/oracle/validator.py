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


def split_records_path(task: HarborTask, settings: Settings) -> Path:
    """Shared per-task JSONL cache for lazy prefix/suffix split validation."""
    return Path(settings.work_dir) / "split-validation" / f"{task.task_id}-{task.digest()}.jsonl"


def record_split_result(
    parsed: ParsedTask,
    k: int,
    *,
    passed: bool,
    baseline: float | None,
) -> ParsedTask:
    """Record a single split validation outcome onto ``parsed`` in place."""
    if k <= 0 or k >= parsed.n_steps:
        raise ValueError(f"split index k={k} out of range for n_steps={parsed.n_steps}")
    checked = sorted(set(parsed.checked_k) | {0, k})
    starts = sorted((set(parsed.startable_k) | {k}) if passed else (set(parsed.startable_k) - {k}))
    scores = dict(parsed.prefix_empty_scores)
    if baseline is not None:
        scores[k] = baseline
    validated = ParsedTask.model_validate({
        **parsed.model_dump(),
        "startable_k": starts,
        "checked_k": checked,
        "sliceable": parsed.n_steps >= 3 and len(starts) > 1,
        "prefix_empty_scores": scores,
    })
    parsed.startable_k = validated.startable_k
    parsed.checked_k = validated.checked_k
    parsed.sliceable = validated.sliceable
    parsed.prefix_empty_scores = validated.prefix_empty_scores
    return parsed


async def validate_split_k(
    task: HarborTask,
    parsed: ParsedTask,
    k: int,
    settings: Settings,
    runner: TrialRunner,
    *,
    ledger: BudgetLedger,
    records: Path,
    strict: bool = True,
    timeout: int = 120,
    gate: asyncio.Semaphore | None = None,
    journal_lock: asyncio.Lock | None = None,
    completed: dict | None = None,
) -> tuple[bool, float | None]:
    """Validate a single split k in exact order:
    prefix -> measure baseline e_k (< empty_max_reward) -> new-session suffix -> score == 1.0.
    Results are cached in ``records`` so each split k is validated at most once.
    """
    records.parent.mkdir(parents=True, exist_ok=True)
    cache = completed if completed is not None else {
        row["check"]: row["value"]
        for row in load_jsonl_rows(records, allow_truncated_tail=True)
    }
    lock = journal_lock if journal_lock is not None else asyncio.Lock()

    async def save(name: str, value: object) -> None:
        async with lock:
            append_jsonl(records, {"check": name, "value": value}, fsync=True)
            cache[name] = value

    def account(count: int) -> None:
        ledger.record(BudgetEvent(timestamp=time.time(), exp_name=ledger.exp_name,
                                  phase="validate", rollouts=count))

    async def run_trial(spec: AgentSpec, label: str):
        if gate is None:
            with ledger.measure("validate"):
                return await runner.run(task.path, spec, label=label)
        async with gate:
            with ledger.measure("validate"):
                return await runner.run(task.path, spec, label=label)

    prefix, suffix = split_scripts(parsed, k)
    solution_dir = str(task.path / "solution")

    # Step 1: Run prefix 0..k-1 and measure empty baseline score e_k.
    prefix_label = f"prefix-{k}"
    prefix_key = f"isolated-{prefix_label}"
    if prefix_key not in cache:
        spec = AgentSpec(
            name="rewind-oracle-split",
            import_path="autoenvscaling.rewind.agents.oracle_split:OracleSplitAgent",
            kwargs={"mode": "prefix", "k": k, "prefix_b64": prefix,
                    "prefix_timeout_sec": timeout, "strict_anti_cheat_check": strict,
                    "solution_dir": solution_dir},
            timeout_sec=timeout + 10,
        )
        result = await run_trial(spec, f"rewind-{prefix_label}")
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
        baseline = (
            outcome.reward
            if (marker.is_file() and outcome.scored and outcome.reward is not None)
            else None
        )
        if baseline is None:
            await save(prefix_key, {"passed": False, "baseline": None, "trial": outcome.to_dict()})
            return False, None
        await save(prefix_key, {"passed": True, "baseline": baseline, "trial": outcome.to_dict()})

    prefix_row = cache[prefix_key]
    if prefix_row.get("baseline") is None:
        return False, None
    baseline = float(prefix_row["baseline"])
    if baseline >= settings.validation.empty_max_reward:
        return False, baseline

    # Step 2: New session running prefix + remaining suffix steps must score 1.0.
    suffix_label = f"suffix-{k}"
    suffix_key = f"isolated-{suffix_label}"
    if suffix_key not in cache:
        spec = AgentSpec(
            name="rewind-oracle-split",
            import_path="autoenvscaling.rewind.agents.oracle_split:OracleSplitAgent",
            kwargs={"mode": "suffix", "k": k, "prefix_b64": prefix,
                    "suffix_b64": suffix,
                    "prefix_timeout_sec": timeout, "strict_anti_cheat_check": strict,
                    "solution_dir": solution_dir},
            timeout_sec=2 * timeout + 10,
        )
        result = await run_trial(spec, f"rewind-{suffix_label}")
        account(len(result.outcomes))
        if not result.outcomes or result.outcomes[0].trial_dir is None:
            raise RuntimeError(f"{suffix_label} did not return a Harbor trial")
        outcome = result.outcomes[0]
        if (outcome.infra_error or outcome.failed_phase == "environment"
                or outcome.exception_type in _PROBE_ENVIRONMENT_ERRORS):
            raise RuntimeError(
                f"{suffix_label} environment failure ({outcome.exception_type or 'infra'})"
            )
        marker = outcome.trial_dir / "rewind" / "rewind-prefix-ok"
        accepted = marker.is_file() and outcome.scored and outcome.reward == 1.0
        await save(suffix_key, {"passed": accepted, "trial": outcome.to_dict()})
    return bool(cache[suffix_key]["passed"]), baseline


async def validate_task(task: HarborTask, settings: Settings, runner: TrialRunner, *,
                        ledger: BudgetLedger, records: Path, strict=True,
                        timeout=120, concurrency=1, lazy_splits: bool = True) -> ParsedTask | None:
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

    starts = [0]
    checked = [0]
    prefix_scores: dict[int, float] = {0: empty}
    if not lazy_splits and parsed.n_steps >= 3:
        keys = list(range(1, parsed.n_steps))
        # Finish already-started probes and persist their verdicts on a peer fault.
        results = await asyncio.gather(
            *(validate_split_k(
                task, parsed, k, settings, runner,
                ledger=ledger, records=records, strict=strict, timeout=timeout,
                gate=gate, journal_lock=journal_lock, completed=completed,
            ) for k in keys),
            return_exceptions=True,
        )
        for k, verdict in zip(keys, results, strict=True):
            if isinstance(verdict, BaseException):
                raise verdict
            accepted, baseline = verdict
            checked.append(k)
            if baseline is not None:
                prefix_scores[k] = baseline
            if accepted:
                starts.append(k)
    return ParsedTask.model_validate({**parsed.model_dump(), "startable_k": starts,
                                      "checked_k": checked,
                                      "sliceable": len(starts) > 1, "validated_3x": True,
                                      "empty_sol_score": empty,
                                      "prefix_empty_scores": prefix_scores})
