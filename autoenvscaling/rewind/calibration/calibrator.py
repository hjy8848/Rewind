"""Reuse upstream k=0 calibration and probe validated starts for hard tasks."""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import replace
from pathlib import Path
from statistics import fmean, pvariance
from time import time

from autoenvscaling.calibration import band
from autoenvscaling.calibration.solver import SolverEndpoint, run_solver
from autoenvscaling.config import Settings
from autoenvscaling.results import CalibrationReport
from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.rewind.oracle.validator import record_split_result, validate_split_k
from autoenvscaling.rewind.runner import RewindRunner, split_scripts
from autoenvscaling.rewind.schemas import (
    BudgetEvent,
    CalibrationMode,
    CalibrationProbe,
    CalibrationResult,
    ParsedTask,
    progress_score,
)
from autoenvscaling.rewind.training.prompt_builder import text_hint
from autoenvscaling.tasks import HarborTask
from autoenvscaling.trajectories.schema import SolverTrajectory, Turn
from autoenvscaling.validation.harbor_runner import TrialRunner

logger = logging.getLogger(__name__)


async def calibrate_at_zero(task: HarborTask, solver: SolverEndpoint, settings: Settings, *,
                            mode: CalibrationMode, runner: TrialRunner | None = None
                            ) -> CalibrationReport:
    if mode in ("rewind", "text_hint"):
        settings = replace(settings, calibration=replace(
            settings.calibration, hint_probe_below_band=False
        ))
    return await band.calibrate(task, solver, settings, runner=runner)


def coarse_grid(starts: list[int], n_steps: int) -> list[int]:
    if len(starts) <= 4:
        return starts
    grid = {min(starts, key=lambda k: abs(k - n_steps * fraction))
            for fraction in (0.25, 0.5, 0.75)}
    return sorted(grid | {starts[-1]})


async def draw_scored(draw, n: int):
    """Draw n solver attempts and top up unscored attempts once."""
    attempts = await draw(n)
    missing = n - sum(attempt.reward is not None for attempt in attempts)
    if missing > 0:
        logger.warning("%d of %d solver attempts produced no reward; retrying them once",
                       missing, n)
        attempts = [*attempts, *(await draw(missing))]
    return attempts


class AccountedRunner:
    def __init__(self, runner: TrialRunner, ledger: BudgetLedger, *, phase="calibrate"):
        self.runner, self.ledger = runner, ledger
        self.phase = phase
        self.rollouts = 0
        self.api_cost_usd = 0.0

    async def run(self, task_dir, agent, *, n_attempts=1, **kwargs):
        with self.ledger.measure(self.phase):
            result = await self.runner.run(task_dir, agent, n_attempts=n_attempts, **kwargs)
        self.rollouts += n_attempts
        prompt_tokens, completion_tokens, cost = 0, 0, 0.0
        for outcome in result.outcomes:
            if outcome.trial_dir is None:
                continue
            log = outcome.trial_dir / "agent" / "pi.txt"
            if not log.is_file():
                continue
            with log.open(encoding="utf-8", errors="replace") as stream:
                for line in stream:
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        logger.debug("Skipping malformed JSON line in %s", log)
                        continue
                    if not isinstance(event, dict) or event.get("type") != "message_end":
                        continue
                    usage = (event.get("message") or {}).get("usage") or {}
                    prompt_tokens += sum(usage.get(name) or 0 for name in (
                        "input", "cacheRead", "cacheWrite",
                    ))
                    completion_tokens += usage.get("output") or 0
                    cost += (usage.get("cost") or {}).get("total") or 0.0
        self.api_cost_usd += cost
        self.ledger.record(BudgetEvent(
            timestamp=time(), exp_name=self.ledger.exp_name, phase=self.phase, rollouts=n_attempts,
            api_prompt_tokens=prompt_tokens, api_completion_tokens=completion_tokens,
            api_cost_usd=cost,
        ))
        return result


def _load_scored_trajectories(path: Path, limit: int) -> list[SolverTrajectory]:
    if not path.is_file():
        return []
    trajectories: list[SolverTrajectory] = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("reward") is None:
                continue
            row = dict(row)
            row["turns"] = [Turn(**turn) for turn in row.get("turns", [])]
            trajectories.append(SolverTrajectory(**row))
            if len(trajectories) >= limit:
                break
    return trajectories


async def calibrate(
    task: HarborTask,
    parsed: ParsedTask,
    solver: SolverEndpoint,
    settings: Settings,
    *,
    mode: CalibrationMode,
    runner: TrialRunner,
    ledger: BudgetLedger,
    offline: bool = False,
    strict: bool = False,
    base_max_turns: int | None = None,
    split_records: Path | None = None,
    split_validator: Callable[[int], Awaitable[tuple[bool, float | None]]] | None = None,
    captured_trajectories: list[SolverTrajectory] | None = None,
    policy_version: int | None = None,
) -> CalibrationResult:
    counted = AccountedRunner(runner, ledger)
    original = await calibrate_at_zero(task, solver, settings, mode=mode,
                                      runner=RewindRunner(counted, offline=offline))
    probes = [CalibrationProbe(k=0, n_rollouts=len(original.rewards), rewards=original.rewards,
                               mean_reward=original.mean, variance=original.std**2)]

    def result(k=None, reason=None):
        return CalibrationResult(task_id=parsed.task_id, mode=mode, admitted=k is not None,
                                 k_star=k, p0_mean=original.mean, probes=probes,
                                 total_cal_rollouts=counted.rollouts, reject_reason=reason,
                                 policy_version=policy_version, would_b1_admit=original.passed,
                                 api_cost_usd=counted.api_cost_usd)

    rules = settings.calibration
    if original.passed:
        if captured_trajectories is not None:
            cal_file = band.calibration_dir(task, settings) / "trajectories.jsonl"
            captured_trajectories.extend(_load_scored_trajectories(cal_file, len(original.rewards)))
        return result(0)
    if original.mean > rules.band_high:
        return result(reason="too_easy")
    if original.mean >= rules.band_low:
        return result(reason="zero_variance")
    if mode == "filter_only":
        return result(reason="unrecoverable")

    use_lazy = mode == "rewind" and (split_validator is not None or split_records is not None)
    if mode == "rewind":
        if parsed.n_steps < 3:
            return result(reason="unrecoverable")
        if not use_lazy and not parsed.sliceable:
            return result(reason="unrecoverable")
        candidates = (
            [k for k in range(1, parsed.n_steps)
             if k in parsed.startable_k or k not in parsed.checked_k]
            if use_lazy
            else list(parsed.startable_k[1:])
        )
    else:
        candidates = list(range(1, parsed.n_steps))
    if not candidates:
        return result(reason="unrecoverable")

    async def ensure_valid_split(k: int) -> bool:
        if not use_lazy:
            return True
        if k in parsed.checked_k:
            return k in parsed.startable_k
        if split_validator is not None:
            passed, baseline = await split_validator(k)
        else:
            assert split_records is not None
            passed, baseline = await validate_split_k(
                task, parsed, k, settings, runner,
                ledger=ledger, records=split_records, strict=strict,
            )
        record_split_result(parsed, k, passed=passed, baseline=baseline)
        return passed

    grid = coarse_grid(candidates, parsed.n_steps)
    samples: dict[int, list[float]] = {}
    attempts_by_k: dict[int, list[SolverTrajectory]] = {}

    async def probe(k, total):
        rewards = samples.setdefault(k, [])
        stored = attempts_by_k.setdefault(k, [])
        hints = None
        endpoint = solver
        prefix = ""
        if mode == "rewind":
            prefix, _ = split_scripts(parsed, k)
        else:
            if base_max_turns is None or base_max_turns <= 0:
                raise ValueError("text_hint requires a positive base_max_turns")
            hints, endpoint = text_hint(parsed, k, solver, base_max_turns=base_max_turns)
            logger.info("text_hint task=%s k=%d agent_timeout_sec=%.3f", parsed.task_id, k,
                        endpoint.timeout_sec)
        trial_runner = RewindRunner(counted, offline=offline, prefix_b64=prefix, strict=strict)

        async def draw(n):
            return await run_solver(task, endpoint, n=n, harbor_env=settings.sandbox.harbor_env,
                                    runner=trial_runner, hints=hints)

        attempts = await draw_scored(draw, total - len(rewards))
        scored_attempts = [attempt for attempt in attempts if attempt.reward is not None]
        stored.extend(scored_attempts)
        rewards.extend(attempt.reward for attempt in scored_attempts)
        if len(rewards) < total:
            raise band.SolverUnavailableError(f"k={k} did not produce {total} valid rewards")
        # For physical REWIND prefixes (k > 0), score progress above baseline e_k so
        # tests already satisfied by the prefix cannot create a false sweet spot.
        baseline = parsed.baseline_score(k) if mode == "rewind" else 0.0
        scored = [progress_score(r, baseline) for r in rewards]
        record = CalibrationProbe(k=k, n_rollouts=len(rewards), rewards=list(rewards),
                                  mean_reward=fmean(scored), variance=pvariance(scored))
        probes[:] = [prior for prior in probes if prior.k != k] + [record]
        return record

    # Probe coarse grid in ascending k order; stop moving right on the first qualified point.
    estimates: dict[int, float] = {}
    upper: int | None = None
    lower = 0
    for k in grid:
        if not await ensure_valid_split(k):
            continue
        rec = await probe(k, 4)
        estimates[k] = rec.mean_reward
        if rec.mean_reward >= rules.band_low:
            upper = k
            break
        lower = k
    if upper is None:
        return result(reason="unrecoverable")
    candidate = None
    for k in candidates:
        if lower < k < upper:
            if not await ensure_valid_split(k):
                continue
            mean = (await probe(k, 4)).mean_reward
            if rules.band_low <= mean <= rules.band_high:
                candidate = k
                break
    if candidate is None and estimates[upper] <= rules.band_high:
        candidate = upper
    if candidate is None:
        return result(reason="unrecoverable")
    confirmed = await probe(candidate, 8)
    if rules.band_low <= confirmed.mean_reward <= rules.band_high:
        if confirmed.variance**0.5 >= rules.min_reward_std:
            if captured_trajectories is not None:
                captured_trajectories.extend(attempts_by_k[candidate][:8])
            return result(candidate)
        return result(reason="zero_variance")
    return result(reason="unrecoverable")
