"""Reuse upstream k=0 calibration and probe validated starts for hard tasks."""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from statistics import fmean, pvariance
from time import time

from autoenvscaling.calibration import band
from autoenvscaling.calibration.solver import SolverEndpoint, run_solver
from autoenvscaling.config import Settings
from autoenvscaling.results import CalibrationReport
from autoenvscaling.rewind.ledger import BudgetLedger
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
        self.ledger.record(BudgetEvent(
            timestamp=time(), exp_name=self.ledger.exp_name, phase=self.phase, rollouts=n_attempts,
            api_prompt_tokens=prompt_tokens, api_completion_tokens=completion_tokens,
            api_cost_usd=cost,
        ))
        return result


async def calibrate(task: HarborTask, parsed: ParsedTask, solver: SolverEndpoint, settings: Settings,
                    *, mode: CalibrationMode, runner: TrialRunner, ledger: BudgetLedger,
                    offline=False, strict=False, base_max_turns=None) -> CalibrationResult:
    counted = AccountedRunner(runner, ledger)
    original = await calibrate_at_zero(task, solver, settings, mode=mode,
                                      runner=RewindRunner(counted, offline=offline))
    probes = [CalibrationProbe(k=0, n_rollouts=len(original.rewards), rewards=original.rewards,
                               mean_reward=original.mean, variance=original.std**2)]

    def result(k=None, reason=None):
        return CalibrationResult(task_id=parsed.task_id, mode=mode, admitted=k is not None,
                                 k_star=k, p0_mean=original.mean, probes=probes,
                                 total_cal_rollouts=counted.rollouts, reject_reason=reason)

    rules = settings.calibration
    if original.passed:
        return result(0)
    if original.mean > rules.band_high:
        return result(reason="too_easy")
    if original.mean >= rules.band_low:
        return result(reason="zero_variance")
    if mode == "filter_only" or (mode == "rewind" and not parsed.sliceable):
        return result(reason="unrecoverable")

    starts = parsed.startable_k[1:] if mode == "rewind" else list(range(1, parsed.n_steps))
    grid = coarse_grid(starts, parsed.n_steps)
    samples: dict[int, list[float]] = {}

    async def probe(k, total):
        rewards = samples.setdefault(k, [])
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
        rewards.extend(attempt.reward for attempt in attempts if attempt.reward is not None)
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

    estimates = {k: (await probe(k, 4)).mean_reward for k in grid}
    upper = next((k for k in grid if estimates[k] >= rules.band_low), None)
    if upper is None:
        return result(reason="unrecoverable")
    lower = max((k for k in grid if k < upper), default=0)
    candidate = None
    for k in starts:
        if lower < k < upper:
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
            return result(candidate)
        return result(reason="zero_variance")
    return result(reason="unrecoverable")
