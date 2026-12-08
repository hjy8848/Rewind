"""Bind REWIND's sampling and review policy to the upstream self-play loop."""

from dataclasses import replace
from pathlib import Path

from autoenvscaling.calibration.solver import run_solver
from autoenvscaling.pool import ACTIVE, Pool
from autoenvscaling.rewind.calibration.calibrator import AccountedRunner
from autoenvscaling.rewind.runner import RewindRunner, split_scripts
from autoenvscaling.rewind.runtime import append_jsonl
from autoenvscaling.rewind.schemas import (
    CalibrationResult,
    ParsedTask,
    StaircaseState,
    progress_score,
)
from autoenvscaling.rewind.training.prompt_builder import configure_solver, text_hint
from autoenvscaling.rewind.training.staircase_pool import StaircaseTaskPool
from autoenvscaling.tasks import HarborTask


class RewindPool(Pool):
    def __init__(self, root, capacity=256):
        super().__init__(root, capacity)
        self.staircase: dict[str, StaircaseState] = {}
        self.protected_review: set[str] = set()
        self.weighted = True
        self.execution_paths: dict[str, Path] = {}

    def task(self, entry):
        if entry.task_id in self.execution_paths:
            return HarborTask(self.execution_paths[entry.task_id])
        return super().task(entry)

    def sample(self, n, rng, exclude=()):
        if not self.weighted or not self.staircase:
            return super().sample(n, rng, exclude)
        excluded = set(exclude)
        active = sorted((entry for entry in self.active() if entry.task_id not in excluded),
                        key=lambda entry: entry.task_id)
        selected = []
        while active and len(selected) < n:
            weights = [self.staircase[e.task_id].sampling_weight if e.task_id in self.staircase
                       else 1.0 for e in active]
            if not any(weights):
                break
            index = rng.choices(range(len(active)), weights=weights)[0]
            selected.append(active.pop(index))
        return selected

    def apply_review(self, reports, step, *, require_variance=True):
        bypass = self.protected_review.intersection(reports)
        self.protected_review.clear()
        for task_id in sorted(bypass):
            entry = self.entries[task_id]
            report = reports[task_id]
            entry.reviews.append({"step": step, "mean": report.mean, "std": report.std,
                                  "verdict": report.verdict, "rewards": list(report.rewards)})
        outcome = super().apply_review({k: v for k, v in reports.items() if k not in bypass}, step,
                                      require_variance=require_variance)
        outcome.kept.extend(sorted(task_id for task_id in bypass
                                   if self.entries[task_id].status == ACTIVE))
        return outcome


class RolloutBridge:
    def __init__(self, pool: RewindPool, staircase: StaircaseTaskPool, *, mode, settings,
                 runner, ledger, rng, step, journal: Path, base_max_turns: int, binary=False,
                 neutral=False, condition=None):
        self.pool, self.staircase, self.mode = pool, staircase, mode
        self.pool.weighted = mode != "filter_only"
        self.settings, self.runner, self.ledger = settings, runner, ledger
        self.rng, self.step, self.journal = rng, step, journal
        self.base_max_turns, self.binary = base_max_turns, binary
        self.neutral = neutral
        self.condition = condition or mode
        self.tasks: dict[str, ParsedTask] = {}

    def add_task(self, entry_id: str, parsed: ParsedTask, result: CalibrationResult, *,
                 execution_path: Path | None = None):
        if not result.admitted:
            return
        starts = (list(range(max(1, parsed.n_steps))) if self.mode == "text_hint"
                  else parsed.startable_k if self.mode == "rewind" else [0])
        self.tasks[entry_id] = parsed
        if execution_path is not None:
            self.pool.execution_paths[entry_id] = execution_path
        self.pool.staircase.setdefault(entry_id, StaircaseState(
            task_id=entry_id, n_steps=parsed.n_steps, startable_k=starts,
            k_star=result.k_star, initial_k_star=result.k_star,
        ))

    def _record(self, state, *, phase, k, primary, rewards, effective_timeout,
                baseline=0.0, progress_rewards=None):
        row = {"condition": self.condition, "phase": phase, "step": self.step(), "task_id": state.task_id,
               "n_steps": state.n_steps, "k": k, "k_star": state.k_star,
               "is_primary_k": primary, "valid_group": len(set(rewards)) > 1,
               "effective_timeout_sec": effective_timeout, "rewards": rewards,
               "baseline_score": baseline,
               "progress_rewards": progress_rewards if progress_rewards is not None else rewards,
               "state": state.model_dump()}
        append_jsonl(self.journal, row)

    def _progress_rewards(self, task_id: str, k: int, rewards: list[float]) -> tuple[float, list[float]]:
        if self.mode != "rewind" or k == 0 or task_id not in self.tasks:
            return 0.0, rewards
        baseline = self.tasks[task_id].baseline_score(k)
        return baseline, [progress_score(r, baseline) for r in rewards]

    async def _draw(self, entry, task, n, endpoint, k, *, phase):
        if self.runner is None:
            raise RuntimeError("a trial runner is required")
        endpoint = configure_solver(endpoint, neutral=self.neutral)
        hints, prefix = None, ""
        if k and self.mode == "rewind":
            prefix, _ = split_scripts(self.tasks[entry.task_id], k)
        elif k and self.mode == "text_hint":
            hints, endpoint = text_hint(self.tasks[entry.task_id], k, endpoint,
                                        base_max_turns=self.base_max_turns)
        runner = RewindRunner(AccountedRunner(self.runner, self.ledger, phase=phase),
                              offline=self.settings.sandbox.harbor_env == "singularity",
                              prefix_b64=prefix, strict=True)
        attempts = await run_solver(task, endpoint, n=n, harbor_env=self.settings.sandbox.harbor_env,
                                    hints=hints, runner=runner)
        if self.binary:
            attempts = [replace(t, reward=float(t.tests_total > 0 and t.tests_passed == t.tests_total))
                        if t.reward is not None else t for t in attempts]
        return [replace(trial, task_id=entry.task_id) for trial in attempts], endpoint.timeout_sec

    async def rollout_fn(self, entry, task, n, endpoint):
        state = self.pool.staircase[entry.task_id]
        k, primary = (0, True) if self.mode == "filter_only" else self.staircase.sample_rollout_k(
            state, self.rng
        )
        attempts, timeout = await self._draw(entry, task, n, endpoint, k, phase="train")
        rewards = [trial.reward for trial in attempts if trial.reward is not None]
        baseline, prog_rewards = self._progress_rewards(entry.task_id, k, rewards)
        if prog_rewards and self.mode != "filter_only":
            self.staircase.update_after_group(state, self.step(), k, primary, prog_rewards)
        self._record(state, phase="train", k=k, primary=primary, rewards=rewards,
                     effective_timeout=timeout, baseline=baseline, progress_rewards=prog_rewards)
        return attempts

    async def review_fn(self, entry, task, endpoint):
        state = self.pool.staircase[entry.task_id]
        original_k = state.k_star
        rules = self.settings.calibration
        attempts, timeout = await self._draw(entry, task, rules.initial_rollouts, endpoint, original_k,
                                             phase="calibrate")
        rewards = [trial.reward for trial in attempts if trial.reward is not None]
        baseline, prog_rewards = self._progress_rewards(entry.task_id, original_k, rewards)
        if prog_rewards and self.mode != "filter_only":
            mean = sum(prog_rewards) / len(prog_rewards)
            if ((mean > rules.band_high and original_k > 0)
                    or (mean < rules.band_low and self.staircase.next_startable(state, original_k)
                        is not None)):
                self.pool.protected_review.add(entry.task_id)
            self.staircase.update_after_group(state, self.step(), original_k, True, prog_rewards)
        self._record(state, phase="review", k=original_k, primary=True, rewards=rewards,
                     effective_timeout=timeout, baseline=baseline, progress_rewards=prog_rewards)
        return attempts
