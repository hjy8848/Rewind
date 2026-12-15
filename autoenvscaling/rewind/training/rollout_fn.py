"""Bind REWIND's sampling and review policy to the upstream self-play loop."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path

from autoenvscaling.calibration.solver import run_solver
from autoenvscaling.pool import ACTIVE, Pool
from autoenvscaling.rewind.calibration.calibrator import AccountedRunner
from autoenvscaling.rewind.oracle.validator import (
    record_split_result,
    split_records_path,
    validate_split_k,
)
from autoenvscaling.rewind.runner import RewindRunner, split_scripts
from autoenvscaling.rewind.runtime import append_jsonl, load_jsonl_rows
from autoenvscaling.rewind.schemas import (
    CalibrationResult,
    ParsedTask,
    StaircaseState,
    progress_score,
)
from autoenvscaling.rewind.training.prompt_builder import configure_solver, text_hint
from autoenvscaling.rewind.training.staircase_pool import StaircaseTaskPool
from autoenvscaling.tasks import HarborTask
from autoenvscaling.trajectories.export import scored_solver_reward
from autoenvscaling.trajectories.schema import SolverTrajectory


class RewindPool(Pool):
    def __init__(self, root, capacity=256):
        super().__init__(root, capacity)
        self.staircase: dict[str, StaircaseState] = {}
        self.protected_review: set[str] = set()
        self.review_progress: dict[str, list[float]] = {}
        self.weighted = True
        self.execution_paths: dict[str, Path] = {}
        self.held_out: set[str] = set()
        self.bottleneck = None
        self._priority_slots = ContextVar("priority_slots", default=None)
        self._variance_groups = ContextVar("variance_groups", default=None)

    def admit(self, task, *args, **kwargs):
        if task.task_id in self.held_out:
            raise ValueError(f"held-out task {task.task_id} cannot enter the training pool")
        trajectory = kwargs.get("trajectory")
        manager = self.bottleneck
        if (manager is None or trajectory is None
                or trajectory.assignment.direction != "bottleneck"):
            return super().admit(task, *args, **kwargs)
        active = self.active()
        exercises = sum(entry.assignment_id in manager.records for entry in active)
        if exercises >= manager.cfg.extra_capacity or self.open_slots:
            return super().admit(task, *args, **kwargs)
        # Give this exercise one slot for the upstream admission; ordinary admissions
        # and reserve promotions still use the original capacity.
        capacity = self.capacity
        self.capacity = len(active) + 1
        try:
            return super().admit(task, *args, **kwargs)
        finally:
            self.capacity = capacity

    def active(self):
        entries = super().active()
        if not self.held_out:
            return entries
        return [
            entry for entry in entries
            if entry.task_id not in self.held_out and Path(entry.task_dir).name not in self.held_out
        ]

    def task(self, entry):
        if entry.task_id in self.execution_paths:
            return HarborTask(self.execution_paths[entry.task_id])
        return super().task(entry)

    @contextmanager
    def sampling(self, priority_slots: int, *, count_rollout_variance: bool = False):
        """Share the priority quota across all waves of one solver batch."""
        slots_token = self._priority_slots.set(priority_slots)
        groups = [] if count_rollout_variance else None
        groups_token = self._variance_groups.set(groups)
        try:
            yield groups
        finally:
            self._priority_slots.reset(slots_token)
            self._variance_groups.reset(groups_token)

    def sample(self, n, rng, exclude=()):
        if not self.weighted or not self.staircase:
            return super().sample(n, rng, exclude)
        excluded = set(exclude)
        active = sorted((entry for entry in self.active() if entry.task_id not in excluded),
                        key=lambda entry: entry.task_id)
        selected = []
        manager = self.bottleneck
        if manager is not None and manager.enabled:
            quota = self._priority_slots.get()
            slots = manager.cfg.priority_slots_per_batch if quota is None else quota
            if (limit := min(n, slots)) > 0:
                available = {entry.task_id for entry in active}
                selected = [self.entries[task] for task in manager.priority_tasks(available, limit)]
                active = [entry for entry in active if entry.task_id in available]
                if quota is not None:
                    self._priority_slots.set(quota - len(selected))
        while active and len(selected) < n:
            weights = [self.staircase[e.task_id].sampling_weight if e.task_id in self.staircase
                       else 1.0 for e in active]
            if not any(weights):
                break
            index = rng.choices(range(len(active)), weights=weights)[0]
            selected.append(active.pop(index))
        return selected

    def record_rollouts(self, task_id, trajectories, step, *, count_exposure=True):
        super().record_rollouts(task_id, trajectories, step, count_exposure=count_exposure)
        # Solver draws are archived before RL grouping; pool reviews do not count exposure.
        groups = self._variance_groups.get()
        if count_exposure and groups is not None:
            rewards = {scored_solver_reward(trial) for trial in trajectories}
            rewards.discard(None)
            if len(rewards) > 1:
                groups.append(task_id)

    def apply_review(self, reports, step, *, require_variance=True):
        reports = {
            task_id: replace(report, rewards=self.review_progress[task_id])
            if task_id in self.review_progress else report
            for task_id, report in reports.items()
        }
        self.review_progress.clear()
        anchors = {task_id for task_id, state in self.staircase.items() if state.mastered_zero}
        bypass = (self.protected_review | anchors).intersection(reports)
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
        if self.bottleneck is not None:
            self.bottleneck.check_training_waits(step)
        return outcome


class RolloutBridge:
    def __init__(self, pool: RewindPool, staircase: StaircaseTaskPool, *, mode, settings,
                 runner, ledger, rng, step, journal: Path, base_max_turns: int, binary=False,
                 neutral=False, condition=None, split_validator=None, policy_version=None,
                 bottleneck=None, online_calibration=False):
        self.pool, self.staircase, self.mode = pool, staircase, mode
        self.pool.weighted = mode != "filter_only"
        self.settings, self.runner, self.ledger = settings, runner, ledger
        self.rng, self.step, self.journal = rng, step, journal
        self.policy_version = policy_version or step
        self.base_max_turns, self.binary = base_max_turns, binary
        self.neutral = neutral
        self.condition = condition or mode
        self.split_validator = split_validator
        self.bottleneck = bottleneck if bottleneck is not None and bottleneck.enabled else None
        self.online_calibration = online_calibration
        self.tasks: dict[str, ParsedTask] = {}
        self.cached_first_groups: dict[str, tuple[int, list[SolverTrajectory]]] = {}

    def add_task(self, entry_id: str, parsed: ParsedTask, result: CalibrationResult | None = None, *,
                 execution_path: Path | None = None,
                 initial_group: list[SolverTrajectory] | None = None,
                 depth: int = 0, parent_bottleneck_id: str | None = None):
        if result is not None and not result.admitted:
            return
        if self.mode == "rewind" and len(parsed.checked_k) < parsed.n_steps:
            task = HarborTask(execution_path or Path(parsed.task_dir))
            self._restore_splits(task, parsed)
        if (result is None and self.mode == "rewind" and parsed.n_steps >= 3
                and len(parsed.checked_k) < parsed.n_steps):
            raise ValueError(f"Online calibration requires validated Oracle splits for {entry_id}")
        self.tasks[entry_id] = parsed
        if execution_path is not None:
            self.pool.execution_paths[entry_id] = execution_path
        state = self.pool.staircase.get(entry_id)
        if state is None:
            starts = (list(range(max(1, parsed.n_steps))) if self.mode == "text_hint"
                      else list(parsed.startable_k) if self.mode == "rewind" else [0])
            k_star = result.k_star if result else 0
            state = self.pool.staircase[entry_id] = StaircaseState(
                task_id=entry_id, n_steps=parsed.n_steps, startable_k=starts,
                k_star=k_star, initial_k_star=k_star, online_pending=result is None,
                depth=depth, parent_bottleneck_id=parent_bottleneck_id,
            )
        if initial_group and result is not None and not state.history and result.policy_version is not None:
            self.cached_first_groups[entry_id] = result.policy_version, list(initial_group)

    def _restore_splits(self, task: HarborTask, parsed: ParsedTask) -> None:
        records = {row["check"]: row["value"] for row in load_jsonl_rows(
            split_records_path(task, self.settings), allow_truncated_tail=True,
        )}
        for k in range(1, parsed.n_steps):
            if k in parsed.checked_k:
                continue
            prefix = records.get(f"isolated-prefix-{k}")
            if prefix is None:
                continue
            baseline = prefix["baseline"]
            suffix = records.get(f"isolated-suffix-{k}")
            if suffix is not None or baseline is None or baseline >= self.settings.validation.empty_max_reward:
                record_split_result(parsed, k, passed=suffix is not None and suffix["passed"],
                                    baseline=baseline)

    def _record(self, state, *, phase, k, primary, rewards, effective_timeout,
                baseline=0.0, progress_rewards=None, reused_calibration=False,
                calibration_version_delta=None, online_verdict=None):
        row = {"condition": self.condition, "phase": phase, "step": self.step(), "task_id": state.task_id,
               "n_steps": state.n_steps, "k": k, "k_star": state.k_star,
               "is_primary_k": primary, "valid_group": len(set(rewards)) > 1,
               "effective_timeout_sec": effective_timeout, "rewards": rewards,
               "baseline_score": baseline,
               "progress_rewards": progress_rewards if progress_rewards is not None else rewards,
               "reused_calibration": reused_calibration,
               "policy_version": self.policy_version(),
               "calibration_version_delta": calibration_version_delta,
               "state": state.model_dump()}
        row.update(bottleneck_id=state.bottleneck_id, depth=state.depth)
        if online_verdict is not None:
            rules = self.settings.calibration
            row.update(online_verdict=online_verdict, k0_mean=state.online_k0_mean,
                       would_b1_admit=rules.band_low <= state.online_k0_mean <= rules.band_high)
        if self.bottleneck is not None:
            row["bottleneck_event_number"] = self.bottleneck.event_number
        append_jsonl(self.journal, row, fsync=self.bottleneck is not None or online_verdict is not None)
        if online_verdict is not None:
            entry = self.pool.entries[state.task_id]
            if entry.trajectory_id is not None:
                append_jsonl(self.journal.with_name("generated_task_audit.jsonl"), {
                    "trajectory_id": entry.trajectory_id, "step": self.step(),
                    "online_pending": False, "online_verdict": online_verdict,
                    "k0_mean": state.online_k0_mean, "would_b1_admit": row["would_b1_admit"],
                    "k_star": state.k_star, "retired": state.online_reject_reason is not None,
                }, fsync=True)

    def _settle_online_group(self, entry, state, k, primary, rewards, progress, attempts):
        easier = [start for start in state.startable_k if start > k]
        rules = self.settings.calibration
        if state.online_pending:
            state.online_pending = False
            mean = state.online_k0_mean = sum(rewards) / len(rewards)
            if mean > rules.band_high:
                verdict = "too_easy"
            elif mean >= rules.band_low:
                if self.mode != "filter_only":
                    self._update_staircase(state, k, primary, progress, attempts)
                return "in_band"
            elif self.mode == "filter_only":
                verdict = "too_hard"
            elif easier:
                state.online_search_groups = 0
                state.k_star = state.initial_k_star = easier[len(easier) // 2]
                return "searching_k"
            else:
                verdict = "unrecoverable"
        elif max(rewards) >= 1.0:
            state.online_search_groups = None
            self._update_staircase(state, k, primary, progress, attempts)
            return "start_found"
        else:
            state.online_search_groups += 1
            if easier and state.online_search_groups < 4:
                state.k_star = state.initial_k_star = easier[len(easier) // 2]
                return "searching_k"
            verdict = "unrecoverable"
        state.online_search_groups = None
        state.online_reject_reason = verdict
        self.pool._retire(entry, self.step(), verdict)
        self.pool.promote_reserve(self.step())
        return verdict

    def _update_staircase(self, state, k, primary, progress, attempts):
        probe = not primary and state.pending_probe_k == k
        self.staircase.update_after_group(state, self.step(), k, primary, progress)
        if self.bottleneck is not None and probe:
            self.bottleneck.observe_probe(state, k, attempts)
            self.bottleneck.on_parent_probe(state, k, passed=state.k_star == k, step=self.policy_version())

    def _progress_rewards(self, task_id: str, k: int, rewards: list[float]) -> tuple[float, list[float]]:
        if self.mode != "rewind" or k == 0 or task_id not in self.tasks:
            return 0.0, rewards
        baseline = self.tasks[task_id].baseline_score(k)
        return baseline, [progress_score(r, baseline) for r in rewards]

    def _has_possible_next_start(self, task_id: str, state: StaircaseState) -> bool:
        if self.staircase.next_startable(state, state.k_star) is not None:
            return True
        if self.mode != "rewind" or task_id not in self.tasks:
            return False
        parsed = self.tasks[task_id]
        return any(k not in parsed.checked_k for k in range(state.k_star + 1, parsed.n_steps))

    async def _ensure_next_startable(self, entry, task: HarborTask, state: StaircaseState) -> int | None:
        if self.mode != "rewind" or entry.task_id not in self.tasks:
            return self.staircase.next_startable(state, state.k_star)
        parsed = self.tasks[entry.task_id]
        for k in range(state.k_star + 1, parsed.n_steps):
            if k in parsed.startable_k:
                state.startable_k = list(parsed.startable_k)
                return k
            if k in parsed.checked_k:
                continue
            if self.split_validator is not None:
                passed, baseline = await self.split_validator(task, parsed, k)
            else:
                if self.runner is None:
                    raise RuntimeError("a trial runner is required for lazy split validation")
                passed, baseline = await validate_split_k(
                    task, parsed, k, self.settings, self.runner,
                    ledger=self.ledger, records=split_records_path(task, self.settings),
                    strict=True,
                )
            record_split_result(parsed, k, passed=passed, baseline=baseline)
            state.startable_k = list(parsed.startable_k)
            if passed:
                return k
        return None

    def _finalize_attempts(self, entry, attempts: list[SolverTrajectory]) -> list[SolverTrajectory]:
        if self.binary:
            attempts = [replace(t, reward=float(t.tests_total > 0 and t.tests_passed == t.tests_total))
                        if t.reward is not None else t for t in attempts]
        return [replace(trial, task_id=entry.task_id) for trial in attempts]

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
        return self._finalize_attempts(entry, attempts), endpoint.timeout_sec

    async def rollout_fn(self, entry, task, n, endpoint):
        state = self.pool.staircase[entry.task_id]
        cached = self.cached_first_groups.pop(entry.task_id, None)
        version_delta = self.policy_version() - cached[0] if cached else None
        if cached and version_delta == 0:
            k = state.k_star
            reused = self._finalize_attempts(entry, cached[1][:n])
            timeout = configure_solver(endpoint, neutral=self.neutral).timeout_sec
            if len(reused) < n:
                extra, timeout = await self._draw(entry, task, n - len(reused), endpoint, k, phase="train")
                attempts = [*reused, *extra]
            else:
                attempts = reused
            rewards = [trial.reward for trial in attempts if trial.reward is not None]
            baseline, prog_rewards = self._progress_rewards(entry.task_id, k, rewards)
            self._record(state, phase="train", k=k, primary=True, rewards=rewards,
                         effective_timeout=timeout, baseline=baseline,
                         progress_rewards=prog_rewards, reused_calibration=True,
                         calibration_version_delta=version_delta)
            return attempts

        finding_start = state.online_pending or state.online_search_groups is not None
        k, primary = ((state.k_star, True) if finding_start or self.mode == "filter_only"
                      else self.staircase.sample_rollout_k(state, self.rng))
        attempts, timeout = await self._draw(entry, task, n, endpoint, k, phase="train")
        rewards = [trial.reward for trial in attempts if trial.reward is not None]
        baseline, prog_rewards = self._progress_rewards(entry.task_id, k, rewards)
        verdict = None
        if finding_start and rewards:
            verdict = self._settle_online_group(entry, state, k, primary, rewards, prog_rewards, attempts)
        elif prog_rewards and self.mode != "filter_only":
            mean = sum(prog_rewards) / len(prog_rewards)
            low_threshold = 1 if self.staircase.cfg.ablation_single_step_staircase else 2
            if (primary and mean <= 0.25 and state.consecutive_low + 1 >= low_threshold
                    and not self.online_calibration
                    and not self.staircase.cfg.ablation_fixed_k
                    and not self.staircase.cfg.ablation_random_k):
                await self._ensure_next_startable(entry, task, state)
            self._update_staircase(state, k, primary, prog_rewards, attempts)
        self._record(state, phase="train", k=k, primary=primary, rewards=rewards,
                     effective_timeout=timeout, baseline=baseline, progress_rewards=prog_rewards,
                     calibration_version_delta=version_delta, online_verdict=verdict)
        return attempts

    async def review_fn(self, entry, task, endpoint):
        state = self.pool.staircase[entry.task_id]
        if state.online_pending or state.online_search_groups is not None:
            return []
        rules = self.settings.calibration
        k, primary = (0, True) if self.mode == "filter_only" else self.staircase.sample_rollout_k(
            state, self.rng
        )
        attempts, timeout = await self._draw(entry, task, rules.initial_rollouts, endpoint, k,
                                             phase="calibrate")
        rewards = [trial.reward for trial in attempts if trial.reward is not None]
        baseline, prog_rewards = self._progress_rewards(entry.task_id, k, rewards)
        if self.mode == "rewind":
            # Pool.review archives the original trajectories before applying the verdict.
            self.pool.review_progress[entry.task_id] = prog_rewards
        if self.bottleneck is not None and state.bottleneck_id is not None and entry.status == ACTIVE:
            self.pool.protected_review.add(entry.task_id)
        if prog_rewards and self.mode != "filter_only":
            mean = sum(prog_rewards) / len(prog_rewards)
            if not primary:
                self.pool.protected_review.add(entry.task_id)
            else:
                low_threshold = 1 if self.staircase.cfg.ablation_single_step_staircase else 2
                has_next = False
                if mean <= rules.band_low:
                    if (not self.online_calibration and state.consecutive_low + 1 >= low_threshold
                            and not self.staircase.cfg.ablation_fixed_k
                            and not self.staircase.cfg.ablation_random_k):
                        has_next = (await self._ensure_next_startable(entry, task, state)) is not None
                    else:
                        has_next = self._has_possible_next_start(entry.task_id, state)
                anchor_candidate = not (self.staircase.cfg.ablation_fixed_k
                                        or self.staircase.cfg.ablation_random_k)
                if (mean >= rules.band_high and (k > 0 or anchor_candidate)
                        or mean <= rules.band_low and has_next):
                    self.pool.protected_review.add(entry.task_id)
            self._update_staircase(state, k, primary, prog_rewards, attempts)
        self._record(state, phase="review", k=k, primary=primary, rewards=rewards,
                     effective_timeout=timeout, baseline=baseline, progress_rewards=prog_rewards)
        return attempts
