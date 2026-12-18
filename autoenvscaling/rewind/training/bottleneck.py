"""Track targeted practice from a failed rewind probe through the parent retest."""

from __future__ import annotations

import os
from bisect import bisect_right
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from time import time

from autoenvscaling.pool import ACTIVE
from autoenvscaling.proposer.workspace import rollout_record, safe_name
from autoenvscaling.rewind.runtime import append_jsonl, load_jsonl_rows
from autoenvscaling.rewind.schemas import BottleneckRecord, StaircaseState
from autoenvscaling.rewind.training.staircase_pool import StaircaseTaskPool
from autoenvscaling.trajectories.schema import Assignment, SolverTrajectory


@dataclass(frozen=True)
class BottleneckConfig:
    enabled: bool = False
    min_probe_groups: int = 2
    max_full_successes: int = 1
    max_probe_success_rate: float | None = None  # when set, use recent-window rate instead of cumulative count
    min_capability_gap: float = 0.0  # minimum (k_star_rate - recent_probe_rate)
    prioritize_candidates: bool = False  # allocate priority slots to confirm probe_observed candidates
    exercises_per_bottleneck: int = 3
    max_new_per_round: int = 8
    extra_capacity: int = 16
    priority_slots_per_batch: int = 2
    retest_after_groups: int = 4
    max_training_wait_steps: int = 16
    max_retests: int = 2
    max_depth: int = 1
    waiting_weight: float = 0.15

    def __post_init__(self):
        if min(self.min_probe_groups, self.exercises_per_bottleneck, self.max_new_per_round,
               self.retest_after_groups, self.max_training_wait_steps, self.max_retests) < 1:
            raise ValueError("bottleneck group, episode, round and retest limits must be positive")
        if min(self.max_full_successes, self.extra_capacity, self.priority_slots_per_batch) < 0:
            raise ValueError("bottleneck success, capacity and priority limits must be nonnegative")
        if not 0 <= self.max_depth <= 1 or not 0 <= self.waiting_weight <= 1:
            raise ValueError("bottleneck max_depth and waiting_weight must be in [0, 1]")


def discard_partial_line(path: Path) -> None:
    """Remove a torn, uncommitted append before writing new events."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("rb+") as stream:
        stream.seek(-1, os.SEEK_END)
        if stream.read(1) != b"\n":
            stream.seek(0)
            stream.truncate(stream.read().rfind(b"\n") + 1)
            stream.flush()
            os.fsync(stream.fileno())


class BottleneckManager:
    def __init__(self, config: BottleneckConfig, pool, *, mode: str, events_path: Path,
                 assignment_builder=None):
        self.cfg, self.pool, self.mode = config, pool, mode
        self.assignment_builder = _assignment if assignment_builder is None else assignment_builder
        self.events_path = events_path
        self.records: dict[str, BottleneckRecord] = {}
        self.original_weights: dict[str, float] = {}
        self.completed_samples: dict[str, set[int]] = {}
        self.probe_rollouts: dict[tuple[str, int], deque] = {}
        self.staircase_states: dict[str, tuple[int, dict]] = {}
        self.last_prioritized: dict[str, str] = {}
        self.event_number = 0
        if self.enabled:
            discard_partial_line(events_path)
            for row in load_jsonl_rows(events_path):
                self._apply_event(row)

    @property
    def enabled(self) -> bool:
        return self.cfg.enabled and self.mode == "rewind"

    def _apply_event(self, row: dict) -> None:
        self.event_number = row["event_number"]
        if "record" in row:
            record = BottleneckRecord.model_validate(row["record"])
            self.records[record.bottleneck_id] = record
            if "original_weight" in row:
                self.original_weights[record.bottleneck_id] = row["original_weight"]
            if "sample" in row:
                self.completed_samples.setdefault(record.bottleneck_id, set()).add(row["sample"])
        for field in ("state", "exercise_state"):
            if field in row:
                state = row[field]
                self.staircase_states[state["task_id"]] = self.event_number, state
        if "rollouts" in row:
            key = (row["state"]["task_id"], row["k"])
            self.probe_rollouts.setdefault(key, deque(maxlen=self.cfg.min_probe_groups)).append(
                row["rollouts"]
            )

    def _write(self, event, *, record=None, state=None, **data) -> None:
        row = {"event": event, "event_number": self.event_number + 1, "time": time(), **data}
        if record is not None:
            row["bottleneck_id"] = record.bottleneck_id
            row["status"] = record.status
            row["record"] = record.model_dump()
        if state is not None:
            row["state"] = state.model_dump()
        append_jsonl(self.events_path, row, fsync=True)
        self._apply_event(row)

    def restore_staircase(self, rollout_revisions: dict[str, int]) -> None:
        for task_id, (event_number, state) in self.staircase_states.items():
            if event_number > rollout_revisions.get(task_id, 0):
                self.pool.staircase[task_id] = StaircaseState.model_validate(state)

    def is_waiting(self, state: StaircaseState) -> bool:
        return self.enabled and state.bottleneck_id is not None and (
            self.records[state.bottleneck_id].status in {"pending", "generating", "training"}
        )

    def priority_tasks(self, available: set[str], limit: int) -> list[str]:
        """Return priority tasks and remove them from the weighted draw's candidates."""
        selected = []
        for status in ("retesting", "training"):
            candidates = {}
            for bid, record in self.records.items():
                if record.status != status:
                    continue
                tasks = [record.task_id] if status == "retesting" else record.exercise_task_ids
                eligible = sorted(available.intersection(tasks),
                                  key=lambda task: (self.pool.entries[task].exposures, task))
                if eligible:
                    candidates[bid] = deque(eligible)
            order = sorted(candidates)
            start = bisect_right(order, self.last_prioritized.get(status, ""))
            queue = deque(order[start:] + order[:start])
            while queue and len(selected) < limit:
                bid = queue.popleft()
                tasks = candidates[bid]
                task = tasks.popleft()
                selected.append(task)
                available.remove(task)
                self.last_prioritized[status] = bid
                if tasks:
                    queue.append(bid)
            if len(selected) == limit:
                break
        if self.cfg.prioritize_candidates and len(selected) < limit:
            cand_tasks = []
            for tid, k_b in sorted(self.probe_rollouts):
                if tid not in available:
                    continue
                state = self.pool.staircase.get(tid)
                if (state is None or state.bottleneck_id is not None
                        or k_b != StaircaseTaskPool.prev_startable(state, state.k_star)):
                    continue
                if f"bn-{tid}-{k_b}" in self.records:
                    continue
                cand_tasks.append(tid)
            # Round-robin across unconfirmed candidates so they get confirmed within a few steps.
            order = sorted(dict.fromkeys(cand_tasks))
            start = bisect_right(order, self.last_prioritized.get("candidate", ""))
            for tid in order[start:] + order[:start]:
                if len(selected) >= limit:
                    break
                selected.append(tid)
                available.remove(tid)
                self.last_prioritized["candidate"] = tid
        return selected

    def observe_probe(self, state: StaircaseState, k: int, attempts: list[SolverTrajectory]) -> None:
        if (not self.enabled or state.depth >= self.cfg.max_depth or state.bottleneck_id is not None
                or state.task_id in self.pool.held_out
                or self.pool.task(self.pool.entries[state.task_id]).task_id in self.pool.held_out):
            return
        # After a successful probe the staircase has already moved to k.
        if not 0 <= k < state.k_star or k != StaircaseTaskPool.prev_startable(state, state.k_star):
            return
        bottleneck_id = f"bn-{state.task_id}-{k}"
        if bottleneck_id in self.records:
            return
        stat = state.probe_stats[k]
        rollouts = [rollout_record(attempt) for attempt in attempts if attempt.reward is not None]
        # Recent-window check when max_probe_success_rate is configured; otherwise legacy cumulative cap.
        key = (state.task_id, k)
        recent_groups = list(self.probe_rollouts.get(key, ())) + [rollouts]
        recent_groups = recent_groups[-self.cfg.min_probe_groups:]
        recent_rollouts = [r for grp in recent_groups for r in grp]
        recent_successes = sum(1 for r in recent_rollouts if (r.get("reward") or 0.0) >= 1.0)
        recent_rate = recent_successes / len(recent_rollouts) if recent_rollouts else 1.0
        if self.cfg.max_probe_success_rate is not None:
            if recent_rate > self.cfg.max_probe_success_rate:
                return
        elif stat.full_successes > self.cfg.max_full_successes:
            return
        primary = next((
            group for group in reversed(state.history)
            if group["k_used"] == state.k_star and group["is_primary_k"] and group["mean"] >= 0.75
        ), None)
        gap_ok = (primary is not None and "full_success_rate" in primary
                  and (primary["full_success_rate"] - recent_rate) >= self.cfg.min_capability_gap)
        if len(recent_groups) < self.cfg.min_probe_groups or not gap_ok:
            self._write("probe_observed", state=state, k=k, rollouts=rollouts)
            return
        record = BottleneckRecord(
            bottleneck_id=bottleneck_id, task_id=state.task_id, k_b=k, k_star=state.k_star,
            segment_steps=list(range(k + 1, state.k_star + 1)),
            triggered_step=state.history[-1]["global_step"], probe_groups=len(recent_groups),
            probe_rollouts=len(recent_rollouts), probe_full_successes=recent_successes,
            k_star_full_success_rate=primary["full_success_rate"],
        )
        original_weight = state.sampling_weight
        state.bottleneck_id = bottleneck_id
        state.sampling_weight = self.cfg.waiting_weight
        state.pending_probe_k = None
        self._write("triggered", record=record, state=state, original_weight=original_weight,
                    k=k, rollouts=rollouts)

    def take_pending(self, n: int) -> list[Assignment]:
        if not self.enabled:
            return []
        # In-flight assignments keep their identities and saved episode results on resume.
        generating = [r for r in self.records.values() if r.status == "generating"]
        pending = [r for r in self.records.values() if r.status == "pending"]
        assignments = []
        for record in (generating + pending)[:n]:
            if record.status == "pending":
                record.status = "generating"
                self._write("generation_started", record=record)
            task = self.pool.task(self.pool.entries[record.task_id])
            assignments.append(self.assignment_builder(record, safe_name(task.task_id)))
        return assignments

    def on_exercise_result(self, bottleneck_id: str, task_id: str | None, admitted: bool, *,
                           sample: int, step: int, api_cost_usd: float = 0.0) -> None:
        record = self.records[bottleneck_id]
        completed = self.completed_samples.get(bottleneck_id, set())
        if sample in completed:
            return
        record.api_cost_usd += api_cost_usd
        if admitted and task_id is not None and task_id not in record.exercise_task_ids:
            record.exercise_task_ids.append(task_id)
        exercise = self.pool.staircase[task_id] if admitted else None
        state = None
        if len(completed) + 1 == self.cfg.exercises_per_bottleneck:
            if record.exercise_task_ids:
                record.status = "training"
                record.phase_started_step = step
            else:
                record.status = "generation_failed"
                state = self.pool.staircase[record.task_id]
                self._release_parent(state, record)
        self._write("exercise_result", record=record, state=state, sample=sample,
                    exercise_task_id=task_id, admitted=admitted,
                    k_star=exercise.initial_k_star if exercise is not None else None,
                    n_steps=exercise.n_steps if exercise is not None else None)
        if record.status == "training":
            self.check_training_waits(step)

    def on_solver_update(self, update_index: int, step: int, group_ids: list[str]) -> None:
        self._credit_exercises(step, group_ids, count_source="confirmed_update", update_index=update_index)
        self.check_training_waits(step)

    def on_rollout_groups(self, step: int, group_ids: list[str]) -> None:
        self._credit_exercises(step, group_ids, count_source="rollout_variance")

    def _credit_exercises(self, step: int, group_ids: list[str], *, count_source: str,
                          update_index: int | None = None) -> None:
        trained = set(group_ids)
        for record in list(self.records.values()):
            if record.status != "training" or step <= record.phase_started_step:
                continue
            if (update_index is not None and record.last_training_update is not None
                    and record.last_training_update >= update_index):
                continue
            exercises = sorted(trained.intersection(record.exercise_task_ids))
            if not exercises:
                continue
            if update_index is not None:
                record.last_training_update = update_index
            record.exercise_groups_trained += len(exercises)
            parent = None
            if record.exercise_groups_trained >= self.cfg.retest_after_groups:
                record.status = "retesting"
                record.phase_started_step = step
                parent = self.pool.staircase[record.task_id]
                parent.pending_probe_k = record.k_b
                parent.rewind_cooldown = 0
                parent.sampling_weight = self.original_weights[record.bottleneck_id]
            self._write("retest_scheduled" if parent is not None else "exercise_update",
                        record=record, state=parent, update_index=update_index, step=step,
                        exercise_task_ids=exercises, count_source=count_source)

    def check_training_waits(self, step: int) -> None:
        for record in list(self.records.values()):
            if record.status not in {"training", "retesting"}:
                continue
            reason = None
            if record.status == "training" and not any(
                self.pool.entries[task_id].status == ACTIVE for task_id in record.exercise_task_ids
            ):
                reason = "no_active_exercises"
            elif step - record.phase_started_step >= self.cfg.max_training_wait_steps:
                reason = "training_wait_exhausted" if record.status == "training" else "retest_wait_exhausted"
            if reason is not None:
                record.status = "unresolved"
                record.unresolved_reason = reason
                parent = self.pool.staircase[record.task_id]
                self._release_parent(parent, record)
                self._write("waiting_ended", record=record, state=parent, step=step, reason=reason)

    def on_parent_probe(self, state: StaircaseState, k_used: int, passed: bool, *, step: int) -> None:
        if state.bottleneck_id is None:
            return
        record = self.records[state.bottleneck_id]
        if record.status != "retesting" or k_used != record.k_b:
            return
        record.retest_results.append({**state.history[-1], "passed": passed})
        if passed:
            record.status = "unlocked"
            self._release_parent(state, record)
        else:
            record.retests += 1
            if record.retests >= self.cfg.max_retests:
                record.status = "unresolved"
                record.unresolved_reason = "max_retests_reached"
                self._release_parent(state, record)
            else:
                record.status = "training"
                record.phase_started_step = step
                record.exercise_groups_trained = 0
                state.sampling_weight = self.cfg.waiting_weight
        self._write("retest_result", record=record, state=state)

    def _release_parent(self, state: StaircaseState, record: BottleneckRecord) -> None:
        state.sampling_weight = self.original_weights[record.bottleneck_id]
        state.bottleneck_id = None
        state.pending_probe_k = None


def _assignment(record: BottleneckRecord, parent_dir: str) -> Assignment:
    k_b, k_star = record.k_b, record.k_star
    succ, n = record.probe_full_successes, record.probe_rollouts
    p_star = record.k_star_full_success_rate
    return Assignment(
        assignment_id=record.bottleneck_id, parent_task_id=record.task_id,
        solver_pass_rate=succ / n, direction="bottleneck",
        extra={
            "bottleneck_id": record.bottleneck_id, "k_b": k_b, "k_star": k_star,
            "segment_steps": record.segment_steps, "k_b_full_successes": succ,
            "k_b_rollouts": n, "k_star_full_success_rate": p_star,
            "rendered_markdown": f"""# Assignment {record.bottleneck_id}: targeted practice

- Parent environment: `{parent_dir}` (`past_environments/{safe_name(record.task_id)}/`).
- After oracle step {k_star}, the solver's full-success rate is {p_star:.2f}.
- After oracle step {k_b}, it scores full success only {succ} times in {n} attempts.
- Practice oracle steps {k_b + 1}–{k_star} in `assignment/bottleneck/segment.sh`.
  Reproduce the preceding state in the parent environment with
  `assignment/bottleneck/prefix.sh`. Read the solver attempts in `assignment/bottleneck/rollouts/`.

Build ONE environment that practices the skill these steps require.
- Copy the parent's `environment/` and run `prefix.sh` at build time from the parent's
  working directory. Change the files, names, data, or fault so `segment.sh` cannot solve it.
- Focus on these steps or on the same skill in a different instance. Omit the rest of the parent task.
- Include an instruction, tests, and `solution/solve.sh` with `# STEP N:` markers.
""",
        },
    )
