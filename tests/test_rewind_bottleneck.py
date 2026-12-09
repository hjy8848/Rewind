import asyncio
import base64
import json
import os
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest

from autoenvscaling.calibration.solver import SolverEndpoint
from autoenvscaling.config import Settings
from autoenvscaling.pool import ACTIVE, RESERVE
from autoenvscaling.proposer.assignment import render_assignment
from autoenvscaling.proposer.episode import EpisodeLayout
from autoenvscaling.results import CalibrationReport, CheckResult, ValidationReport
from autoenvscaling.rewind.agents.oracle_split import OracleSplitAgent
from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.rewind.oracle.step_parser import parse_task
from autoenvscaling.rewind.runner import split_scripts
from autoenvscaling.rewind.runtime import load_jsonl_rows
from autoenvscaling.rewind.schemas import CalibrationProbe, CalibrationResult, StaircaseState
from autoenvscaling.rewind.training import generation, train
from autoenvscaling.rewind.training.bottleneck import BottleneckConfig, BottleneckManager
from autoenvscaling.rewind.training.rollout_fn import RewindPool, RolloutBridge
from autoenvscaling.rewind.training.staircase_pool import StaircaseTaskPool
from autoenvscaling.sandbox.base import ExecResult
from autoenvscaling.selfplay.loop import FRONTIER, LoopConfig
from autoenvscaling.selfplay.trainer import FixedEndpointTrainer
from autoenvscaling.tasks import HarborTask
from autoenvscaling.training.miles import bridge as miles_bridge
from autoenvscaling.training.miles.rollout import encode_rows
from autoenvscaling.trajectories.schema import (
    Assignment,
    ProposerTrajectory,
    SolverTrajectory,
    Turn,
)
from autoenvscaling.validation.harbor_runner import RunResult, TrialOutcome

SCRIPT = """#!/bin/bash
export ANSWER=original
# STEP 1: prepare
touch prefix
# STEP 2: find instance
test -f prefix && echo "$ANSWER" > intermediate
# STEP 3: write answer
cp intermediate answer
# STEP 4: finish
touch remaining
"""


def make_task(root, name, expected="original"):
    p = root / name
    for path, contents in {
        "task.toml": "",
        "instruction.md": f"Write {expected} to answer.\n",
        "environment/Dockerfile": "FROM scratch\n",
        "environment/prefix": "",
        "solution/solve.sh": SCRIPT.replace("ANSWER=original", f"ANSWER={expected}"),
        "tests/test.sh": f'[[ $(cat answer) == {expected} ]]\n',
    }.items():
        target = p / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(contents)
    return HarborTask(p)


def calibration(task, k=3, *, cost=0.0, policy_version=None):
    return CalibrationResult(
        task_id=task.task_id, mode="rewind", admitted=True, k_star=k,
        p0_mean=0.0, total_cal_rollouts=2, policy_version=policy_version, api_cost_usd=cost,
        probes=[CalibrationProbe(k=k, n_rollouts=2, rewards=[0.0, 1.0],
                                 mean_reward=0.5, variance=0.25)],
    )


def make_bridge(root, cfg=None, mode="rewind", *, start=3, resumes=False):
    settings = Settings(work_dir=root)
    settings.sandbox.harbor_env = "docker"
    pool = RewindPool.load(root / "pool", capacity=1)
    manager = BottleneckManager(cfg or BottleneckConfig(enabled=True), pool, mode=mode,
                                events_path=root / "bottleneck_events.jsonl")
    pool.bottleneck = manager if manager.enabled else None
    bridge = RolloutBridge(
        pool, StaircaseTaskPool(is_waiting=manager.is_waiting if manager.enabled else None),
        mode=mode, settings=settings, runner=None, ledger=BudgetLedger(root / "ledger.jsonl", "run", 1),
        rng=Random(0), step=lambda: 7, journal=root / "rollout_groups.jsonl", base_max_turns=40,
        bottleneck=manager,
    )
    if resumes:
        revisions = {}
        for row in load_jsonl_rows(bridge.journal):
            pool.staircase[row["task_id"]] = StaircaseState.model_validate(row["state"])
            revisions[row["task_id"]] = row.get("bottleneck_event_number", 0)
        manager.restore_staircase(revisions)
        generation.restore_generated(root / "generated_tasks.jsonl", bridge)
    parent = make_task(root, "parent")
    parsed = parse_task(parent).model_copy(update={
        "startable_k": [0, 1, 3], "sliceable": True, "prefix_empty_scores": {1: 0.2, 3: 0.4},
    })
    entry = pool.admit(parent, copy=False)
    bridge.add_task(entry.task_id, parsed, calibration(parent, start))
    pool.save()
    return bridge, manager, entry


def update(bridge, state, rewards, *, primary, k):
    attempts = [
        SolverTrajectory(f"{len(state.history)}-{i}", state.task_id, "solver",
                         [Turn("assistant", str(turn)) for turn in range(8)], reward=reward,
                         verifier_output="Verifier output")
        for i, reward in enumerate(rewards)
    ]
    _, progress = bridge._progress_rewards(state.task_id, k, rewards)
    bridge._update_staircase(state, k, primary, progress, attempts)


def failed_probe(bridge, state, rewards):
    state.rewind_cooldown = 0
    update(bridge, state, [1.0, 1.0, 0.92, 1.0], primary=True, k=state.k_star)
    k_b = state.pending_probe_k
    assert k_b is not None
    update(bridge, state, rewards, primary=False, k=k_b)


def trigger(bridge, entry):
    state = bridge.pool.staircase[entry.task_id]
    k_b = bridge.staircase.prev_startable(state, state.k_star)
    baseline = bridge.tasks[entry.task_id].baseline_score(k_b)
    failed_probe(bridge, state, [baseline] * 8)
    failed_probe(bridge, state, [1.0] + [baseline] * 7)
    return state


@pytest.mark.parametrize("successes", [1, 2, 3])
def test_bottleneck_trigger_uses_cumulative_full_successes(tmp_path, successes):
    bridge, manager, entry = make_bridge(tmp_path)
    state = bridge.pool.staircase[entry.task_id]
    failed_probe(bridge, state, [0.2] * 30)
    assert not manager.records
    failed_probe(bridge, state, [1.0] * successes + [0.2] * (30 - successes))
    assert (state.probe_stats[1].groups, state.probe_stats[1].rollouts) == (2, 60)
    assert state.probe_stats[1].full_successes == successes
    assert state.history[-1]["mean"] == successes / 30
    if successes == 1:
        [record] = manager.records.values()
        assert state.bottleneck_id == record.bottleneck_id
        assert record.status == "pending" and record.segment_steps == [2, 3]
        assert record.k_star_full_success_rate == 0.75
        assert state.sampling_weight == manager.cfg.waiting_weight
        update(bridge, state, [1.0] * 4, primary=True, k=state.k_star)
        assert state.pending_probe_k is None
        assert bridge.staircase.sample_rollout_k(state, Random(0)) == (3, True)
    else:
        assert not manager.records and state.bottleneck_id is None
        assert state.sampling_weight == 1.0


@pytest.mark.parametrize(("mode", "enabled", "depth", "start", "heldout"), [
    ("filter_only", True, 0, 0, False), ("text_hint", True, 0, 3, False),
    ("rewind", False, 0, 3, False), ("rewind", True, 1, 3, False),
    ("rewind", True, 0, 0, False), ("rewind", True, 0, 3, True),
])
def test_bottleneck_uses_only_eligible_rewind_parents(tmp_path, mode, enabled, depth, start, heldout):
    bridge, manager, entry = make_bridge(tmp_path, BottleneckConfig(enabled=enabled), mode, start=start)
    state = bridge.pool.staircase[entry.task_id]
    state.depth = depth
    if heldout:
        bridge.pool.held_out.add("parent")
    if start:
        for _ in range(2):
            failed_probe(bridge, state, [0.0, 0.0])
    else:
        update(bridge, state, [1.0, 1.0], primary=True, k=0)
        assert state.pending_probe_k is None
    assert not manager.records and not manager.events_path.exists()
    if not manager.enabled:
        assert not state.probe_stats


@pytest.mark.parametrize(("first_start", "expected"), [(1, 0), (3, 1)])
def test_previous_start_includes_zero_and_handles_gaps(tmp_path, first_start, expected):
    bridge, manager, entry = make_bridge(tmp_path, start=first_start)
    state = bridge.pool.staircase[entry.task_id]
    failed_probe(bridge, state, [0.0] * 5)
    failed_probe(bridge, state, [1.0] + [0.0] * 4)
    [record] = manager.records.values()
    assert record.k_b == expected
    assert record.segment_steps == list(range(expected + 1, first_start + 1))


def test_probe_that_passes_existing_rule_does_not_trigger(tmp_path):
    cfg = BottleneckConfig(enabled=True, min_probe_groups=1)
    bridge, manager, entry = make_bridge(tmp_path, cfg)
    state = bridge.pool.staircase[entry.task_id]
    failed_probe(bridge, state, [1.0, 0.2, 0.2, 0.2])
    assert state.k_star == 1
    assert state.probe_stats[1].full_successes == 1
    assert not manager.records


def exercise(bridge, manager, assignment, root, name):
    task = make_task(root, name, name)
    traj = ProposerTrajectory(name, assignment, "proposer", "pi", task_dir=str(task.path))
    entry = bridge.pool.admit(task, copy=False, trajectory=traj)
    bridge.add_task(entry.task_id, parse_task(task), calibration(task, 0),
                    parent_bottleneck_id=assignment.extra["bottleneck_id"], depth=1)
    return entry


@pytest.mark.parametrize("passes", [True, False])
async def test_exercise_groups_trigger_parent_retests_through_rollout_bridge(tmp_path, passes):
    bridge, manager, parent = make_bridge(tmp_path)
    state = bridge.pool.staircase[parent.task_id]
    state.sampling_weight = 0.63
    trigger(bridge, parent)
    [assignment] = manager.take_pending(8)
    bid = assignment.extra["bottleneck_id"]
    first = exercise(bridge, manager, assignment, tmp_path, "first")
    second = exercise(bridge, manager, assignment, tmp_path, "second")
    manager.on_exercise_result(bid, first.task_id, True, sample=0, step=7)
    manager.on_exercise_result(bid, None, False, sample=1, step=7)
    assert manager.records[bid].status == "generating"
    manager.on_exercise_result(bid, second.task_id, True, sample=2, step=7)
    assert manager.records[bid].status == "training"

    async def draw(entry, task, n, endpoint, k, *, phase):
        rewards = ([1.0] + [0.2] * 3 if passes else [0.2] * 4) if entry == parent else [1.0, 0.0]
        return [SolverTrajectory(str(i), entry.task_id, "solver", reward=r)
                for i, r in enumerate(rewards)], 30

    bridge._draw = draw
    await bridge.review_fn(first, bridge.pool.task(first), None)
    assert manager.records[bid].exercise_groups_trained == 0
    for index in range(manager.cfg.max_retests):
        for batch, practiced in enumerate((first, second, first, second)):
            step = 8 + index * 4 + batch
            await bridge.rollout_fn(practiced, bridge.pool.task(practiced), 2, None)
            assert manager.records[bid].exercise_groups_trained == batch
            if batch < 3:
                manager.on_solver_update(step - 1, step, [practiced.task_id])
        assert manager.records[bid].status == "training"
        manager.on_solver_update(step - 1, step, [second.task_id])
        assert manager.records[bid].status == "retesting"
        assert state.sampling_weight == 0.63 and state.rewind_cooldown == 0
        assert bridge.staircase.sample_rollout_k(state, Random(0)) == (1, False)
        bridge.policy_version = lambda completed=step: completed
        await bridge.rollout_fn(parent, bridge.pool.task(parent), 4, None)
        if passes:
            assert manager.records[bid].status == "unlocked" and state.k_star == 1
            assert state.bottleneck_id is None and state.sampling_weight == 0.63
            break
        if index == 0:
            assert manager.records[bid].status == "training"
            assert manager.records[bid].exercise_groups_trained == 0
            assert state.sampling_weight == manager.cfg.waiting_weight
    if not passes:
        record = manager.records[bid]
        assert record.status == "unresolved" and record.retests == 2
        assert [row["passed"] for row in record.retest_results] == [False, False]
        assert state.k_star == 3 and state.sampling_weight == 0.63 and state.bottleneck_id is None
        failed_probe(bridge, state, [0.2] * 4)
        assert manager.take_pending(8) == []
    assert load_jsonl_rows(bridge.journal)[-1]["depth"] == 0


@pytest.mark.parametrize("scenario", ["reserve", "retired", "training_timeout", "retest_timeout"])
def test_bottleneck_releases_parent_after_exercise_unavailability_or_wait_limit(tmp_path, scenario):
    cfg = BottleneckConfig(enabled=True, exercises_per_bottleneck=1, retest_after_groups=2,
                           max_training_wait_steps=3, extra_capacity=int(scenario != "reserve"))
    bridge, manager, parent = make_bridge(tmp_path, cfg)
    state = trigger(bridge, parent)
    [assignment] = manager.take_pending(1)
    bid = assignment.assignment_id
    child = exercise(bridge, manager, assignment, tmp_path, "exercise")
    manager.on_exercise_result(bid, child.task_id, True, sample=0, step=7)
    if scenario == "reserve":
        assert child.status == RESERVE
    elif scenario == "retired":
        bridge.pool.apply_review({child.task_id: CalibrationReport(child.task_id, [0.0, 0.0])}, 8)
    elif scenario == "training_timeout":
        manager.on_solver_update(1, 8, [child.task_id])
        manager.check_training_waits(9)
        assert manager.records[bid].status == "training"
        manager.on_solver_update(3, 10, [parent.task_id])
    else:
        manager.on_solver_update(1, 8, [child.task_id])
        manager.on_solver_update(2, 9, [child.task_id])
        assert state.pending_probe_k == 1
        manager.check_training_waits(11)
        assert manager.records[bid].status == "retesting"
        manager.check_training_waits(12)
    record = manager.records[bid]
    assert record.status == "unresolved"
    assert record.unresolved_reason == {
        "reserve": "no_active_exercises", "retired": "no_active_exercises",
        "training_timeout": "training_wait_exhausted", "retest_timeout": "retest_wait_exhausted",
    }[scenario]
    assert state.bottleneck_id is None and state.sampling_weight == 1.0
    assert state.pending_probe_k is None
    assert load_jsonl_rows(manager.events_path)[-1]["reason"] == record.unresolved_reason


def test_capacity_and_generation_failure_restore_parent(tmp_path):
    cfg = BottleneckConfig(enabled=True, extra_capacity=2)
    bridge, manager, parent = make_bridge(tmp_path, cfg)
    state = bridge.pool.staircase[parent.task_id]
    state.sampling_weight = 0.7
    trigger(bridge, parent)
    [assignment] = manager.take_pending(2)
    ordinary = bridge.pool.admit(make_task(tmp_path, "ordinary", "plain"), copy=False)
    assert ordinary.status == RESERVE
    assert [exercise(bridge, manager, assignment, tmp_path, name).status
            for name in ("one", "two", "three")] == [ACTIVE, ACTIVE, RESERVE]
    assert bridge.pool.capacity == 1
    for sample in range(cfg.exercises_per_bottleneck):
        manager.on_exercise_result(assignment.assignment_id, None, False, sample=sample, step=7)
    assert manager.records[assignment.assignment_id].status == "generation_failed"
    assert state.bottleneck_id is None and state.sampling_weight == 0.7
    assert manager.take_pending(8) == []


async def test_only_confirmed_trainable_groups_from_final_batch_count(tmp_path):
    cfg = BottleneckConfig(enabled=True, exercises_per_bottleneck=5, retest_after_groups=2)
    bridge, manager, parent = make_bridge(tmp_path, cfg)
    trigger(bridge, parent)
    [assignment] = manager.take_pending(1)
    bid = assignment.assignment_id
    constant, chosen, truncated, trimmed, surplus = [
        exercise(bridge, manager, assignment, tmp_path, name)
        for name in ("constant", "chosen", "truncated", "trimmed", "surplus")
    ]
    for sample, entry in enumerate((constant, chosen, truncated, trimmed, surplus)):
        manager.on_exercise_result(bid, entry.task_id, True, sample=sample, step=0)
    bridge.pool.sample = lambda n, rng, exclude: [constant, chosen, truncated, trimmed, surplus]
    bridge.settings.selfplay.solver_envs_per_batch = 3
    bridge.settings.selfplay.solver_rollouts_per_env = 2

    async def draw(entry, task, n, endpoint, k, *, phase):
        return [SolverTrajectory(f"{entry.task_id}-{i}", entry.task_id, "solver",
                                 [Turn("user", "act"), Turn("assistant", str(i))],
                                 reward=0.5 if entry == constant else float(i)) for i in range(n)], 30

    bridge._draw = draw
    control_dir = tmp_path / "control"
    trainer = miles_bridge.MilesBridgeTrainer(control_dir, confirm_updates=True, poll_s=0.01, timeout_s=3)
    loop = train.BudgetedLoop(
        bridge.settings, LoopConfig(mode=FRONTIER, proposer_model="proposer", total_solver_steps=1),
        trainer=trainer, pool=bridge.pool, run_dir=tmp_path, ledger=bridge.ledger, bottleneck=manager,
        rollout_fn=bridge.rollout_fn,
    )
    miles_bridge.write_ready(control_dir, 4, "http://unused.test")
    running = asyncio.create_task(loop.run())
    rows = await asyncio.to_thread(miles_bridge.wait_for_batch, control_dir, 4, poll_s=0.01, timeout_s=3)
    assert {row["group_id"] for row in rows} == {chosen.task_id, truncated.task_id, trimmed.task_id}
    assert rows[0]["solver_step"] == 1
    batches = [row for row in rows if row["group_id"] == chosen.task_id]
    conversations = [row["messages"] for row in batches]

    def encode(messages, tools):
        return ([1, 2], [0, 1]) if messages in conversations else ([1, 2, 3], [0, 1, 1])

    # Use distinct conversations so the encoder can remove the truncated environment.
    for row in rows:
        if row["group_id"] == truncated.task_id:
            row["messages"] = [{"role": "assistant", "content": "too long"}]
    encoded = encode_rows(rows, encode, max_tokens=2)
    for item in encoded:
        item["metadata"]["solver_step"] = rows[0]["solver_step"]
    # Miles trims the final sample list after tokenization and before training.
    miles_bridge.stage_update_receipt(control_dir, 4, [SimpleNamespace(**item) for item in encoded[:-2]])
    assert not running.done() and loop.state.solver_steps == 0
    assert manager.records[bid].exercise_groups_trained == 0
    miles_bridge.confirm_training_update(control_dir, 4)
    assert (await asyncio.wait_for(running, 3)).solver_steps == 1
    assert manager.records[bid].exercise_groups_trained == 1
    assert manager.records[bid].status == "training"
    assert load_jsonl_rows(manager.events_path)[-1]["count_source"] == "confirmed_update"
    receipt = await trainer.recover_update(1)
    manager.on_solver_update(**receipt)
    assert manager.records[bid].exercise_groups_trained == 1
    assert await trainer.recover_update(2) is None


def test_priority_slots_prefer_retests_then_rotate_among_active_exercises(tmp_path):
    cfg = BottleneckConfig(enabled=True, exercises_per_bottleneck=2, retest_after_groups=1)
    bridge, manager, parent = make_bridge(tmp_path, cfg)
    pool = bridge.pool
    pool.capacity = 12
    families = []
    for name in ("retest", "training-a", "training-b", "training-c"):
        task = make_task(tmp_path, name, name)
        entry = pool.admit(task, copy=False)
        bridge.add_task(entry.task_id, bridge.tasks[parent.task_id], calibration(task))
        trigger(bridge, entry)
        [assignment] = manager.take_pending(1)
        first = exercise(bridge, manager, assignment, tmp_path, f"{name}-first")
        second = exercise(bridge, manager, assignment, tmp_path, f"{name}-second")
        second.status = RESERVE
        bid = assignment.assignment_id
        manager.on_exercise_result(bid, first.task_id, True, sample=0, step=0)
        manager.on_exercise_result(bid, second.task_id, True, sample=1, step=0)
        if name == "retest":
            manager.on_solver_update(0, 1, [first.task_id])
            retesting_parent = entry
        else:
            families.append(first.task_id)
        pool.staircase[entry.task_id].sampling_weight = 0.0
        pool.staircase[first.task_id].sampling_weight = 0.0
    rng = Random(0)
    visited = set()
    for _ in families:
        with pool.sampling(cfg.priority_slots_per_batch):
            assert pool.sample(1, rng) == [retesting_parent]
            [practice] = pool.sample(1, rng, exclude={retesting_parent.task_id})
            visited.add(practice.task_id)
            assert pool.sample(1, rng, exclude={retesting_parent.task_id, practice.task_id}) == [parent]
    assert visited == set(families)
    manager.cfg = replace(cfg, enabled=False)
    assert pool.sample(1, rng) == [parent]


async def test_bottleneck_completes_with_256_active_tasks_and_16_groups_per_step(tmp_path):
    bridge, manager, parent = make_bridge(tmp_path)
    pool = bridge.pool
    pool.capacity = 256
    state = trigger(bridge, parent)
    [assignment] = manager.take_pending(1)
    for index in range(manager.cfg.exercises_per_bottleneck):
        practice = exercise(bridge, manager, assignment, tmp_path, f"practice-{index}")
        manager.on_exercise_result(assignment.assignment_id, practice.task_id, True, sample=index, step=0)
    for index in range(256 - len(pool.entries)):
        name = f"ordinary-{index}"
        task = make_task(tmp_path, name, name)
        entry = pool.admit(task, copy=False)
        bridge.add_task(entry.task_id, parse_task(task), calibration(task, k=0))
    assert len(pool.active()) == 256
    bridge.settings.selfplay.solver_envs_per_batch = 16
    bridge.settings.selfplay.solver_rollouts_per_env = 4

    class ReceiptTrainer(FixedEndpointTrainer):
        def __init__(self, endpoint):
            super().__init__(endpoint)
            self.receipts = {}

        async def submit(self, handle, groups, *, role):
            await super().submit(handle, groups, role=role)
            index = handle.update_index
            self.receipts[index] = {"update_index": index, "step": index + 1,
                                    "group_ids": [group.group_id for group in groups]}

        def confirmed_update(self, update_index):
            return self.receipts[update_index]

    async def draw(entry, task, n, endpoint, k, *, phase):
        rewards = [1.0, 0.2, 0.2, 0.2] if entry == parent and k == 1 else [0.0, 1.0] * 2
        return [SolverTrajectory(f"{entry.task_id}-{i}", entry.task_id, "solver",
                                 [Turn("user", "act"), Turn("assistant", str(i))], reward=reward)
                for i, reward in enumerate(rewards)], 30

    bridge._draw = draw
    trainer = ReceiptTrainer(SolverEndpoint("http://unused.test/v1", "solver"))
    loop = train.BudgetedLoop(
        bridge.settings, LoopConfig(mode=FRONTIER, proposer_model="p", total_solver_steps=3),
        trainer=trainer, pool=pool, run_dir=tmp_path, ledger=bridge.ledger, bottleneck=manager,
        rollout_fn=bridge.rollout_fn,
    )
    bridge.step = lambda: loop.state.solver_steps + 1
    bridge.policy_version = lambda: loop.state.solver_steps
    await loop.run()
    record = manager.records[assignment.assignment_id]
    assert all(size == 16 for _, _, size in trainer.submitted)
    assert set(trainer.receipts[0]["group_ids"][:2]).issubset(record.exercise_task_ids)
    assert trainer.receipts[2]["group_ids"][0] == parent.task_id
    assert record.exercise_groups_trained >= manager.cfg.retest_after_groups
    assert record.status == "unlocked" and state.k_star == 1
    [retest] = record.retest_results
    assert retest["global_step"] <= manager.cfg.max_training_wait_steps
    events = load_jsonl_rows(manager.events_path)
    assert {event["count_source"] for event in events if "count_source" in event} == {"confirmed_update"}


async def test_plain_trainer_counts_variable_rollouts_even_when_discarded_as_surplus(tmp_path):
    cfg = BottleneckConfig(enabled=True, exercises_per_bottleneck=2, retest_after_groups=1)
    bridge, manager, parent = make_bridge(tmp_path, cfg)
    trigger(bridge, parent)
    [assignment] = manager.take_pending(1)
    constant = exercise(bridge, manager, assignment, tmp_path, "constant")
    variable = exercise(bridge, manager, assignment, tmp_path, "variable")
    for sample, entry in enumerate((constant, variable)):
        manager.on_exercise_result(assignment.assignment_id, entry.task_id, True, sample=sample, step=0)
    bridge.pool.sample = lambda n, rng, exclude: [parent, constant, variable]
    bridge.settings.selfplay.solver_envs_per_batch = 1
    bridge.settings.selfplay.solver_rollouts_per_env = 2

    async def draw(entry, task, n, endpoint, k, *, phase):
        return [SolverTrajectory(f"{entry.task_id}-{i}", entry.task_id, "solver",
                                 [Turn("user", "act"), Turn("assistant", str(i))],
                                 reward=0.5 if entry == constant else float(i)) for i in range(n)], 30

    bridge._draw = draw
    trainer = FixedEndpointTrainer(SolverEndpoint("http://unused.test/v1", "solver"), tmp_path / "batches")
    loop = train.BudgetedLoop(
        bridge.settings, LoopConfig(mode=FRONTIER, proposer_model="p", total_solver_steps=1),
        trainer=trainer, pool=bridge.pool, run_dir=tmp_path, ledger=bridge.ledger, bottleneck=manager,
        rollout_fn=bridge.rollout_fn,
    )
    await loop.run()
    assert {row["group_id"] for row in load_jsonl_rows(tmp_path / "batches/batch_000000.jsonl")} == {parent.task_id}
    record = manager.records[assignment.assignment_id]
    assert record.status == "retesting" and record.exercise_groups_trained == 1
    event = load_jsonl_rows(manager.events_path)[-1]
    assert event["count_source"] == "rollout_variance" and event["exercise_task_ids"] == [variable.task_id]


class LocalSandbox:
    async def exec(self, *cmd, **kwargs):
        result = await asyncio.to_thread(subprocess.run, cmd, capture_output=True, text=True, check=False)
        return ExecResult(result.returncode, result.stdout, result.stderr)

    async def write_file(self, remote_path, data):
        target = Path(remote_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    async def upload_dir(self, local_dir, remote_dir):
        shutil.copytree(local_dir, remote_dir, dirs_exist_ok=True)


@pytest.mark.parametrize("start", [1, 3])
async def test_staged_bottleneck_scripts_match_real_rewind_prefix_and_segments(tmp_path, start):
    bridge, manager, entry = make_bridge(tmp_path, start=start)
    trigger(bridge, entry)
    [assignment] = manager.take_pending(1)
    parsed = bridge.tasks[entry.task_id]
    runner = generation.SharedEpisodeRunner(
        bridge.settings, layout=EpisodeLayout(workspace=str(tmp_path / "sandbox"),
                                              run_dir=str(tmp_path / "episode")),
        backend=object(), enable_docker_task_service=False,
        bottleneck_materials=lambda a: (parsed, manager.probe_rollouts[entry.task_id, a.extra["k_b"]]),
    )
    await runner._stage(LocalSandbox(), assignment, tmp_path / "unstaged", None)
    assignment_dir = tmp_path / "sandbox" / "assignment"
    assert (assignment_dir / "ASSIGNMENT.md").read_text() == assignment.extra["rendered_markdown"]
    materials = assignment_dir / "bottleneck"
    stats = json.loads((materials / "stats.json").read_text())
    k_b = assignment.extra["k_b"]
    assert stats["e_k_b"] == parsed.baseline_score(k_b) and stats["e_k_star"] == parsed.baseline_score(start)
    attempts = list((materials / "rollouts").iterdir())
    assert len(attempts) == 16
    sample = json.loads(attempts[0].read_text())
    assert sample["summarized"] and sample["total_turns"] == 8
    assert len(sample["last_turns"]) == 4 and sample["verifier_output"] == "Verifier output"

    staged, expected = tmp_path / "staged-prefix", tmp_path / "expected-prefix"
    staged.mkdir()
    expected.mkdir()
    await asyncio.to_thread(subprocess.run, [str(materials / "prefix.sh")], cwd=staged, check=True)
    if k_b:
        prefix = base64.b64decode(split_scripts(parsed, k_b)[0])
        await asyncio.to_thread(subprocess.run, ["bash", "-s"], cwd=expected, input=prefix, check=True)
    assert sorted(p.name for p in staged.iterdir()) == sorted(p.name for p in expected.iterdir())
    await asyncio.to_thread(subprocess.run, [str(materials / "segment.sh")], cwd=staged, check=True)
    assert {p.name for p in staged.iterdir()} == (
        {"prefix"} if start == 1 else {"prefix", "intermediate", "answer"}
    )


class LocalTrialRunner:
    """Run the real OracleSplitAgent and fixture verifier in a temporary workspace."""

    def __init__(self, root):
        self.root = root
        self.called = 0

    async def run(self, path, spec, *, n_attempts, label):
        self.called += 1
        trial = self.root / f"trial-{self.called}"
        work = trial / "work"
        (trial / "agent").mkdir(parents=True)
        shutil.copytree(path / "environment", work)
        shutil.copytree(path / "tests", work / "tests")

        async def shell(*, command, timeout_sec, user):
            result = await asyncio.to_thread(
                subprocess.run, ["bash", "-c", command], cwd=work, check=False,
                env={**os.environ, "HOME": str(work)}, capture_output=True, text=True,
                timeout=timeout_sec,
            )
            return SimpleNamespace(return_code=result.returncode, stdout=result.stdout, stderr=result.stderr)

        agent = OracleSplitAgent(logs_dir=trial / "agent", **spec.kwargs)
        await agent.run("", SimpleNamespace(exec=shell), None)
        check = await asyncio.to_thread(subprocess.run, ["bash", "tests/test.sh"], cwd=work,
                                        check=False, capture_output=True)
        return RunResult([TrialOutcome(label, trial_dir=trial, reward=float(check.returncode == 0))])


@pytest.mark.parametrize(("name", "expected", "prefix_present", "passes"), [
    ("copy", "original", True, False),
    ("variant", "changed", True, True),
    ("variant", "changed", False, True),
])
async def test_not_copy_check_executes_parent_segment_and_candidate_verifier(
    tmp_path, monkeypatch, name, expected, prefix_present, passes,
):
    async def check_workspace(environment, timeout):
        # The production check scans a container filesystem. The fixture's root is the workspace.
        assert (await environment.exec(command="test ! -e solution/solve.sh", timeout_sec=timeout,
                                       user=None)).return_code == 0

    monkeypatch.setattr("autoenvscaling.rewind.agents.oracle_split.check_workspace", check_workspace)
    bridge, manager, entry = make_bridge(tmp_path)
    trigger(bridge, entry)
    [assignment] = manager.take_pending(1)
    task = make_task(tmp_path, name, expected)
    if not prefix_present:
        (task.path / "environment" / "prefix").unlink()
    runner = LocalTrialRunner(tmp_path)
    report = await generation._check_not_copy(task, bridge.tasks[entry.task_id], assignment,
                                              runner, bridge.ledger)
    assert report.name == "rewind_bottleneck_not_copy" and report.passed is passes
    assert report.data["reward"] == float(not passes)
    assert bridge.ledger.totals(phase="validate").rollouts == runner.called == 1


def test_assignment_render_and_config_overlay_preserve_defaults():
    assignment = Assignment("a", "parent", 0.5)
    legacy = render_assignment(assignment)
    assert legacy.startswith("# Assignment a\n") and "past_environments/parent/" in legacy
    assert render_assignment(replace(assignment, extra={"rendered_markdown": "exact\n"})) == "exact\n"
    assert render_assignment(replace(assignment, extra={"rendered_markdown": ""})) == legacy
    root = Path("cmd/rewind")
    original = train.load_training_config(root / "base.toml", root / "exp_rewind.toml")
    enabled = train.load_training_config(root / "base.toml", root / "bottleneck.toml")
    assert original["bottleneck"]["enabled"] is False
    assert enabled.pop("trainer_backend") == "verl"
    original["bottleneck"]["enabled"] = True
    assert original == enabled


@pytest.mark.parametrize("target", [
    "pending", "generating", "training", "retesting", "unlocked", "unresolved", "generation_failed",
])
def test_replay_recovers_records_and_parent_state_from_each_state(tmp_path, target):
    cfg = BottleneckConfig(enabled=True, exercises_per_bottleneck=1, retest_after_groups=1, max_retests=1)
    bridge, manager, parent = make_bridge(tmp_path, cfg)
    state = trigger(bridge, parent)
    bid = state.bottleneck_id
    if target != "pending":
        [assignment] = manager.take_pending(1)
        if target == "generation_failed":
            manager.on_exercise_result(bid, None, False, sample=0, step=7, api_cost_usd=0.9)
        elif target != "generating":
            child = exercise(bridge, manager, assignment, tmp_path, "exercise")
            manager.on_exercise_result(bid, child.task_id, True, sample=0, step=7, api_cost_usd=0.9)
            if target != "training":
                child_state = bridge.pool.staircase[child.task_id]
                update(bridge, child_state, [0.0, 1.0], primary=True, k=0)
                bridge._record(child_state, phase="train", k=0, primary=True, rewards=[0.0, 1.0],
                               effective_timeout=30)
                manager.on_solver_update(0, 8, [child.task_id])
                if target != "retesting":
                    passed = target == "unlocked"
                    update(bridge, state, [1.0, 0.2, 0.2, 0.2] if passed else [0.2] * 4,
                           primary=False, k=1)

    # Simulate an interrupted append following the last fsynced event.
    with manager.events_path.open("ab") as stream:
        stream.write(b'{"event": "torn')
    restored_bridge, restored, _ = make_bridge(tmp_path, cfg, resumes=True)
    recovered = restored.records[bid]
    assert recovered == manager.records[bid] and recovered.status == target
    assert restored_bridge.pool.staircase[parent.task_id] == state
    assert restored.probe_rollouts == manager.probe_rollouts
    assert load_jsonl_rows(manager.events_path)[-1]["status"] == target
    if target in {"retesting", "unlocked", "unresolved"}:
        assert restored_bridge.pool.staircase[child.task_id] == child_state
    if target == "generating":
        assert restored.take_pending(1) == [assignment]
    if target in {"unlocked", "unresolved", "generation_failed"}:
        assert restored.take_pending(1) == []


async def test_generation_round_resumes_completed_episode_and_admits_only_calibrated_variants(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("AES_PROPOSER_BASE_URL", "http://unused.test/v1")
    cfg = BottleneckConfig(enabled=True, exercises_per_bottleneck=2)
    bridge, manager, parent = make_bridge(tmp_path, cfg)
    state = trigger(bridge, parent)
    bid = state.bottleneck_id
    variant = make_task(tmp_path, "variant", "changed")
    exact_copy = make_task(tmp_path, "duplicate")
    calls = []
    check_order = []
    interrupted = True

    async def propose(self, assignment, *, out_dir, workspace_dir, **kwargs):
        assert (workspace_dir / "past_environments" / parent.task_id / "environment" / "prefix").is_file()
        sample = int(out_dir.parent.name[1:])
        calls.append(sample)
        if interrupted and sample == 1:
            raise asyncio.CancelledError
        task = (variant, exact_copy)[sample]
        return ProposerTrajectory(f"exercise-{sample}", assignment, "proposer", "pi",
                                  task_dir=str(task.path), usage={"cost_usd": 0.1})

    async def validate_task(task, *args, **kwargs):
        check_order.append((task.task_id, "oracle"))
        return parse_task(task).model_copy(update={"startable_k": [0, 1], "sliceable": True,
                                                  "prefix_empty_scores": {1: 0.2}})

    async def validate(task, settings, *, checks, reviewer):
        check_order.append((task.task_id, checks))
        return ValidationReport(task.task_id, [CheckResult("rubric_review", True, data={"cost_usd": 0.2})])

    async def different(task, *args):
        check_order.append((task.task_id, "segment"))
        return CheckResult("rewind_bottleneck_not_copy", True)

    async def calibrate(task, parsed, endpoint, settings, *, mode, captured_trajectories, **kwargs):
        check_order.append((task.task_id, "calibrate"))
        assert mode == "rewind"
        return calibration(task, k=1, cost=0.3)

    monkeypatch.setattr(generation.SharedEpisodeRunner, "run", propose)
    monkeypatch.setattr(generation, "validate_task", validate_task)
    monkeypatch.setattr(generation, "validate", validate)
    monkeypatch.setattr(generation, "_check_not_copy", different)
    monkeypatch.setattr(generation, "calibrate", calibrate)
    endpoint = SolverEndpoint("http://unused.test/v1", "solver")

    def loop_for(bridge, manager):
        bridge.settings.calibration.max_revisions = 0
        return train.BudgetedLoop(
            bridge.settings, LoopConfig(mode=FRONTIER, proposer_model="proposer"), pool=bridge.pool,
            trainer=object(), run_dir=tmp_path, ledger=bridge.ledger, bottleneck=manager,
            pipeline_factory=generation.generation_factory(
                settings=bridge.settings, bridge=bridge, runner=None, out=tmp_path, neutral=False,
                base_turns=40, held_out={"frozen"}, concurrency=1, bottleneck=manager,
            ),
        )

    with pytest.raises(asyncio.CancelledError):
        await loop_for(bridge, manager).generate(endpoint, 7, train=False)
    assert manager.records[bid].status == "generating" and calls == [0, 1]
    assert list(bridge.pool.entries) == [parent.task_id]
    interrupted = False
    bridge, manager, _ = make_bridge(tmp_path, cfg, resumes=True)
    assert await loop_for(bridge, manager).generate(endpoint, 7, train=False) == []
    assert calls == [0, 1, 1]
    assert check_order == [
        ("variant", "oracle"), ("variant", ("contamination", "rubric_review")),
        ("variant", "segment"), ("variant", "calibrate"),
        ("duplicate", "oracle"), ("duplicate", ("contamination", "rubric_review")),
    ]
    record = manager.records[bid]
    assert record.status == "training" and record.exercise_task_ids == [variant.digest()]
    assert record.api_cost_usd == pytest.approx(0.9)
    assert bridge.ledger.totals(phase="propose").rollouts == 2
    assert bridge.ledger.totals(phase="validate").api_cost_usd == pytest.approx(0.4)
    child = bridge.pool.staircase[variant.digest()]
    assert child.k_star == 1 and child.depth == 1 and child.parent_bottleneck_id == bid
    assert bridge.pool.entries[variant.digest()].status == ACTIVE
    rows = load_jsonl_rows(tmp_path / "rounds/round-000007-bn/proposer_trajectories.jsonl")
    assert rows[1]["validation"]["checks"][-1]["name"] == "rewind_bottleneck_not_copy"
    assert rows[1]["validation"]["checks"][-1]["passed"] is False
    assert [row["bottleneck_id"] for row in load_jsonl_rows(tmp_path / "generated_task_audit.jsonl")] == [bid, bid]
    events = [row for row in load_jsonl_rows(manager.events_path) if row["event"] == "exercise_result"]
    assert [(row["admitted"], row["k_star"], row["n_steps"]) for row in events] == [
        (True, 1, child.n_steps), (False, None, None),
    ]
    assert [row["event"] for row in load_jsonl_rows(tmp_path / "metrics.jsonl")] == [
        "generate_bottleneck", "generate",
    ]
    restored, recovered, _ = make_bridge(tmp_path, cfg, resumes=True)
    assert restored.pool.staircase[variant.digest()] == child
    assert recovered.records[bid] == record
