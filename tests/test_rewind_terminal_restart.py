import asyncio
from random import Random
from types import SimpleNamespace

import pytest

from autoenvscaling.calibration.solver import SolverEndpoint
from autoenvscaling.config import Settings
from autoenvscaling.pipeline import ProposerSpec
from autoenvscaling.results import CheckResult, ValidationReport
from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.rewind.oracle.step_parser import parse_task
from autoenvscaling.rewind.reporting.generated_tasks import summarize
from autoenvscaling.rewind.runtime import load_jsonl_rows
from autoenvscaling.rewind.schemas import StaircaseState
from autoenvscaling.rewind.training import generation, rollout_fn
from autoenvscaling.rewind.training.staircase_pool import StaircaseTaskPool
from autoenvscaling.rewind.training.train import BudgetedLoop
from autoenvscaling.selfplay.loop import LoopConfig
from autoenvscaling.tasks import REQUIRED_FILES, HarborTask
from autoenvscaling.trajectories.schema import Assignment, ProposerTrajectory, SolverTrajectory, Turn


ENDPOINT = SolverEndpoint("http://localhost/v1", "test")


def make_task(path):
    for name in REQUIRED_FILES:
        file = path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(f"{path.name} {name}\n")
    (path / "solution/solve.sh").write_text("".join(f"# STEP {i}: write\ntouch f{i}\n" for i in range(1, 6)))
    return HarborTask(path)


def parsed_task(task):
    return parse_task(task).model_copy(update={
        "startable_k": [0, 1, 2, 3, 4], "checked_k": [0, 1, 2, 3, 4],
        "sliceable": True, "prefix_empty_scores": {i: 0.0 for i in range(1, 5)},
    })


def make_bridge(tmp_path, mode):
    return rollout_fn.RolloutBridge(
        rollout_fn.RewindPool(tmp_path / "pool"), StaircaseTaskPool(), mode=mode,
        settings=Settings(), runner=object(), ledger=BudgetLedger(tmp_path / "budget.jsonl", "test", 1),
        rng=Random(0), step=lambda: 1, policy_version=lambda: 0,
        journal=tmp_path / "groups.jsonl", base_max_turns=10, online_calibration=True, binary=True,
    )


def trials(entry, rewards):
    return [SolverTrajectory(str(i), entry.task_id, ENDPOINT.model, reward=reward,
                             turns=[Turn("user", "solve"), Turn("assistant", "done")])
            for i, reward in enumerate(rewards)]


@pytest.mark.parametrize("mode, status", [("filter_only", "retired"), ("rewind", "active")])
async def test_online_first_group_is_shared_and_mixed_rewards_remain_trainable(tmp_path, mode, status):
    bridge = make_bridge(tmp_path, mode)
    task = make_task(tmp_path / "task")
    entry = bridge.pool.admit(task, copy=False)
    bridge.add_task(entry.task_id, parsed_task(task))
    calls = []
    group = trials(entry, [1.0] + [0.0] * 7)

    async def draw(entry, task, n, endpoint, k, *, phase):
        calls.append((n, k, phase))
        return group, 120

    bridge._draw = draw
    assert await bridge.review_fn(entry, task, ENDPOINT) == []
    assert calls == []
    assert await bridge.rollout_fn(entry, task, 8, ENDPOINT) is group
    assert calls == [(8, 0, "train")]
    assert entry.status == status
    row, = load_jsonl_rows(bridge.journal)
    assert row["would_b1_admit"] is False and row["k0_mean"] == 0.125
    assert row["k_star"] == (3 if mode == "rewind" else 0)


async def test_online_search_uses_one_group_per_sample_and_resumes(tmp_path):
    bridge = make_bridge(tmp_path, "rewind")
    task = make_task(tmp_path / "task")
    entry = bridge.pool.admit(task, copy=False)
    bridge.add_task(entry.task_id, parsed_task(task))
    calls = []

    async def draw(entry, task, n, endpoint, k, *, phase):
        calls.append(k)
        return trials(entry, ([0.0, 1.0] * 4) if len(calls) == 3 else [0.0] * 8), 120

    bridge._draw = draw
    for expected in (0, 3, 4, 4):
        await bridge.rollout_fn(entry, task, 8, ENDPOINT)
        assert calls[-1] == expected
        row = load_jsonl_rows(bridge.journal)[-1]
        bridge.pool.staircase[entry.task_id] = StaircaseState.model_validate(row["state"])
    assert calls == [0, 3, 4, 4]
    assert bridge.pool.staircase[entry.task_id].online_search_groups is None
    assert entry.status == "active"


async def test_online_search_retires_at_last_start_and_promotes_reserve(tmp_path):
    bridge = make_bridge(tmp_path, "rewind")
    bridge.pool.capacity = 1
    task = make_task(tmp_path / "first")
    entry = bridge.pool.admit(task, copy=False)
    reserve = bridge.pool.admit(make_task(tmp_path / "reserve"), copy=False)
    bridge.add_task(entry.task_id, parsed_task(task))
    calls = []

    async def draw(entry, task, n, endpoint, k, *, phase):
        calls.append(k)
        return trials(entry, [0.0] * 8), 120

    bridge._draw = draw
    for _ in range(3):
        await bridge.rollout_fn(entry, task, 8, ENDPOINT)
    assert calls == [0, 3, 4]
    assert entry.retired_reason == "unrecoverable"
    assert reserve.status == "active"


async def test_online_collect_preserves_distinct_usable_groups_across_retries(tmp_path):
    bridge = make_bridge(tmp_path, "rewind")
    entries = {}
    calls = []
    for name in ("easy", "hard"):
        task = make_task(tmp_path / name)
        entry = bridge.pool.admit(task, copy=False)
        bridge.add_task(entry.task_id, parsed_task(task))
        entries[entry.task_id] = name

    async def draw(entry, task, n, endpoint, k, *, phase):
        name = entries[entry.task_id]
        calls.append((name, k))
        return trials(entry, [0.0] * 8 if name == "hard" and k == 0 else [0.0, 1.0] * 4), 120

    bridge._draw = draw
    bridge.settings.selfplay.solver_envs_per_batch = 2
    bridge.settings.selfplay.solver_rollouts_per_env = 8
    loop = BudgetedLoop(
        bridge.settings, LoopConfig(mode="static", max_sampling_waves=1, oversample_envs=0),
        pool=bridge.pool, trainer=object(), run_dir=tmp_path / "loop", rollout_fn=bridge.rollout_fn,
        ledger=bridge.ledger, online_calibration=True, require_full_batch=True,
    )
    batch = await loop.collect_solver_batch(ENDPOINT, 1)
    assert {g.group_id for g in batch.groups} == set(entries)
    assert sorted(calls) == [("easy", 0), ("hard", 0), ("hard", 3)]


async def test_online_generated_task_is_admitted_pending_and_restorable(tmp_path, monkeypatch):
    bridge = make_bridge(tmp_path, "rewind")
    task = make_task(tmp_path / "generated")
    calls = []

    async def verify(task, *args, lazy_splits, **kwargs):
        assert lazy_splits is False
        return parsed_task(task)

    async def contamination(task, *args, **kwargs):
        return ValidationReport(task.task_id, [CheckResult("contamination", True)])

    async def unexpected_calibration(*args, **kwargs):
        pytest.fail("proposal attempted solver calibration")

    async def episode(assignment, **kwargs):
        calls.append(kwargs["revision"])
        return ProposerTrajectory("episode", assignment, "proposer", "pi", task_dir=str(task.path))

    monkeypatch.setattr(generation, "validate_task", verify)
    monkeypatch.setattr(generation, "validate", contamination)
    monkeypatch.setattr(generation, "calibrate", unexpected_calibration)
    pipeline = generation.generation_factory(
        settings=bridge.settings, bridge=bridge, runner=None, out=tmp_path, neutral=False,
        base_turns=10, held_out=set(), concurrency=1,
    )(ProposerSpec("pi", "test"), ENDPOINT)
    pipeline.workspace_fn = lambda path, *args: path
    pipeline.episode_fn = episode
    result = await pipeline.run_round([Assignment("a", "parent", 0.5)])
    entry, = result.admitted
    assert bridge.pool.staircase[entry.task_id].online_pending
    assert result.trajectories[0].calibration is None
    assert calls == [0]
    bridge.pool.staircase.clear()
    bridge.tasks.clear()
    generation.restore_generated(tmp_path / "generated_tasks.jsonl", bridge)
    assert bridge.pool.staircase[entry.task_id].online_pending

    async def draw(entry, task, n, endpoint, k, *, phase):
        assert (k, phase) == (0, "train")
        return trials(entry, [0.0, 1.0] * 4), 120

    bridge._draw = draw
    await bridge.rollout_fn(entry, bridge.pool.task(entry), 8, ENDPOINT)
    audit = summarize([tmp_path / "generated_task_audit.jsonl"])["rewind"]
    assert audit["generated"] == audit["admitted"] == audit["would_b1_admit"] == 1


async def test_async_offline_proposer_calibration_holds_policy_stable_through_submit():
    published = asyncio.Event()

    async def submit(*args, **kwargs):
        published.set()

    loop = BudgetedLoop.__new__(BudgetedLoop)
    loop.policy_lock = asyncio.Lock()
    loop.trainer = SimpleNamespace(submit=submit)
    async with loop.policy_lock:
        update = asyncio.create_task(loop.submit_solver(object(), []))
        await asyncio.sleep(0)
        assert not published.is_set()
    await update
    assert published.is_set()
