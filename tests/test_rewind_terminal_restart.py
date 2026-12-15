import asyncio
from random import Random
from types import SimpleNamespace

import pytest

from autoenvscaling.calibration.solver import SolverEndpoint
from autoenvscaling.config import Settings
from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.rewind.oracle.step_parser import parse_task
from autoenvscaling.rewind.schemas import CalibrationResult
from autoenvscaling.rewind.training import rollout_fn
from autoenvscaling.rewind.training.staircase_pool import StaircaseTaskPool
from autoenvscaling.rewind.training.train import BudgetedLoop
from autoenvscaling.tasks import HarborTask
from autoenvscaling.trajectories.schema import SolverTrajectory


@pytest.mark.parametrize("accepted", [True, False])
async def test_online_seed_calibrates_only_when_sampled_and_reuses_matching_group(tmp_path, monkeypatch, accepted):
    path = tmp_path / "task"
    (path / "solution").mkdir(parents=True)
    (path / "solution/solve.sh").write_text("#!/bin/bash\n# STEP 1: write\necho ok > result\n")
    task = HarborTask(path)
    parsed = parse_task(task)
    pool = rollout_fn.RewindPool(tmp_path / "pool")
    entry = pool.admit(task, copy=False)
    bridge = rollout_fn.RolloutBridge(
        pool, StaircaseTaskPool(), mode="filter_only", settings=Settings(), runner=object(),
        ledger=BudgetLedger(tmp_path / "budget.jsonl", "test", 1), rng=Random(0),
        step=lambda: 2, policy_version=lambda: 1, journal=tmp_path / "groups.jsonl",
        base_max_turns=10, online_calibration=True,
    )
    bridge.tasks[entry.task_id] = parsed
    calls = []

    async def calibrate_once(_task, _parsed, solver, settings, **kwargs):
        calls.append(kwargs["policy_version"])
        kwargs["captured_trajectories"].extend(
            SolverTrajectory(str(i), task.task_id, solver.model, reward=float(i % 2))
            for i in range(8)
        )
        return CalibrationResult(task_id=parsed.task_id, mode="filter_only", admitted=accepted,
                                 k_star=0 if accepted else None, p0_mean=0.5, probes=[],
                                 total_cal_rollouts=8, policy_version=1,
                                 reject_reason=None if accepted else "unrecoverable")

    async def unexpected_draw(*args, **kwargs):
        pytest.fail("unexpected duplicate rollout")

    monkeypatch.setattr(rollout_fn, "calibrate", calibrate_once)
    monkeypatch.setattr(rollout_fn, "run_solver", unexpected_draw)
    endpoint = SolverEndpoint("http://localhost/v1", "test")
    assert await bridge.review_fn(entry, task, endpoint) == []
    assert calls == []
    rows = await bridge.rollout_fn(entry, task, 8, endpoint)
    assert calls == [1]
    assert len(rows) == (8 if accepted else 0)
    assert entry.status == ("active" if accepted else "retired")


async def test_async_proposer_calibration_can_hold_policy_stable_through_submit():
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
