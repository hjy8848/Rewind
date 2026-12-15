"""Short-task table, deterministic pool order, parallel collection and the action-budget cap."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("pddl")

from autoenvscaling.pool import ACTIVE, RESERVE
from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.rewind_pddl.rewind.loop import LoopConfig, PDDLLoop
from autoenvscaling.rewind_pddl.rewind.pool import PDDLPool
from autoenvscaling.rewind_pddl.runtime import load_task_table, make_task_from_row
from autoenvscaling.rewind_pddl.solver.episode import EpisodeConfig, episode_budget

from test_online_calibration import DummyTrainer, ScriptedRollouts, _dummy_client, _fake_task


def _loop(tmp_path, *, capacity, per_batch, tried, parallel, mode="rewind"):
    cfg = LoopConfig(mode=mode, pool_capacity=capacity, envs_per_batch=per_batch, group_size=8,
                     max_envs_tried=tried, online_calibration=True, parallel_collect=parallel,
                     episode=EpisodeConfig(deadend_check=False))
    ledger = BudgetLedger(tmp_path / "budget.jsonl", "test-short", 10.0, gpus=1)
    return PDDLLoop(cfg, PDDLPool(capacity, tmp_path), DummyTrainer(), ScriptedRollouts(
        lambda tid, k, n: [1.0] * 4 + [0.0] * 4), ledger, tmp_path, client_factory=_dummy_client)


def test_budget_cap_only_lowers_the_budget():
    cfg = EpisodeConfig(budget_factor=2.0, budget_cap=64)
    assert episode_budget(cfg, 5) == 10          # floor of 10 is unchanged
    assert episode_budget(cfg, 20) == 40         # below the cap: unchanged
    assert episode_budget(cfg, 790) == 64        # long reference plan: capped
    assert episode_budget(EpisodeConfig(budget_factor=2.0), 790) == 1580  # cap off = old behaviour


async def test_initialize_admits_in_entry_order_whatever_finishes_first(tmp_path):
    loop = _loop(tmp_path, capacity=3, per_batch=1, tried=1, parallel=False)
    names = [f"spanner/easy/p{i:02d}" for i in range(6)]

    async def factory(_root, name, _ledger):
        await asyncio.sleep((len(names) - names.index(name)) * 0.01)  # later entries finish first
        return _fake_task(name)

    await loop.initialize(names, SimpleNamespace(model="mock"), task_factory=factory, concurrency=6)
    assert list(loop.pool.entries) == names
    assert [e.status for e in loop.pool.entries.values()] == [ACTIVE] * 3 + [RESERVE] * 3


async def test_parallel_collect_runs_all_envs_but_settles_only_the_first_batch(tmp_path):
    loop = _loop(tmp_path, capacity=4, per_batch=1, tried=3, parallel=True)
    for i in range(4):
        task = _fake_task(f"spanner/easy/p{i}", n_steps=10)
        loop.pool.admit(task, loop.online_admission(task), calibrated=False)
        loop.pool.cached[task.task_id] = (0, [])

    groups = await loop.collect(SimpleNamespace(model="mock"), step=1)
    assert len(groups) == 1
    assert len(loop.rollouts.calls) == 3                         # all 3 sampled envs were rolled out
    settled = [e for e in loop.pool.entries.values() if e.exposures]
    assert len(settled) == 1 and settled[0].calibrated
    dropped = [t for t, _, _ in loop.rollouts.calls if t != settled[0].task_id]
    assert len(dropped) == 2
    for task_id in dropped:                                       # no state change, cache kept
        assert not loop.pool.entries[task_id].calibrated
        assert task_id in loop.pool.cached
    rows = (tmp_path / "online_calibration.jsonl").read_text().splitlines()
    assert len(rows) == 1


async def test_serial_collect_is_unchanged_without_parallel_flag(tmp_path):
    loop = _loop(tmp_path, capacity=4, per_batch=1, tried=3, parallel=False)
    for i in range(4):
        task = _fake_task(f"spanner/easy/p{i}", n_steps=10)
        loop.pool.admit(task, loop.online_admission(task), calibrated=False)
    groups = await loop.collect(SimpleNamespace(model="mock"), step=1)
    assert len(groups) == 1 and len(loop.rollouts.calls) == 1


async def test_task_table_rejects_stale_or_foreign_rows(tmp_path):
    root = tmp_path / "pddl"
    (root / "spanner" / "train").mkdir(parents=True)
    (root / "spanner" / "test").mkdir(parents=True)
    (root / "spanner" / "train" / "p01.pddl").write_text("(define (problem p))")
    (root / "spanner" / "test" / "p01.pddl").write_text("(define (problem p))")
    row = {"task_id": "spanner/easy/p01", "domain": "spanner", "path": "spanner/train/p01.pddl",
           "sha256": "0" * 64, "plan": [["walk", "a", "b"]]}
    with pytest.raises(ValueError, match="hash mismatch"):
        await make_task_from_row(root, row)
    with pytest.raises(ValueError, match="not a train problem"):
        await make_task_from_row(root, {**row, "path": "spanner/test/p01.pddl"})

    table = tmp_path / "t.jsonl"
    table.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="Duplicate"):
        load_task_table(table)
