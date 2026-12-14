"""Unit tests for fair first-group k=0 online calibration, search termination, and solver stop/finish_reason."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("pddl")

from autoenvscaling.pool import ACTIVE, RESERVE, RETIRED
from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.rewind_pddl.rewind.loop import LoopConfig, PDDLLoop
from autoenvscaling.rewind_pddl.rewind.pool import PDDLPool
from autoenvscaling.rewind_pddl.solver.client import Client, Completion
from autoenvscaling.rewind_pddl.solver.episode import EpisodeConfig, PDDLTrajectory


def _fake_task(task_id: str, n_steps: int = 12):
    return SimpleNamespace(
        task_id=task_id,
        domain="spanner",
        problem_path=Path(f"{task_id}.pddl"),
        model=None,
        problem=None,
        plan=[("walk", "a", "b")] * n_steps,
        n_steps=n_steps,
        startable_k=list(range(n_steps)),
        depth=0,
        parent_bottleneck_id=None,
    )


def _trial(task_id: str, k: int, reward: float, i: int) -> PDDLTrajectory:
    return PDDLTrajectory(
        f"{task_id}@k{k}@{i}", task_id, "mock", reward, k, "state",
        turns=[{"messages": [{"role": r, "content": str(i)} for r in ("system", "user", "assistant")],
                "feedback": []}],
    )


class ScriptedRollouts:
    """Return scripted reward lists keyed by (task_id, k) or a callable."""

    def __init__(self, resolver):
        self.resolver = resolver
        self.calls: list[tuple[str, int, int]] = []

    async def draw(self, task, k, count, client, cfg, *, phase, seed, scope):
        self.calls.append((task.task_id, k, count))
        rewards = self.resolver(task.task_id, k, count)
        return [_trial(task.task_id, k, r, i) for i, r in enumerate(rewards)]


class DummyTrainer:
    async def acquire(self):
        return SimpleNamespace(endpoint=SimpleNamespace(base_url="http://mock", model="mock", api_key_env=""))

    async def close(self):
        pass


@asynccontextmanager
async def _dummy_client(_endpoint):
    yield SimpleNamespace(model="mock")


def _make_loop(tmp_path: Path, mode: str, rollouts: ScriptedRollouts, *, capacity: int = 2) -> PDDLLoop:
    out = tmp_path / mode
    out.mkdir(parents=True, exist_ok=True)
    cfg = LoopConfig(
        mode=mode,
        pool_capacity=capacity,
        envs_per_batch=1,
        group_size=8,
        max_envs_tried=1,
        online_calibration=True,
        episode=EpisodeConfig(deadend_check=False),
    )
    ledger = BudgetLedger(out / "budget.jsonl", f"test-{mode}", 10.0, gpus=1)
    pool = PDDLPool(capacity, tmp_path)
    return PDDLLoop(cfg, pool, DummyTrainer(), rollouts, ledger, out, client_factory=_dummy_client)


async def test_all_three_modes_run_identical_first_group_at_k0_and_log_would_b1_admit(tmp_path):
    """B1, REWIND, and Bottleneck all run k=0 on the first group and log would_b1_admit."""
    for mode in ("b1", "rewind", "bottleneck"):
        rollouts = ScriptedRollouts(lambda tid, k, n: [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        loop = _make_loop(tmp_path, mode, rollouts, capacity=1)
        task = _fake_task("spanner/gen-1", n_steps=10)
        asg = SimpleNamespace(assignment_id="ordinary-16-0")
        loop.pool.admit(task, loop.online_admission(task), assignment=asg, calibrated=False)

        groups = await loop.collect(SimpleNamespace(model="mock"), step=1)
        assert rollouts.calls == [("spanner/gen-1", 0, 8)]
        assert len(groups) == 1  # group had variance and is used for training immediately
        entry = loop.pool.entries["spanner/gen-1"]
        assert entry.calibrated is True
        assert entry.would_b1_admit is True
        assert entry.status == ACTIVE
        assert loop.pool.staircase["spanner/gen-1"].k_star == 0

        cal_rows = [json.loads(l) for l in (loop.out / "online_calibration.jsonl").read_text().splitlines()]
        assert len(cal_rows) == 1
        assert cal_rows[0]["task_id"] == "spanner/gen-1"
        assert cal_rows[0]["k0_mean"] == 0.5
        assert cal_rows[0]["would_b1_admit"] is True
        assert cal_rows[0]["mode"] == mode

        audit_rows = [json.loads(l) for l in (loop.out / "generated_task_audit.jsonl").read_text().splitlines()]
        assert len(audit_rows) == 1
        assert audit_rows[0]["would_b1_admit"] is True
        assert audit_rows[0]["mode"] == mode


async def test_b1_retires_too_easy_and_too_hard_and_promotes_reserve(tmp_path):
    """B1 retires >75% and <25% on first k=0 group, promotes from RESERVE, and preserves would_b1_admit."""
    script = {
        "spanner/easy": [1.0] * 7 + [0.0],   # 87.5% -> too_easy (still has variance -> trains!)
        "spanner/hard": [0.0] * 8,           # 0.0%  -> too_hard
        "spanner/backup": [1.0] * 4 + [0.0] * 4,
    }
    rollouts = ScriptedRollouts(lambda tid, k, n: script[tid])
    loop = _make_loop(tmp_path, "b1", rollouts, capacity=1)
    for tid in ("spanner/easy", "spanner/hard", "spanner/backup"):
        t = _fake_task(tid, n_steps=8)
        loop.pool.admit(t, loop.online_admission(t), calibrated=False)
    assert loop.pool.entries["spanner/easy"].status == ACTIVE
    assert loop.pool.entries["spanner/hard"].status == RESERVE
    assert loop.pool.entries["spanner/backup"].status == RESERVE

    # Step 1: spanner/easy -> 7/8 (>75%), retired, spanner/hard promoted, group still trained!
    groups1 = await loop.collect(SimpleNamespace(model="mock"), step=1)
    assert len(groups1) == 1
    assert loop.pool.entries["spanner/easy"].status == RETIRED
    assert loop.pool.entries["spanner/easy"].would_b1_admit is False
    assert loop.pool.entries["spanner/hard"].status == ACTIVE

    # Step 2: spanner/hard -> 0/8 (<25%), retired under B1, spanner/backup promoted!
    groups2 = await loop.collect(SimpleNamespace(model="mock"), step=2)
    assert len(groups2) == 0
    assert loop.pool.entries["spanner/hard"].status == RETIRED
    assert loop.pool.entries["spanner/hard"].would_b1_admit is False
    assert loop.pool.entries["spanner/backup"].status == ACTIVE

    cal_rows = [json.loads(l) for l in (loop.out / "online_calibration.jsonl").read_text().splitlines()]
    assert [(r["task_id"], r["verdict"], r["would_b1_admit"], r["retired"]) for r in cal_rows] == [
        ("spanner/easy", "too_easy", False, True),
        ("spanner/hard", "too_hard", False, True),
    ]


async def test_rewind_finds_start_within_4_groups_and_stops_jumping_after_first_success(tmp_path):
    """REWIND binary-searches k* only while searching_k=True; after first success, 0/8 does NOT jump."""
    call_idx = {"n": 0}

    def resolver(tid, k, n):
        call_idx["n"] += 1
        # Call 1 (k=0): 0/8 -> enters searching_k, jumps to k=6 (midpoint of 1..11)
        # Call 2 (k=6): 0/8 -> jumps to k=9 (midpoint of 7..11)
        # Call 3 (k=9): 3/8 -> first success! exits searching_k permanently
        # Call 4 (k=9): 0/8 -> must NOT auto-jump k_star!
        if call_idx["n"] == 3:
            return [1.0, 1.0, 1.0] + [0.0] * 5
        return [0.0] * 8

    rollouts = ScriptedRollouts(resolver)
    loop = _make_loop(tmp_path, "rewind", rollouts, capacity=1)
    t = _fake_task("spanner/mid", n_steps=12)
    loop.pool.admit(t, loop.online_admission(t), calibrated=False)

    # Step 1: k=0 -> 0/8
    await loop.collect(SimpleNamespace(model="mock"), step=1)
    entry = loop.pool.entries["spanner/mid"]
    state = loop.pool.staircase["spanner/mid"]
    assert entry.would_b1_admit is False
    assert entry.searching_k is True
    assert state.k_star == 6

    # Step 2: k=6 -> 0/8 -> jumps to midpoint of [7, 8, 9, 10, 11] = 9
    await loop.collect(SimpleNamespace(model="mock"), step=2)
    assert entry.searching_k is True
    assert entry.search_groups == 1
    assert state.k_star == 9

    # Step 3: k=9 -> 3/8 -> exits searching_k permanently!
    groups3 = await loop.collect(SimpleNamespace(model="mock"), step=3)
    assert len(groups3) == 1
    assert entry.searching_k is False
    assert state.k_star == 9

    # Step 4: k=9 -> 0/8 -> must NOT auto-jump!
    await loop.collect(SimpleNamespace(model="mock"), step=4)
    assert entry.status == ACTIVE
    assert entry.searching_k is False
    assert state.k_star == 9


async def test_rewind_retires_unrecoverable_on_last_start_or_after_4_search_groups(tmp_path):
    """REWIND retires unrecoverable tasks when last start is 0/8 or after 4 search groups with 0/8."""
    rollouts = ScriptedRollouts(lambda tid, k, n: [0.0] * 8)
    loop = _make_loop(tmp_path, "rewind", rollouts, capacity=1)
    # Task with 40 steps: takes >4 halvings to reach the end, so 4-group cap triggers first
    t_long = _fake_task("spanner/long_fail", n_steps=40)
    # Task with 3 steps: startable_k=[0,1,2], k=0 -> k=2 (last start!) -> retires immediately on 1st search group
    t_short = _fake_task("spanner/short_fail", n_steps=3)
    t_backup = _fake_task("spanner/backup", n_steps=6)
    for t in (t_long, t_short, t_backup):
        loop.pool.admit(t, loop.online_admission(t), calibrated=False)

    # t_long: 1 k=0 group + 4 search groups = 5 groups total -> retired unrecoverable, t_short promoted!
    for s in range(1, 6):
        await loop.collect(SimpleNamespace(model="mock"), step=s)
    assert loop.pool.entries["spanner/long_fail"].status == RETIRED
    assert loop.pool.entries["spanner/long_fail"].search_groups == 4
    assert loop.pool.entries["spanner/short_fail"].status == ACTIVE

    # t_short: step 6 (k=0 -> k=2, which is last start), step 7 (k=2 -> 0/8, no easier starts -> retired!)
    await loop.collect(SimpleNamespace(model="mock"), step=6)
    assert loop.pool.staircase["spanner/short_fail"].k_star == 2
    await loop.collect(SimpleNamespace(model="mock"), step=7)
    assert loop.pool.entries["spanner/short_fail"].status == RETIRED
    assert loop.pool.entries["spanner/backup"].status == ACTIVE


async def test_client_stop_reattaches_actions_tag_and_records_finish_reason():
    """Client passes stop sequences, reattaches stripped </actions>, and records finish_reason."""
    sent = []

    class FakeHTTP:
        async def post(self, url, json):
            sent.append(json)
            if len(sent) == 1:
                payload = {
                    "choices": [{"message": {"content": "<actions>(walk a b)"},
                                 "finish_reason": "stop", "stop_reason": "</actions>"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }
            else:
                payload = {
                    "choices": [{"message": {"content": "still thinking..."},
                                 "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 1024},
                }
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: payload)

        async def aclose(self):
            pass

    client = Client("http://mock", "mock")
    client._http = FakeHTTP()
    c1 = await client.complete([{"role": "user", "content": "hi"}], max_tokens=1024,
                               temperature=0.0, seed=1, thinking=False, stop=("</actions>",))
    assert sent[0]["stop"] == ["</actions>"]
    assert c1.text == "<actions>(walk a b)</actions>"
    assert c1.finish_reason == "stop"

    c2 = await client.complete([{"role": "user", "content": "hi"}], max_tokens=1024,
                               temperature=0.0, seed=2, thinking=False, stop=("</actions>",))
    assert c2.finish_reason == "length"
