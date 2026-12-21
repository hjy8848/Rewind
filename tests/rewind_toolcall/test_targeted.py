"""Targeted practice with a scripted Solver and Proposer (CPU only): the plumbing, not its benefit."""

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.rewind.schemas import StaircaseState
from autoenvscaling.rewind.training.staircase_pool import StaircaseConfig, StaircaseTaskPool
from autoenvscaling.rewind_pddl.solver.client import Completion
from autoenvscaling.rewind_toolcall.loop import ToolCallLoop, ToolCallPool, task_from_spec
from autoenvscaling.rewind_toolcall.oracle import build_task
from autoenvscaling.rewind_toolcall.proposer import Generator, Rejected
from autoenvscaling.rewind_toolcall.rollouts import Rollouts
from autoenvscaling.rewind_toolcall.solver import EpisodeConfig, call_text, run_episode
from autoenvscaling.rewind_toolcall.targeted import (
    ON_HOLD,
    Stuck,
    TargetedConfig,
    parse_diagnosis,
    with_hint,
)
from autoenvscaling.rewind_toolcall.train import load_config, load_targeted

from .helpers import Solver, Trainer, library, spec
from .test_loop import CONFIG, proposer_factory, read

DIAGNOSIS = {"did": "stops", "should": "reserve", "task_issue": False, "task_issue_reason": "",
             "cause": "Cause A", "trigger": "a", "hint": "Check what is still missing."}
FAST = TargetedConfig(enabled=True, scan_start=3, scan_interval=4, control_share=0.0, exercises=2,
                      slots_per_batch=1, groups_per_round=3, max_round_steps=12, control_steps=3)


class Proposer:
    """Answers each kind of prompt; the first `down` requests fail."""

    def __init__(self, diagnosis=DIAGNOSIS, down=0, verdict="keep"):
        self.diagnosis, self.down, self.verdict, self.prompts = diagnosis, down, verdict, []

    async def complete(self, messages, *, max_tokens, temperature, seed):
        prompt = messages[0]["content"]
        self.prompts.append(prompt)
        if len(self.prompts) <= self.down:
            raise RuntimeError("endpoint down")
        if prompt.startswith("You are auditing"):
            return Completion(json.dumps({"verdict": self.verdict, "defect": "unrequested_step", "reason": "R"}),
                              10, 10)
        if "<diagnosis>" in prompt:
            return Completion(f"<diagnosis>{json.dumps(self.diagnosis)}</diagnosis>", 10, 10)
        data = spec(len(self.prompts) + 10, title=f"Guide {len(self.prompts)} {seed}")
        body = {"servers": data["servers"], "instruction": data["instruction"][0]["content"],
                "initial_state": data["initial"], "calls": data["calls"]}
        if "stuck_steps" in prompt:
            body["stuck_steps"] = [2, 2]
        return Completion("<task>" + json.dumps(body) + "</task>", 10, 10)


def stuck_at_two(task_id, k, seed):
    """Pool tasks 0-2 are cliffs: they fail from steps 0 and 1 except one time in sixteen, and always succeed
    once step 2 is done. Exercises are solved one time in four, and always once step 2 is done. The other pool
    tasks are ordinary: half of their attempts succeed. A reminder solves a cliff."""
    if "+hint" in task_id:
        return seed % 8 == 0
    if "targeted-" in task_id:
        return k < 2 and seed % 4 != 0
    if task_id.startswith("test/") and int(task_id[5:]) > 2:
        return seed % 2 == 0
    return k < 2 and seed % 16 != 0


def make(out, *, steps, targeted=FAST, proposer=None, trainer=None, fails=stuck_at_two, tasks=9):
    specs = [spec(i) for i in range(tasks)]
    cfg, _, proposer_config, _ = load_config(CONFIG, "targeted", steps=steps)
    cfg = replace(cfg, pool_capacity=tasks, envs_per_batch=3, max_envs_tried=tasks, generation_interval=1000)
    out.mkdir(parents=True, exist_ok=True)
    ledger = BudgetLedger(out / "budget.jsonl", "test", 10.0, gpus=1)
    pool = ToolCallPool(cfg.pool_capacity, library(), {s["task_id"]: s for s in specs})
    solver = Solver(lambda: [*pool._tasks.values(), *loop.targeted.tasks.values(), *checking], fails)
    checking = Checked(out)

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def solver_factory(_endpoint):
        yield solver
    proposer = proposer or Proposer()
    generate = Generator(out, proposer_config, client_factory=proposer_factory(proposer))
    loop = ToolCallLoop(cfg, pool, trainer or Trainer(), Rollouts(out / "rollouts.jsonl", ledger), ledger, out,
                        client_factory=solver_factory, generate=generate, targeted=targeted)
    checking.loop = loop
    return loop, specs


class Checked:
    """Candidates still being checked and parents with a reminder, for the scripted Solver to look up."""

    def __init__(self, _out):
        self.loop = None

    def __iter__(self):
        from autoenvscaling.rewind_toolcall.oracle import build_task
        for record in self.loop.targeted.records.values():
            for candidate in record.candidates:
                yield build_task(self.loop.pool.data, candidate["spec"])
            if record.status == "hinting":
                parent = self.loop.targeted.parent(record)
                yield replace(with_hint(parent, record.diagnosis["hint"]), task_id=parent.task_id + "+hint")


async def run(loop, specs):
    await loop.run(specs, task_factory=task_from_spec)


def events(out, name):
    return [row for row in read(out / "targeted_events.jsonl") if row["event"] == name]


def test_only_the_new_arm_turns_it_on():
    assert load_targeted(CONFIG, "targeted").enabled and not load_targeted(CONFIG, "ours").enabled
    cfg, *_ = load_config(CONFIG, "targeted")
    old, *_ = load_config(CONFIG, "b2")
    assert cfg == old and cfg.mode == "rewind" and not cfg.bottleneck.enabled


def test_perfect_probe_moves_back_only_when_asked():
    for commit, expected in ((False, 2), (True, 1)):
        state = StaircaseState(task_id="t", n_steps=3, startable_k=[0, 1, 2], k_star=2, initial_k_star=2,
                               pending_probe_k=1)
        StaircaseTaskPool(StaircaseConfig(commit_perfect_probe=commit)).update_after_group(state, 1, 1, False, [1.0] * 8)
        assert state.k_star == expected


def test_diagnosis_must_be_complete_and_its_hint_may_not_give_the_step_away():
    calls = [{"name": "Library-get_book", "arguments": {"book_id": "B-177", "options": {"tags": ["Atlas"]}}}]

    def parse(**change):
        return parse_diagnosis(f"<diagnosis>{json.dumps(DIAGNOSIS | change)}</diagnosis>", calls)
    assert parse()["cause"] == "Cause A" and parse(task_issue=True, hint="")["task_issue"]
    for change in ({"cause": ""}, {"hint": None}, {"hint": "Use get_book first."}, {"hint": "Look at b-177."},
                   {"hint": "Open the atlas."}):
        with pytest.raises(Rejected):
            parse(**change)
    for text in ("nothing", "<diagnosis>{}</diagnosis>", "<diagnosis>[]</diagnosis>"):
        with pytest.raises(Rejected):
            parse_diagnosis(text)


async def test_whole_cycle_keeps_the_parent_out_of_training(tmp_path):
    proposer, trainer = Proposer(), Trainer()
    loop, specs = make(tmp_path, steps=30, proposer=proposer, trainer=trainer)
    await run(loop, specs)
    found, retests = events(tmp_path, "found"), events(tmp_path, "retest")
    assert found and retests
    assert all((row["k_b"], row["k_star"]) == (1, 2) for row in found)
    # From discovery to its last retest a parent is in no training batch.
    for row in found:
        last = [r["step"] for r in retests if r["id"] == row["id"]]
        end = max(last) if last else loop.cfg.total_steps
        for step, (rows, _) in enumerate(trainer.batches, 1):
            if row["step"] < step <= end:
                assert all(r["group_id"].rsplit("@k", 1)[0] != row["task_id"] for r in rows)
    # The diagnosis sees both kinds of attempts. The tested cause reaches the author, the reminder no one else.
    first = next(p for p in proposer.prompts if "Find out WHY" in p)
    assert "Failed attempts" in first and "Successful attempts" in first
    written = [p for p in proposer.prompts if "stuck_steps" in p]
    assert written and all("Cause: Cause A" in p for p in written)
    assert all(row["helped"] for row in events(tmp_path, "hint_tried"))
    assert "Reminder:" not in json.dumps([rows for rows, _ in trainer.batches], default=str)
    # Whoever passes goes on from just before the stuck step, whoever does not leaves.
    for record in loop.targeted.records.values():
        if record.status in ("passed", "failed"):
            assert loop.pool.entries[record.task_id].status == ("active" if record.status == "passed" else "retired")
    # Exercises start from step 0, and retest attempts are not trained on.
    practice = [r for rows, _ in trainer.batches for r in rows if "targeted-" in r["group_id"]]
    assert practice and {r["metadata"]["k"] for r in practice} == {0}
    trained = {r["trajectory_id"] for rows, _ in trainer.batches for r in rows}
    tested = {r["trajectory"]["trajectory_id"] for r in read(tmp_path / "rollouts.jsonl")
              if r["scope"].startswith(("retest", "scan", "check", "hint"))}
    assert tested and not trained & tested
    summary = json.loads((tmp_path / "targeted_summary.json").read_text())
    assert summary["treated"]["groups_trained"] == len({r["group_id"] for r in practice})


async def test_batch_size_stays_the_same(tmp_path):
    trainer = Trainer()
    loop, specs = make(tmp_path, steps=20, trainer=trainer)
    await run(loop, specs)
    sizes = [len({r["group_id"] for r in rows}) for rows, _ in trainer.batches]
    assert max(sizes) <= loop.cfg.envs_per_batch


async def test_control_tasks_get_no_exercises_but_are_retested(tmp_path):
    loop, specs = make(tmp_path, steps=20, targeted=replace(FAST, control_share=1.0))
    await run(loop, specs)
    retests = events(tmp_path, "retest")
    assert retests and all(r["group"] == "control" for r in retests)
    assert len({r["id"] for r in retests}) == len(retests)  # once each
    assert not events(tmp_path, "exercise_checked")


def test_control_tasks_are_retested_with_the_practised_tasks_of_their_scan(tmp_path):
    loop, _ = make(tmp_path, steps=200)
    practice = loop.targeted

    def stuck(name, group, status, found=20, exercises=("x",), retests=()):
        record = Stuck(name, name, 1, 2, found, 0, 16, [], [], group=group, status=status, round_step=found,
                       exercises=list(exercises), retests=list(retests))
        practice.records[name] = record
        return record
    control = stuck("control", "control", "practising", exercises=())
    empty = stuck("no exercise passed", "treated", "practising", exercises=())
    first, second = stuck("a", "treated", "practising"), stuck("b", "treated", "queued")
    stuck("c", "treated", "authoring", exercises=())
    stuck("other scan", "treated", "passed", found=60, retests=[{}])
    loop.step = 100
    assert not practice.retest_due(control) and not practice.retest_due(empty)
    first.retests.append({})
    assert not practice.retest_due(control)  # one of three
    second.retests.append({})
    assert practice.retest_due(control) and practice.retest_due(empty)
    alone = stuck("alone", "control", "practising", found=99, exercises=())
    assert not practice.retest_due(alone)
    loop.step = 99 + practice.cfg.control_steps
    assert practice.retest_due(alone)


@pytest.mark.parametrize("good_at, status", [(0, "hinted"), (1, "hinted"), (None, "cause_unknown")])
async def test_a_cause_is_accepted_only_if_its_reminder_helps(tmp_path, good_at, status):
    class Guessing(Proposer):
        async def complete(self, messages, **kwargs):
            if "<diagnosis>" in messages[0]["content"]:
                second = "Name a different one" in messages[0]["content"]
                self.diagnosis = DIAGNOSIS | {"cause": f"guess {int(second)}", "hint": f"reminder {int(second)}"}
            return await super().complete(messages, **kwargs)

    def fails(task_id, k, seed):
        if "+hint" in task_id:
            record = next(r for r in loop.targeted.records.values() if r.task_id == task_id[:-5])
            return len(record.hints) != good_at
        return stuck_at_two(task_id, k, seed)
    proposer = Guessing()
    loop, specs = make(tmp_path, steps=14, proposer=proposer, fails=fails)
    await run(loop, specs)
    tried = {}
    for row in events(tmp_path, "hint_tried"):
        tried.setdefault(row["id"], []).append(row["helped"])
    expected = [False, False] if good_at is None else [False] * good_at + [True]
    assert tried and all(expected[:len(row)] == row for row in tried.values())
    assert any(row == expected for row in tried.values())
    written = [p for p in proposer.prompts if "stuck_steps" in p]
    if status == "cause_unknown":
        assert not written
        done = [r for r in loop.targeted.records.values() if len(r.hints) == 2]
        assert all(r.status == status and not r.group and loop.pool.entries[r.task_id].status == "retired"
                   for r in done)
    else:
        assert written and all(f"Cause: guess {good_at}" in p for p in written)


async def test_a_task_issue_leaves_without_exercises(tmp_path):
    loop, specs = make(tmp_path, steps=12, proposer=Proposer(DIAGNOSIS | {"task_issue": True}))
    await run(loop, specs)
    assert {r.status for r in loop.targeted.records.values()} == {"task_issue"}
    assert all(loop.pool.entries[r.task_id].status == "retired" for r in loop.targeted.records.values())
    assert not any(e.status == ON_HOLD for e in loop.pool.entries.values())


async def test_easy_exercises_are_rejected_with_the_measured_reason(tmp_path):
    def fails(task_id, k, seed):  # exercises are no problem at all, only the pool's tasks are
        return "targeted-" not in task_id and stuck_at_two(task_id, k, seed)
    proposer = Proposer()
    loop, specs = make(tmp_path, steps=20, proposer=proposer, fails=fails)
    await run(loop, specs)
    record = next(iter(loop.targeted.records.values()))
    assert not record.exercises and len(record.feedback["0"]) == loop.targeted.cfg.author_tries
    assert any("too easy: the agent alone succeeded 8/8" in p for p in proposer.prompts)
    assert record.group == "treated" and record.retests  # still counted on the treated side


@pytest.mark.parametrize("alone, helped, reason", [
    (0, 8, "too hard"), (1, 8, None), (4, 8, None), (5, 8, "too easy"), (1, 5, "wrong difficulty"),
    (4, 6, "wrong difficulty"), (3, 6, None)])
async def test_an_exercise_is_a_step_and_not_another_cliff(tmp_path, alone, helped, reason):
    loop, _ = make(tmp_path, steps=1)
    practice, wins = loop.targeted, {0: alone, 2: helped}

    async def draw(_task, k, n, _client, _scope):
        return [SimpleNamespace(reward=float(i < wins[k])) for i in range(n)]
    practice.draw = draw
    candidate = {"sample": 0, "spec": spec(5) | {"task_id": "targeted-x"}, "stuck": [2, 2]}
    record = Stuck("stuck-x", "test/0", 1, 2, 0, 0, 16, [], [], candidates=[candidate])
    practice.records[record.id] = record
    await practice.check(record, candidate, None)
    if reason:
        assert not record.exercises and record.feedback["0"][0].startswith(reason)
    else:
        assert len(record.exercises) == 1 and not record.feedback


@pytest.mark.parametrize("down", [1, 20])
async def test_endpoint_trouble_costs_no_stuck_task(tmp_path, down):
    loop, specs = make(tmp_path, steps=16, proposer=Proposer(down=down))
    await run(loop, specs)
    assert any("endpoint down" in row.get("error", "") for row in read(tmp_path / "targeted_calls.jsonl"))
    assert not any(r.status == "diagnosis_failed" for r in loop.targeted.records.values())
    assert any(r.exercises for r in loop.targeted.records.values())


async def test_restart_continues_the_same_records(tmp_path):
    trainer = Trainer()
    loop, specs = make(tmp_path, steps=9, trainer=trainer)
    await run(loop, specs)
    before = {i: (r.status, r.round, r.round_trained) for i, r in loop.targeted.records.items()}
    assert before
    again, specs = make(tmp_path, steps=24, trainer=trainer)
    assert {i: (r.status, r.round, r.round_trained) for i, r in again.targeted.records.items()} == before
    await run(again, specs)
    assert again.step == 24


async def test_nothing_asks_for_a_model_after_the_last_update(tmp_path):
    class Closing(Trainer):
        async def acquire(self):
            assert len(self.updates) < 10, "the worker is gone after its last update"
            return await super().acquire()
    loop, specs = make(tmp_path, steps=10, trainer=Closing())
    await asyncio.wait_for(run(loop, specs), 60)
    assert loop.step == 10 and not loop.targeted.jobs


async def test_waiting_tasks_enter_before_ordinary_synthesis(tmp_path):
    """Run 4 keeps only part of the initial tasks in play: the rest wait and none is lost."""
    loop, specs = make(tmp_path, steps=1, tasks=9)
    loop.pool.capacity = 4
    await run(loop, specs)
    assert len(loop.pool.entries) == 9 and len(loop.pool.active()) == 4 and loop.pool.open_slots() == 0
    loop.pool.retire(loop.pool.active()[0].task_id)
    loop.pool.promote()
    assert len(loop.pool.active()) == 4 and loop.pool.open_slots() == 0


@pytest.mark.parametrize("works_from, start", [(0, 0), (1, 1), (2, 2)])
async def test_a_scan_moves_the_start_to_the_earliest_that_works(tmp_path, works_from, start):
    """Half the attempts succeed from `works_from` on: not a stuck step, but a better start than step 3."""
    loop, specs = make(tmp_path, steps=0, fails=lambda task_id, k, seed: k < works_from or seed % 2 == 0, tasks=1)
    await run(loop, specs)
    entry, state = loop.pool.entries["test/0"], loop.pool.staircase["test/0"]
    entry.calibrated, entry.k0_rate, entry.searching_k, state.k_star = True, 0.0, True, 3
    loop.step, loop.cfg = 3, replace(loop.cfg, total_steps=30)
    async with loop.client_factory(None) as client:
        await loop.targeted.scan(client)
    assert (state.k_star, entry.searching_k, entry.status) == (start, False, "active")
    assert (entry.k0_rate > 0) == (works_from == 0)


async def test_a_scan_without_any_working_start_changes_nothing(tmp_path):
    loop, specs = make(tmp_path, steps=0, fails=lambda *_: True, tasks=1)
    await run(loop, specs)
    entry, state = loop.pool.entries["test/0"], loop.pool.staircase["test/0"]
    entry.calibrated, entry.k0_rate, state.k_star = True, 0.0, 2
    loop.step, loop.cfg = 3, replace(loop.cfg, total_steps=30)
    async with loop.client_factory(None) as client:
        await loop.targeted.scan(client)
    assert state.k_star == 2 and events(tmp_path, "scan")[-1]["starts"] == {"no start works": 1}


async def test_surplus_groups_are_trained_up_to_the_cap(tmp_path):
    trainer = Trainer()
    loop, specs = make(tmp_path, steps=12, trainer=trainer)
    loop.cfg = replace(loop.cfg, max_groups_per_batch=5)  # envs_per_batch is 3
    await run(loop, specs)
    sizes = [len({r["group_id"] for r in rows}) for rows, _ in trainer.batches]
    assert 3 < max(sizes) <= 5


@pytest.mark.parametrize("credit, partial", [(True, 0.5), (False, 0.0)])
async def test_untouched_state_earns_credit_only_in_the_old_reward(credit, partial):
    class Calls:
        model = "scripted"

        def __init__(self, calls):
            self.left = list(calls)

        async def complete(self, messages, **_):
            text = call_text(self.left.pop(0)) if self.left else "Done."
            return Completion(text, 1, 1, prompt_token_ids=[1], response_token_ids=[1], finish_reason="stop")

    async def reward(task, calls):
        return (await run_episode(task, 0, Calls(calls), EpisodeConfig(credit_unchanged_state=credit), 1)).train_reward
    look_up = spec(1) | {"task_id": "read-only", "calls": spec(1)["calls"][:2]}
    look_up = build_task(library(), look_up)
    assert await reward(look_up, look_up.calls[:1]) == partial  # one look-up, then stop
    assert await reward(look_up, look_up.calls) == 1.0
    change = build_task(library(), spec(1))  # reserves a book and adds a note
    assert await reward(change, change.calls[2:]) == 0.5  # the right change without every look-up
    assert await reward(change, change.calls[:1]) == 0.0


async def test_audited_exercises_are_sent_back_before_anyone_tries_them(tmp_path):
    loop, specs = make(tmp_path, steps=16, proposer=Proposer(verdict="drop"))
    loop.targeted.config["audit"] = True
    await run(loop, specs)
    rejected = events(tmp_path, "exercise_rejected")
    assert rejected and all(r["reason"] == "audit: unrequested_step: R" for r in rejected)
    assert not events(tmp_path, "exercise_checked")
    assert not [r for r in read(tmp_path / "rollouts.jsonl") if r["scope"].startswith("check")]
