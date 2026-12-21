"""Ordinary synthesis that tries a task before admitting it, with a scripted Solver and Proposer (CPU only)."""

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

import pytest

from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.rewind_toolcall.loop import ToolCallLoop, ToolCallPool, task_from_spec
from autoenvscaling.rewind_toolcall.oracle import build_task
from autoenvscaling.rewind_toolcall.ordinary import SynthesisConfig
from autoenvscaling.rewind_toolcall.proposer import Generator, Rejected, parse_proposal
from autoenvscaling.rewind_toolcall.rollouts import Rollouts
from autoenvscaling.rewind_toolcall.targeted import with_hint
from autoenvscaling.rewind_toolcall.train import load_config, load_synthesis

from .helpers import Solver, Trainer, library, spec
from .test_loop import CONFIG, proposer_factory, read
from .test_targeted import FAST, Proposer, stuck_at_two

RUN4 = Path("cmd/rewind_toolcall/run4_targeted.toml")


def half(task_id, k, seed):
    return seed % 2 == 0


def new_tasks(fails):
    """`fails` for new tasks; pool tasks succeed half of the time."""
    return lambda task_id, k, seed: (fails if "generated" in task_id else half)(task_id, k, seed)


def make(out, *, steps, fails=half, arm="b2", targeted=None, proposer=None, trainer=None, tasks=6, capacity=9):
    specs = [spec(i) for i in range(tasks)]
    cfg, _, proposer_config, _ = load_config(CONFIG, arm, steps=steps)
    cfg = replace(cfg, pool_capacity=capacity, envs_per_batch=3, max_envs_tried=capacity, generation_interval=2)
    out.mkdir(parents=True, exist_ok=True)
    ledger = BudgetLedger(out / "budget.jsonl", "test", 10.0, gpus=1)
    pool = ToolCallPool(capacity, library(), {s["task_id"]: s for s in specs})

    def known():
        trying = [p.spec for p in loop.synthesis.open.values() if p.spec]
        practice = loop.targeted
        if practice:
            trying += [c["spec"] for r in practice.records.values() for c in r.candidates]
        hinted = [replace(with_hint(practice.parent(r), r.diagnosis["hint"]), task_id=r.task_id + "+hint")
                  for r in (practice.records.values() if practice else ()) if r.status == "hinting"]
        return [*pool._tasks.values(), *hinted, *(practice.tasks.values() if practice else ()),
                *(build_task(pool.data, s) for s in trying)]

    @asynccontextmanager
    async def solver_factory(_endpoint):
        yield Solver(known, fails)
    generate = Generator(out, proposer_config, client_factory=proposer_factory(proposer or Proposer()))
    loop = ToolCallLoop(cfg, pool, trainer or Trainer(), Rollouts(out / "rollouts.jsonl", ledger), ledger, out,
                        client_factory=solver_factory, generate=generate, targeted=targeted,
                        synthesis=SynthesisConfig(try_first=True))
    return loop, specs


async def run(loop, specs):
    await asyncio.wait_for(loop.run(specs, task_factory=task_from_spec), 120)


def generated(loop):
    return [e for e in loop.pool.entries.values() if e.assignment_id]


def test_run4_turns_it_on_and_the_old_config_does_not():
    assert load_synthesis(RUN4).try_first and not load_synthesis(CONFIG).try_first
    assert load_config(RUN4, "targeted")[0] == load_config(RUN4, "b2")[0]  # the arms differ only in practice


def test_the_old_bottlenecks_need_the_old_generator(tmp_path):
    with pytest.raises(ValueError, match="background Generator"):
        make(tmp_path, steps=1, arm="ours")


async def test_parents_were_tried_and_the_proposer_sees_their_results(tmp_path):
    proposer = Proposer()
    loop, specs = make(tmp_path, steps=12, proposer=proposer)
    await run(loop, specs)
    assert generated(loop) and all(e.calibrated for e in generated(loop))
    calibrated = {}
    for row in read(tmp_path / "online_calibration.jsonl"):
        calibrated.setdefault(row["task_id"], row["step"])
    for row in read(tmp_path / "generated_task_audit.jsonl"):
        if row["parent"].startswith("test/"):
            assert calibrated[row["parent"]] <= row["step"]
    assert all("% of its attempts" in p for p in proposer.prompts)
    tries = [r for r in read(tmp_path / "rollouts.jsonl") if r["scope"].startswith("try-")]
    assert tries and all(r["trajectory"]["k"] == 0 for r in tries)


async def test_untried_tasks_are_never_parents(tmp_path):
    loop, specs = make(tmp_path, steps=0)
    await run(loop, specs)
    loop.synthesis.choose_parents()
    assert loop.pool.open_slots() and not loop.synthesis.open
    loop.pool.entries["test/4"].calibrated = True
    loop.synthesis.choose_parents()
    assert {p.parent for p in loop.synthesis.open.values()} == {"test/4"}


async def test_too_easy_tasks_go_back_twice_and_are_then_dropped(tmp_path):
    proposer = Proposer()
    loop, specs = make(tmp_path, steps=20, proposer=proposer, fails=new_tasks(lambda *_: False))
    await run(loop, specs)
    assert not generated(loop)
    rows = {}
    for row in read(tmp_path / "generated_task_audit.jsonl"):
        assert row["failure"].startswith("too easy: the agent solved it 8/8")
        rows.setdefault(row["assignment_id"], []).append(row["revision"])
    assert max(map(len, rows.values())) == 3 and all(r == list(range(len(r))) for r in rows.values())
    assert any("rejected:\n- too easy: the agent solved it 8/8" in p for p in proposer.prompts)


@pytest.mark.parametrize("arm, kept", [("b2", True), ("b1", False)])
async def test_too_hard_tasks_start_in_the_middle_or_go_back_without_rewind(tmp_path, arm, kept):
    loop, specs = make(tmp_path, steps=12, arm=arm, fails=new_tasks(lambda task_id, k, seed: k == 0))
    await run(loop, specs)
    assert bool(generated(loop)) == kept
    assert all(loop.pool.staircase[e.task_id].initial_k_star > 0 for e in generated(loop))


async def test_new_tasks_get_half_of_the_vacancies(tmp_path):
    loop, specs = make(tmp_path, steps=0, tasks=20, capacity=8)
    await run(loop, specs)
    pool = loop.pool
    for _ in range(4):
        pool.retire(pool.active()[0].task_id)
        pool.promote()
    assert pool.open_slots() == pool.seats_for_new() == 2  # two of four seats went to waiting tasks
    for _ in range(10):  # no new task arrives: the pool does not run empty
        pool.retire(pool.active()[0].task_id)
        pool.promote()
    assert pool.open_slots() == 4
    for entry in pool.entries.values():
        entry.status = "retired" if entry.status == "reserve" else entry.status
    assert pool.seats_for_new() == pool.open_slots()


async def test_restart_keeps_open_proposals(tmp_path):
    trainer = Trainer()
    loop, specs = make(tmp_path, steps=5, trainer=trainer, fails=new_tasks(lambda *_: False))
    await run(loop, specs)
    before = loop.synthesis.dump()
    assert before["open"]
    again, specs = make(tmp_path, steps=14, trainer=trainer)
    assert again.synthesis.dump() == before
    await run(again, specs)
    assert again.step == 14 and generated(again)


async def test_endpoint_trouble_costs_no_proposal(tmp_path):
    loop, specs = make(tmp_path, steps=14, proposer=Proposer(down=12))
    await run(loop, specs)
    assert any("endpoint down" in row.get("error", "") for row in read(tmp_path / "ordinary_calls.jsonl"))
    assert generated(loop)


async def test_nothing_asks_for_a_model_after_the_last_update(tmp_path):
    class Closing(Trainer):
        async def acquire(self):
            assert len(self.updates) < 8, "the worker is gone after its last update"
            return await super().acquire()
    loop, specs = make(tmp_path, steps=8, trainer=Closing())
    await run(loop, specs)
    assert loop.step == 8 and not loop.synthesis.jobs


async def test_both_kinds_of_synthesis_run_side_by_side(tmp_path):
    def fails(task_id, k, seed):
        return half(task_id, k, seed) if "generated" in task_id else stuck_at_two(task_id, k, seed)
    trainer = Trainer()
    loop, specs = make(tmp_path, steps=24, arm="targeted", targeted=FAST, fails=fails, trainer=trainer)
    await run(loop, specs)
    trained = {r["group_id"] for rows, _ in trainer.batches for r in rows}
    assert any("targeted-" in g for g in trained) and any("generated-" in g for g in trained)


@pytest.mark.parametrize("change", [{"calls": "Library-get_book"}, {"calls": ["Library-get_book"]},
                                    {"calls": [{"name": "Library-get_book", "arguments": []}]},
                                    {"calls": [{"name": "Library-get_book", "arguments": {}, "masked_arguments": 1}]},
                                    {"servers": [["Library"]]}])
def test_a_malformed_task_is_sent_back_and_does_not_stop_the_job(change):
    data = spec(1)
    body = {"servers": data["servers"], "instruction": "x", "initial_state": data["initial"], "calls": data["calls"]}
    with pytest.raises(Rejected):
        parse_proposal("<task>" + json.dumps(body | change) + "</task>")


def test_the_audit_is_the_pool_audit_plus_the_results():
    from autoenvscaling.rewind_toolcall.audit import PROMPT, audit_prompt, parse_audit
    script = Path("analysis/run4_targeted_1.7b/audit_pool.py").read_text(encoding="utf-8")
    pool_prompt = script.split('PROMPT = """', 1)[1].split('"""', 1)[0]
    added = PROMPT.split("What each reference call returns")[1].split("CRITICAL CONTEXT")[0]
    assert PROMPT.replace("What each reference call returns" + added, "") == pool_prompt
    task = build_task(library(), spec(1))
    text = audit_prompt(task)
    assert all(result[:50] in text for result in task.results) and task.instruction[-1]["content"].strip() in text
    assert parse_audit('<think>x</think>{"verdict": "drop", "defect": "brittle_query", "reason": "r"}')["verdict"] == "drop"
    for junk in ("", "no json", "[1]", '{"verdict": "maybe"}'):
        assert parse_audit(junk)["verdict"] == "keep"


@pytest.mark.parametrize("verdict", ["keep", "drop"])
async def test_new_tasks_pass_the_audit_before_they_are_tried(tmp_path, verdict):
    proposer = Proposer(verdict=verdict)
    loop, specs = make(tmp_path, steps=12, proposer=proposer)
    loop.synthesis.config["audit"] = True
    await run(loop, specs)
    assert sum(p.startswith("You are auditing") for p in proposer.prompts)
    tries = [r for r in read(tmp_path / "rollouts.jsonl") if r["scope"].startswith("try-")]
    rows = read(tmp_path / "generated_task_audit.jsonl")
    if verdict == "keep":
        assert generated(loop) and tries
    else:
        assert not generated(loop) and not tries
        assert rows and all(r["failure"] == "audit: unrequested_step: R" and r["task_id"] for r in rows)
