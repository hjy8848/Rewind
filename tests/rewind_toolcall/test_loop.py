"""The four arms through the shared REWIND loop with a scripted Solver and Proposer (CPU only).

These check the plumbing: admission, start search, bottleneck states, synthesis, training rows and
restarts. They say nothing about whether RL improves a real model.
"""

import json
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

import pytest

from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.rewind_pddl.solver.client import Completion
from autoenvscaling.rewind_toolcall.loop import ARMS, ToolCallLoop, ToolCallPool, task_from_spec
from autoenvscaling.rewind_toolcall.proposer import Generator
from autoenvscaling.rewind_toolcall.rollouts import Rollouts
from autoenvscaling.rewind_toolcall.train import load_config

from .helpers import Solver, Trainer, library, spec

CONFIG = Path(__file__).resolve().parents[2] / "cmd" / "rewind_toolcall" / "base.toml"


def proposal_text(data):
    return "<task>" + json.dumps({"servers": data["servers"], "instruction": data["instruction"][0]["content"],
                                  "initial_state": data["initial"], "calls": data["calls"]}) + "</task>"


class Proposer:
    """Writes a fresh, valid variation of the synthetic task for every request."""

    def __init__(self):
        self.prompts = []

    async def complete(self, messages, *, max_tokens, temperature, seed):
        self.prompts.append(messages[0]["content"])
        index = len(self.prompts) + 10
        return Completion(proposal_text(spec(index, title=f"Coastal Field Guide number {index} ({seed})")),
                          10, 10)


def proposer_factory(proposer):
    @asynccontextmanager
    async def factory():
        yield proposer
    return factory


def half(task_id, k, seed):
    return seed % 2 == 0


def hard_prefix(task_id, k, seed):
    """Reliable from step 2 on, almost never from steps 0 and 1: a bottleneck below step 2."""
    return seed % 8 == 0 if k >= 2 else seed % 16 != 0


def make_loop(out, arm, fails, *, steps, specs, proposer=None, trainer=None, **overrides):
    cfg, _, proposer_config, synthesis = load_config(CONFIG, arm, steps=steps)
    cfg = replace(cfg, pool_capacity=len(specs), envs_per_batch=2, max_envs_tried=len(specs),
                  generation_interval=1, review_interval=2, **overrides)
    out.mkdir(parents=True, exist_ok=True)
    ledger = BudgetLedger(out / "budget.jsonl", "test", 10.0, gpus=1)
    pool = ToolCallPool(cfg.pool_capacity, library(), {s["task_id"]: s for s in specs},
                        extra_capacity=cfg.bottleneck.extra_capacity)
    solver = Solver(lambda: pool._tasks.values(), fails)

    @asynccontextmanager
    async def solver_factory(_endpoint):
        yield solver

    generate = None
    if synthesis:
        generate = Generator(out, proposer_config, client_factory=proposer_factory(proposer or Proposer()))
    loop = ToolCallLoop(cfg, pool, trainer or Trainer(), Rollouts(out / "rollouts.jsonl", ledger), ledger,
                        out, client_factory=solver_factory, generate=generate)
    return loop, solver


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_arms_differ_only_in_the_intended_switches():
    loaded = {arm: load_config(CONFIG, arm) for arm in ARMS}
    assert {a: (c.mode, c.bottleneck.enabled, s) for a, (c, _, _, s) in loaded.items()} == {
        "static": ("b1", False, False), "b1": ("b1", False, True),
        "b2": ("rewind", False, True), "ours": ("bottleneck", True, True),
        "targeted": ("rewind", False, True)}
    shared = [replace(c, mode="", bottleneck=replace(c.bottleneck, enabled=False),
                      staircase=replace(c.staircase, commit_perfect_probe=False)) for c, *_ in loaded.values()]
    assert all(c == shared[0] for c in shared)
    assert all(row[1:3] == loaded["static"][1:3] for row in loaded.values())


@pytest.mark.parametrize("arm", ["static", "b1"])
async def test_filter_arms_train_from_step_zero_only(tmp_path, arm):
    specs = [spec(i) for i in range(4)]
    trainer = Trainer()
    loop, _ = make_loop(tmp_path, arm, half, steps=4, specs=specs, trainer=trainer)
    await loop.run(specs, task_factory=task_from_spec)
    assert loop.step == 4 and len(trainer.batches) == 4
    assert {row["metadata"]["k"] for rows, _ in trainer.batches for row in rows} == {0}


async def test_rewind_moves_the_start_and_trains_there(tmp_path):
    specs = [spec(i) for i in range(4)]
    trainer = Trainer()
    loop, _ = make_loop(tmp_path, "b2", hard_prefix, steps=6, specs=specs, trainer=trainer)
    await loop.run(specs, task_factory=task_from_spec)
    calibration = read(tmp_path / "online_calibration.jsonl")
    assert any(row["verdict"] == "searching_k" for row in calibration)
    assert any(row["metadata"]["k"] > 0 for rows, _ in trainer.batches for row in rows)
    assert not (tmp_path / "bottleneck_events.jsonl").exists()


async def test_bottleneck_arm_synthesizes_trains_and_retests(tmp_path):
    specs = [spec(i) for i in range(4)]
    proposer, trainer = Proposer(), Trainer()
    loop, _ = make_loop(tmp_path, "ours", hard_prefix, steps=40, specs=specs, proposer=proposer,
                        trainer=trainer)
    await loop.run(specs, task_factory=task_from_spec)
    events = [row["event"] for row in read(tmp_path / "bottleneck_events.jsonl")]
    for event in ("triggered", "generation_started", "exercise_result", "retest_scheduled"):
        assert event in events
    audit = read(tmp_path / "generated_task_audit.jsonl")
    assert any(row.get("bottleneck_id") and row.get("failure") is None for row in audit)
    exercise = next(p for p in proposer.prompts if "fails when it" in p)
    assert "Failed attempts from step" in exercise and "Library-get_book" in exercise
    generated = [t for t in loop.pool._tasks.values() if t.parent_bottleneck_id]
    assert generated and all(t.depth == 1 and t.startable_k[0] == 0 for t in generated)


async def test_ordinary_synthesis_fills_retired_slots(tmp_path):
    specs = [spec(i) for i in range(4)]
    loop, _ = make_loop(tmp_path, "b1", lambda task_id, k, seed: task_id == "test/0" or seed % 2 == 0,
                        steps=5, specs=specs)
    await loop.run(specs, task_factory=task_from_spec)
    assert loop.pool.entries["test/0"].status == "retired"  # never solved from step 0
    assert any(task_id.startswith("toolcall/generated-") for task_id in loop.pool.entries)


async def test_restart_resumes_from_the_saved_pool(tmp_path):
    specs = [spec(i) for i in range(4)]
    trainer = Trainer()
    first, _ = make_loop(tmp_path, "ours", hard_prefix, steps=12, specs=specs, trainer=trainer)
    await first.run(specs, task_factory=task_from_spec)
    second, _ = make_loop(tmp_path, "ours", hard_prefix, steps=16, specs=specs, trainer=trainer)
    assert second.step == 12 and set(second.pool.entries) == set(first.pool.entries)
    assert second.pool.staircase == first.pool.staircase
    await second.run(specs, task_factory=task_from_spec)
    assert second.step == 16 and len(trainer.updates) == 16

    failures = [f for entry in second.pool.entries.values() for f in entry.recent_failures]
    assert failures and all(f["turns"] == [] and f["messages"][0]["role"] == "assistant" for f in failures)
    saved = read(tmp_path / "rollouts.jsonl")
    assert len(second.rollouts._offsets) == len(saved)
    assert second.rollouts._saved(saved[-1]["key"]).task_id == saved[-1]["trajectory"]["task_id"]

    changed = [spec(0, title="A different request")] + specs[1:]
    with pytest.raises(ValueError, match="initial task table changed"):
        make_loop(tmp_path, "ours", hard_prefix, steps=16, specs=changed, trainer=trainer)
