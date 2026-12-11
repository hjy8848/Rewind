"""Exercise the migration using local PDDL and fake inference and training."""

from contextlib import asynccontextmanager
from dataclasses import replace
from os import environ
from types import SimpleNamespace

import pytest

pytest.importorskip("pddl")

from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.rewind.training.bottleneck import BottleneckConfig
from autoenvscaling.rewind_pddl import planner
from autoenvscaling.rewind_pddl.generation.exercises import segment_solves
from autoenvscaling.rewind_pddl.generation.proposer import admission_instruction, ordinary_prompt
from autoenvscaling.rewind_pddl.pddl.executor import Executor
from autoenvscaling.rewind_pddl.pddl.obfuscate import (
    build_symbols,
    deobfuscate_action,
    obfuscate_action,
    obfuscate_domain,
    obfuscate_problem,
)
from autoenvscaling.rewind_pddl.pddl.parser import parse_domain, parse_problem
from autoenvscaling.rewind_pddl.rewind.calibrate import Calibration, calibrate
from autoenvscaling.rewind_pddl.rewind.groups import make_group
from autoenvscaling.rewind_pddl.rewind.loop import LoopConfig, PDDLLoop
from autoenvscaling.rewind_pddl.rewind.pool import PDDLPool
from autoenvscaling.rewind_pddl.rewind.task import PDDLTask
from autoenvscaling.rewind_pddl.solver.client import Completion, InferenceError
from autoenvscaling.rewind_pddl.solver.episode import EpisodeConfig, PDDLTrajectory, run_episode
from autoenvscaling.trajectories.schema import Assignment


@pytest.fixture
def task(tmp_path):
    root = tmp_path / "simple"
    root.mkdir()
    domain_path = root / "domain.pddl"
    domain_path.write_text("""(define (domain path)
      (:requirements :strips :typing)
      (:types spot)
      (:predicates (at ?s - spot) (road ?a ?b - spot))
      (:action move
        :parameters (?a ?b - spot)
        :precondition (and (at ?a) (road ?a ?b))
        :effect (and (not (at ?a)) (at ?b))))""")
    problem_path = root / "task.pddl"
    problem_path.write_text("""(define (problem demo) (:domain path)
      (:objects a b c - spot)
      (:init (at a) (road a b) (road b c))
      (:goal (at c)))""")
    domain = parse_domain(domain_path)
    return PDDLTask("simple/demo", "simple", problem_path, domain, parse_problem(problem_path, domain),
                    [("move", "a", "b"), ("move", "b", "c")])


class FakeClient:
    model = "mock"

    def __init__(self, answers):
        self.answers = iter(answers)
        self.prompts = []

    async def complete(self, messages, **kwargs):
        self.prompts.append(messages)
        answer = next(self.answers)
        if isinstance(answer, Exception):
            raise answer
        return Completion(answer)


def trial(task, k, reward, i):
    return PDDLTrajectory(f"{task.task_id}-{i}", task.task_id, "mock", reward, k, "state",
                          turns=[{"messages": [{"role": role, "content": str(i)}
                                               for role in ("system", "user", "assistant")],
                                  "feedback": []}])


async def test_episode_starts_and_stateless_turns(task):
    cfg = EpisodeConfig(deadend_check=False)
    first = FakeClient(["<actions>(move a b)</actions>", "<actions>(move b c)</actions>"])
    solution = await run_episode(task, 0, first, cfg, 1)
    second = FakeClient(["<actions>(move b c)</actions>"])
    suffix = await run_episode(task, 1, second, cfg, 1)
    assert (solution.reward, suffix.reward) == (1.0, 1.0)
    assert solution.n_actions == 2 and suffix.n_actions == 1
    assert first.prompts[0][0] == first.prompts[1][0] == second.prompts[0][0]
    assert all([m["role"] for m in prompt] == ["system", "user"] for prompt in first.prompts)
    assert "executed" in first.prompts[1][1]["content"]
    assert "Recent actions (oldest first):\nnone" in second.prompts[0][1]["content"]


async def test_autoplanbench_episode_from_oracle_state(task):
    if not environ.get("VAL"):
        pytest.skip("Set VAL to the AutoPlanBench validator directory")
    pytest.importorskip("llm_planning.raw_pddl_input.raw_pddl_env")
    cfg = EpisodeConfig(executor="autoplanbench", deadend_check=False)
    client = FakeClient(["<actions>(move a b)</actions>", "<actions>(move b c)</actions>"])
    episode = await run_episode(task, 1, client, cfg, 1)
    assert (episode.reward, episode.n_actions, episode.illegal_actions) == (1.0, 2, 1)
    assert "(at b)" in client.prompts[0][1]["content"]
    assert "(move a b) illegal" in client.prompts[1][1]["content"]


@pytest.mark.parametrize(("answers", "outcome", "reward"), [
    (["bad formatting"] * 10, "budget_exhausted", 0.0),
    (["<actions>(move c a)</actions>"] * 10, "budget_exhausted", 0.0),
    ([InferenceError("503")], "infra_error", None),
    (["<actions>(move a b)</actions>"], "deadend", 0.0),
])
async def test_episode_accounting(task, answers, outcome, reward):
    cfg = EpisodeConfig(deadend_check_every=1)
    result = await run_episode(task, 0, FakeClient(answers), cfg, 4,
                               plan_check=lambda *args: planner.PlanResult("unsolvable"))
    assert (result.outcome, result.reward) == (outcome, reward)
    if answers[0] == "bad formatting":
        assert result.turns[0]["feedback"] == ["no action found"]
    if answers[0] == "<actions>(move c a)</actions>":
        assert result.illegal_actions == 10


def test_obfuscation_preserves_plan(task):
    symbols = build_symbols(task.model, task.problem, 17)
    assert symbols == build_symbols(task.model, task.problem, 17)
    renamed = obfuscate_problem(task.problem, symbols)
    executor = Executor(obfuscate_domain(task.model, symbols), renamed)
    plan = [obfuscate_action(action, symbols) for action in task.plan]
    assert executor.goal_reached(executor.run(renamed.init, plan))
    assert [deobfuscate_action(a, symbols) for a in plan] == task.plan


async def test_calibration_search_and_group(task):
    calls = []

    async def draw(k, n, phase):
        calls.append((k, n, phase))
        return [trial(task, k, float(i % 2) if k == 1 else 0.0, i) for i in range(n)]

    assert not (await calibrate(task, draw, mode="b1", policy_version=0)).admitted
    calls.clear()
    result = await calibrate(task, draw, mode="rewind", policy_version=0)
    assert result.k_star == 1 and not result.would_b1_admit
    assert calls == [(0, 4, "initial"), (1, 4, "initial"), (1, 4, "confirm")]
    group = make_group(task.task_id, 1, 1, result.first_group)
    assert len(group.samples) == 8 and group.mean_reward == 0.5
    assert {sample.advantage for sample in group.samples} == {-0.5, 0.5}
    assert make_group(task.task_id, 0, 1, await draw(0, 4, "initial")) is None


class Trainer:
    def __init__(self):
        self.receipt = None

    async def acquire(self):
        return SimpleNamespace(update_index=self.receipt["update_index"] + 1 if self.receipt else 0,
                               endpoint="fake")

    async def recover_update(self, _):
        return self.receipt

    async def submit(self, handle, groups, *, role):
        self.receipt = {"update_index": handle.update_index, "step": self.solver_step,
                            "group_ids": [group.group_id for group in groups]}

    def confirmed_update(self, _):
        return self.receipt

    async def close(self):
        pass


async def test_fake_three_steps_with_resume(task, tmp_path):
    class RolloutService:
        async def draw(self, task, k, n, client, cfg, **kwargs):
            return [trial(task, k, float(i % 2), i) for i in range(n)]

    @asynccontextmanager
    async def client(_):
        yield None

    trainer = Trainer()
    configs = LoopConfig(mode="b1", envs_per_batch=1, group_size=4, total_steps=1)
    ledger = BudgetLedger(tmp_path / "budget.jsonl", "test", 1)
    pool = PDDLPool(1, tmp_path)
    pool.admit(task, Calibration(0, "admitted", True, [], [], 0))
    first = PDDLLoop(configs, pool, trainer, RolloutService(), ledger, tmp_path, client_factory=client)
    first.initialized = True
    await first.run()
    submit = trainer.submit

    async def interrupted(*args, **kwargs):
        await submit(*args, **kwargs)
        raise RuntimeError("controller interrupted before reading receipt")

    trainer.submit = interrupted
    extended = replace(configs, total_steps=3)
    second = PDDLLoop(extended, PDDLPool(1, tmp_path), trainer, RolloutService(),
                      ledger, tmp_path, client_factory=client)
    with pytest.raises(RuntimeError, match="controller interrupted"):
        await second.run()
    trainer.submit = submit
    resumed = PDDLLoop(extended, PDDLPool(1, tmp_path), trainer, RolloutService(),
                       ledger, tmp_path, client_factory=client)
    await resumed.run()
    assert resumed.step == 3
    assert len(resumed.pool.staircase[task.task_id].history) == 3
    assert len((tmp_path / "training.jsonl").read_text().splitlines()) == 3


def test_generation_prompt_and_copy_check(task):
    assignment = Assignment("a", task.task_id, 0.0, extra={"k_b": 0, "k_star": 2})
    assert segment_solves(task, task, assignment)
    b1 = ordinary_prompt(task, assignment, "b1", [])
    rw = ordinary_prompt(task, assignment, "rewind", [])
    assert b1.replace(admission_instruction("b1"), admission_instruction("rewind")) == rw


async def test_bottleneck_uses_confirmed_pddl_group_ids(task, tmp_path):
    from autoenvscaling.rewind.schemas import ProbeStat

    pool = PDDLPool(1, tmp_path, extra_capacity=1)
    admitted = Calibration(1, "admitted", False, [], [], 0)
    pool.admit(task, admitted)
    cfg = LoopConfig(mode="bottleneck", bottleneck=BottleneckConfig(
        enabled=True, min_probe_groups=1, exercises_per_bottleneck=1, retest_after_groups=1,
    ))
    loop = PDDLLoop(cfg, pool, Trainer(), None, BudgetLedger(tmp_path / "budget.jsonl", "test", 1), tmp_path)
    state = pool.staircase[task.task_id]
    loop.staircase.update_after_group(state, 0, 1, True, [1.0])
    state.probe_stats[0] = ProbeStat(groups=1, rollouts=1, full_successes=0)
    loop.bottleneck.observe_probe(state, 0, [trial(task, 0, 0.0, 1).to_solver_trajectory()])
    [assignment] = loop.bottleneck.take_pending(1)
    assert assignment.domain == "pddl"
    exercise = replace(task, task_id="simple/exercise", depth=1,
                       parent_bottleneck_id=assignment.assignment_id)
    pool.admit(exercise, admitted, assignment=assignment)
    loop.bottleneck.on_exercise_result(assignment.assignment_id, exercise.task_id, True, sample=0, step=0)
    loop.accept({"update_index": 0, "step": 1, "group_ids": ["simple/exercise@k1@s1"]})
    assert loop.bottleneck.records[assignment.assignment_id].status == "retesting"
    assert state.pending_probe_k == 0
    loop.staircase.update_after_group(state, 2, 0, False, [0.0, 1.0])
    loop.bottleneck.on_parent_probe(state, 0, state.k_star == 0, step=1)
    assert loop.bottleneck.records[assignment.assignment_id].status == "unlocked"


async def test_candidate_validation_keeps_holdout_protection(task, tmp_path, monkeypatch):
    import json

    from autoenvscaling.rewind_pddl.data.manifest import canonical_hash
    from autoenvscaling.rewind_pddl.generation.validate import Rejected, Validation

    (tmp_path / "manifest.jsonl").write_text(json.dumps({
        "domain": "simple", "split": "test", "difficulty": "medium",
        "canonical_hash": canonical_hash(task.problem), "n_objects": 10,
    }) + "\n")
    validator = Validation(tmp_path, {"solve_timeout_s": 60, "plan_len_min": 1, "plan_len_max": 5})
    pool = PDDLPool(4, tmp_path)
    with pytest.raises(Rejected, match="Invalid PDDL"):
        await validator.check("not PDDL", task, pool, task_id="x", output=tmp_path / "x")
    original = task.problem_path.read_text()
    with pytest.raises(Rejected, match="held-out"):
        await validator.check(original, task, pool, task_id="x", output=tmp_path / "x")
    monkeypatch.setattr(planner, "solve", lambda *args, **kwargs: [("move", "b", "c")])
    candidate = await validator.check(original.replace("(at a)", "(at b)"), task, pool,
                                      task_id="x", output=tmp_path / "x")
    assert candidate.n_steps == 1
