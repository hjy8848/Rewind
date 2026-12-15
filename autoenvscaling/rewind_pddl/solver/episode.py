"""Execute a binary-reward, stateless PDDL planning episode."""

import asyncio
import json
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from math import ceil
from random import Random
from typing import Literal

from autoenvscaling.trajectories.schema import SolverTrajectory, Turn

from .. import planner
from ..pddl import autoplanbench
from ..pddl.executor import Executor
from ..pddl.obfuscate import (
    build_symbols,
    deobfuscate_action,
    obfuscate_domain,
    obfuscate_problem,
    obfuscate_state,
)
from ..pddl.render import atom, rules
from ..rewind.task import PDDLTask
from .client import InferenceError
from .parse import parse_actions
from .prompt import system_prompt, user_prompt


@dataclass(frozen=True)
class EpisodeConfig:
    max_actions_per_turn: int = 1
    budget_factor: float = 2.0
    budget_cap: int = 0  # >0 caps the per-episode action budget; 0 keeps factor * remaining plan length
    max_tokens_per_turn: int = 2048
    temperature: float = 1.0
    deadend_check: bool = True
    deadend_check_every: int = 3
    obfuscate: bool = False
    thinking: bool = True
    executor: Literal["native", "autoplanbench"] = "native"
    stop: tuple[str, ...] = ()


@dataclass
class PDDLTrajectory:
    trajectory_id: str
    task_id: str
    model: str
    reward: float | None
    k: int
    start_state_hash: str
    n_actions: int = 0
    illegal_actions: int = 0
    outcome: str = "budget_exhausted"
    goal_fraction_end: float = 0.0
    turns: list[dict] = field(default_factory=list)

    def to_solver_trajectory(self) -> SolverTrajectory:
        turns = [Turn("user", turn["messages"][1]["content"]) for turn in self.turns]
        messages = []
        for prompt, turn in zip(turns, self.turns, strict=True):
            messages.extend((prompt, Turn("assistant", turn["messages"][2]["content"]),
                             Turn("tool", json.dumps(turn["feedback"]))))
        return SolverTrajectory(self.trajectory_id, self.task_id, self.model, turns=messages,
                                reward=self.reward)


def episode_budget(cfg: EpisodeConfig, remaining: int) -> int:
    budget = max(10, ceil(cfg.budget_factor * remaining))
    return min(budget, cfg.budget_cap) if cfg.budget_cap > 0 else budget


async def run_episode(task: PDDLTask, k: int, client, cfg: EpisodeConfig, seed: int, *,
                      symbol_seed: int | None = None, plan_check=None) -> PDDLTrajectory:
    state = task.state_at(k)
    if cfg.executor == "autoplanbench":
        with autoplanbench.open_environment(task.model, task.problem, state) as environment:
            return await _run_episode(task, k, client, cfg, seed, state, symbol_seed, plan_check, environment)
    if cfg.executor != "native":
        raise ValueError(f"Unknown PDDL executor: {cfg.executor}")
    return await _run_episode(task, k, client, cfg, seed, state, symbol_seed, plan_check, None)


async def _run_episode(task, k, client, cfg, seed, state, symbol_seed, plan_check, environment):
    executor = Executor(task.model, task.problem)
    digest = sha256(json.dumps(sorted(state)).encode()).hexdigest()
    result = PDDLTrajectory(f"{task.task_id}@k{k}@{seed}", task.task_id, client.model, 0.0, k, digest)
    mapping = (build_symbols(task.model, task.problem, seed if symbol_seed is None else symbol_seed,
                             problem_id=task.task_id)
               if cfg.obfuscate else None)
    visible_domain = obfuscate_domain(task.model, mapping) if mapping else task.model
    visible_problem = obfuscate_problem(task.problem, mapping) if mapping else task.problem
    system = system_prompt(rules(visible_domain), cfg.max_actions_per_turn)
    rng = Random(seed)
    budget = episode_budget(cfg, task.n_steps - k)
    recent: list[str] = []
    executed = 0
    reached = executor.goal_reached(state) if environment is None else environment.completed

    while budget > 0 and not reached:
        shown = obfuscate_state(state, mapping) if mapping else state
        prompt = [{"role": "system", "content": system},
                  {"role": "user", "content": user_prompt(visible_problem, shown, recent, budget)}]
        try:
            kwargs = {"thinking": cfg.thinking}
            if cfg.stop:
                kwargs["stop"] = cfg.stop
            answer = await client.complete(prompt, max_tokens=cfg.max_tokens_per_turn,
                                           temperature=cfg.temperature, seed=rng.randrange(2**31),
                                           **kwargs)
        except InferenceError:
            result.reward = None
            result.outcome = "infra_error"
            break
        actions, dropped = parse_actions(answer.text, min(cfg.max_actions_per_turn, budget))
        feedback: list[str] = []
        if not actions:
            feedback.append("no action found")
            budget -= 1
        for shown_action in actions:
            action = deobfuscate_action(shown_action, mapping) if mapping else shown_action
            # Invalid obfuscated names must not accidentally match a real symbol.
            if mapping and (shown_action[0] not in mapping.actions.values()
                            or any(arg not in mapping.objects.values() for arg in shown_action[1:])):
                reason = "unknown action or object"
            elif environment is None:
                reason = executor.check(state, action)
                if reason is None:
                    state = executor.apply(state, action)
                    reached = executor.goal_reached(state)
            else:
                state, reason, reached = await asyncio.to_thread(autoplanbench.step, environment, state, action)
            budget -= 1
            result.n_actions += 1
            if reason:
                result.illegal_actions += 1
                if mapping and reason != "unknown action or object":
                    # Report the legality against the names that appeared in the prompt.
                    reason = Executor(visible_domain, visible_problem).check(shown, shown_action) or "not applicable"
                feedback.append(f"{atom(shown_action)} illegal: {reason}")
                break
            shown = obfuscate_state(state, mapping) if mapping else state
            executed += 1
            feedback.append(f"{atom(shown_action)} executed")
            if reached:
                break
            if cfg.deadend_check and executed % cfg.deadend_check_every == 0:
                check = plan_check or planner.solve_from_state
                status = await asyncio.to_thread(check, task.model, task.problem, state)
                if status.status == "unsolvable":
                    result.outcome = "deadend"
                    break
        recent.extend(feedback)
        if dropped:
            feedback = [*feedback, f"ignored {dropped} action(s) beyond the turn limit"]
        raw_answer = f"<think>\n{answer.reasoning}\n</think>\n\n{answer.text}" if answer.reasoning else answer.text
        result.turns.append({"messages": [*prompt, {"role": "assistant", "content": raw_answer}],
                             "actions": actions, "feedback": feedback, "usage": asdict(answer),
                             "finish_reason": answer.finish_reason})
        if result.outcome == "deadend":
            break

    result.goal_fraction_end = executor.goal_fraction(state)
    if reached:
        result.reward, result.outcome = 1.0, "success"
    return result
