"""PDDL tasks with a validated oracle plan and cached start states."""

from dataclasses import dataclass, field
from pathlib import Path

from ..pddl.executor import Executor
from ..pddl.model import Domain, GroundAction, Problem, State


@dataclass
class PDDLTask:
    task_id: str
    domain: str
    problem_path: Path
    model: Domain
    problem: Problem
    plan: list[GroundAction]
    depth: int = 0
    parent_bottleneck_id: str | None = None
    startable_k: list[int] = field(init=False)
    _states: list[State] = field(init=False, repr=False)

    def __post_init__(self):
        executor = Executor(self.model, self.problem)
        self._states = [self.problem.init]
        for action in self.plan:
            self._states.append(executor.apply(self._states[-1], action))
        if not self.plan or not executor.goal_reached(self._states[-1]):
            raise ValueError(f"{self.task_id}: oracle does not solve a nontrivial task")
        stride = max(1, round(self.n_steps / 10))
        self.startable_k = list(range(0, self.n_steps, stride))
        for k in self.startable_k:
            # Binary reward gives a zero baseline only when this start is not already solved.
            if executor.goal_reached(self._states[k]):
                raise ValueError(f"{self.task_id}: oracle start {k} already satisfies the goal")
        self.startable_k = [k for k in self.startable_k if executor.goal_reached(
            executor.run(self._states[k], self.plan[k:])
        )]
        if 0 not in self.startable_k:
            raise ValueError(f"{self.task_id}: oracle failed from k=0")

    @property
    def n_steps(self) -> int:
        return len(self.plan)

    def state_at(self, k: int) -> State:
        if not 0 <= k <= self.n_steps:
            raise ValueError(f"Invalid start: {k}")
        return self._states[k]
