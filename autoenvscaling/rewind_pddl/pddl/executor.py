"""Applicability, state transition and goal checks for classical planning."""

from collections.abc import Iterable

from .model import Domain, Fact, GroundAction, Problem, State


def _ground(fact: Fact, bindings: dict[str, str]) -> Fact:
    name, *terms = fact
    return (name, *(bindings.get(term, term) for term in terms))


def _holds(state: State, fact: Fact) -> bool:
    return fact[1] == fact[2] if fact[0] == "=" else fact in state


class Executor:
    def __init__(self, domain: Domain, problem: Problem):
        self.domain = domain
        self.problem = problem
        self.objects = domain.constants | problem.objects

    def check(self, state: State, action: GroundAction) -> str | None:
        if not action or action[0] not in self.domain.actions:
            return f"unknown action: {' '.join(action) or '(empty)'}"
        name, *args = action
        schema = self.domain.actions[name]
        if len(args) != len(schema.parameters):
            return f"{name} expects {len(schema.parameters)} arguments, got {len(args)}"
        for arg, (_, expected) in zip(args, schema.parameters, strict=True):
            if arg not in self.objects:
                return f"unknown object: {arg}"
            actual = self.objects[arg]
            if not self.domain.is_subtype(actual, expected):
                return f"{arg} has type {actual}, expected {expected}"
        bindings = dict(zip((param for param, _ in schema.parameters), args, strict=True))
        for fact in sorted(schema.pre_pos):
            ground = _ground(fact, bindings)
            if not _holds(state, ground):
                return f"missing precondition: ({' '.join(ground)})"
        for fact in sorted(schema.pre_neg):
            ground = _ground(fact, bindings)
            if _holds(state, ground):
                return f"failed negative precondition: (not ({' '.join(ground)}))"
        return None

    def apply(self, state: State, action: GroundAction) -> State:
        if reason := self.check(state, action):
            raise ValueError(reason)
        schema = self.domain.actions[action[0]]
        bindings = dict(zip((param for param, _ in schema.parameters), action[1:], strict=True))
        deleted = {_ground(fact, bindings) for fact in schema.delete}
        accepted = {_ground(fact, bindings) for fact in schema.add}
        return (state - deleted) | accepted

    def goal_reached(self, state: State) -> bool:
        return all(_holds(state, fact) for fact in self.problem.goal_pos) and all(
            not _holds(state, fact) for fact in self.problem.goal_neg
        )

    def goal_fraction(self, state: State) -> float:
        positive, negative = self.problem.goal_pos, self.problem.goal_neg
        satisfied = sum(_holds(state, fact) for fact in positive)
        satisfied += sum(not _holds(state, fact) for fact in negative)
        return satisfied / (len(positive) + len(negative)) if positive or negative else 1.0

    def run(self, state: State, plan: Iterable[GroundAction]) -> State:
        for action in plan:
            state = self.apply(state, action)
        return state
