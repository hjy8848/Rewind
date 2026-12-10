"""Classical planning types shared by the parser, executor and planner."""

from dataclasses import dataclass

type Fact = tuple[str, ...]
type State = frozenset[Fact]
type GroundAction = tuple[str, ...]
type Parameters = tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Action:
    parameters: Parameters
    pre_pos: State
    pre_neg: State
    add: State
    delete: State


@dataclass(frozen=True)
class Domain:
    name: str
    actions: dict[str, Action]
    types: dict[str, str | None]
    constants: dict[str, str]
    predicates: dict[str, tuple[str, ...]]
    source: str

    def is_subtype(self, actual: str, expected: str) -> bool:
        while actual is not None:
            if actual == expected:
                return True
            actual = self.types[actual]
        return False


@dataclass(frozen=True)
class Problem:
    name: str
    domain_name: str
    objects: dict[str, str]
    init: State
    goal_pos: State
    goal_neg: State
