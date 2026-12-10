"""Deterministic renaming of the symbols visible to a planner."""

from dataclasses import dataclass
from hashlib import sha256
from random import Random
from string import ascii_lowercase

from .model import Action, Domain, GroundAction, Problem, State

_RESERVED = {"object", "define", "domain", "problem", "and", "or", "not", "when",
             "forall", "exists", "either", "imply", "increase", "assign", "true", "false"}


@dataclass(frozen=True)
class Symbols:
    actions: dict[str, str]
    predicates: dict[str, str]
    types: dict[str, str]
    objects: dict[str, str]


def build_symbols(domain: Domain, problem: Problem, seed: int, *, problem_id: str | None = None) -> Symbols:
    key = sha256(f"{domain.name}\0{problem_id or problem.name}\0{seed}".encode()).digest()
    rng = Random(int.from_bytes(key))
    used = _RESERVED | domain.actions.keys() | domain.predicates.keys()
    used = set(used) | domain.types.keys() | domain.constants.keys() | problem.objects.keys()

    def mapping(names):
        result = {}
        for name in sorted(names):
            while (symbol := "".join(rng.choices(ascii_lowercase, k=6))) in used:
                pass
            result[name] = symbol
            used.add(symbol)
        return result

    types = mapping(set(domain.types) - {"object"})
    types["object"] = "object"
    return Symbols(mapping(domain.actions), mapping(domain.predicates), types,
                   mapping(domain.constants | problem.objects))


def obfuscate_state(state: State, symbols: Symbols) -> State:
    return frozenset((symbols.predicates.get(name, name),
                      *(symbols.objects.get(arg, arg) for arg in args)) for name, *args in state)


def obfuscate_domain(domain: Domain, symbols: Symbols) -> Domain:
    actions = {
        symbols.actions[name]: Action(
            tuple((parameter, symbols.types[kind]) for parameter, kind in action.parameters),
            *(obfuscate_state(items, symbols) for items in
              (action.pre_pos, action.pre_neg, action.add, action.delete)),
        ) for name, action in domain.actions.items()
    }
    return Domain(domain.name, actions, {symbols.types[k]: symbols.types[v] if v else None
                                         for k, v in domain.types.items()},
                  {symbols.objects[k]: symbols.types[v] for k, v in domain.constants.items()},
                  {symbols.predicates[k]: tuple(symbols.types[t] for t in v)
                   for k, v in domain.predicates.items()}, "")


def obfuscate_problem(problem: Problem, symbols: Symbols) -> Problem:
    return Problem(problem.name, problem.domain_name,
                   {symbols.objects[k]: symbols.types[v] for k, v in problem.objects.items()},
                   *(obfuscate_state(items, symbols) for items in
                     (problem.init, problem.goal_pos, problem.goal_neg)))


def obfuscate_action(action: GroundAction, symbols: Symbols) -> GroundAction:
    return (symbols.actions[action[0]], *(symbols.objects[arg] for arg in action[1:]))


def deobfuscate_action(action: GroundAction, symbols: Symbols) -> GroundAction:
    actions = {value: key for key, value in symbols.actions.items()}
    objects = {value: key for key, value in symbols.objects.items()}
    return (actions.get(action[0], action[0]), *(objects.get(arg, arg) for arg in action[1:]))
