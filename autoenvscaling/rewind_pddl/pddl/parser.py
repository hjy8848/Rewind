"""Translate AI-Planning/pddl syntax trees to checked STRIPS planning types."""

from pathlib import Path

from lark.exceptions import LarkError
from pddl.exceptions import PDDLError
from pddl.logic.base import And, Not
from pddl.logic.predicates import EqualTo, Predicate
from pddl.parser.domain import DomainParser
from pddl.parser.problem import ProblemParser
from pddl.requirements import Requirements

from .model import Action, Domain, Problem, State

_REQUIREMENTS = {
    Requirements.STRIPS, Requirements.TYPING, Requirements.NEG_PRECONDITION,
    Requirements.EQUALITY,
}


def _requirements(requirements):
    if unsupported := requirements - _REQUIREMENTS:
        names = ", ".join(sorted(f":{requirement.value}" for requirement in unsupported))
        raise ValueError(f"Unsupported PDDL requirements: {names}")


def _typed_terms(terms) -> dict[str, str]:
    result = {}
    for term in terms:
        if len(term.type_tags) > 1:
            raise ValueError(f"Unsupported union type for {term}")
        name = str(term)
        if name in result:
            raise ValueError(f"Duplicate declaration for {name}")
        result[name] = next(iter(term.type_tags), "object")
    return result


def _literals(formula) -> tuple[State, State]:
    if formula is None:
        return frozenset(), frozenset()
    operands = formula.operands if isinstance(formula, And) else (formula,)
    positive, negative = set(), set()
    for literal in operands:
        negated = isinstance(literal, Not)
        atom = literal.argument if negated else literal
        if isinstance(atom, Predicate):
            fact = (atom.name, *map(str, atom.terms))
        elif isinstance(atom, EqualTo):
            fact = ("=", str(atom.left), str(atom.right))
        else:
            raise TypeError(f"Unsupported PDDL formula: {literal}")
        (negative if negated else positive).add(fact)
    return frozenset(positive), frozenset(negative)


def _validate_facts(domain: Domain, facts: State, terms: dict[str, str]) -> None:
    for name, *args in sorted(facts):
        signature = ("object", "object") if name == "=" else domain.predicates.get(name)
        if signature is None:
            raise ValueError(f"Unknown predicate {name}")
        if len(args) != len(signature):
            raise ValueError(f"Predicate {name} expects {len(signature)} arguments, got {len(args)}")
        for term, expected in zip(args, signature, strict=True):
            if term not in terms:
                raise ValueError(f"Unknown term {term} in {name}")
            if not domain.is_subtype(terms[term], expected):
                raise ValueError(f"{term} in {name} has type {terms[term]}, expected {expected}")


def _model_domain(source: str) -> Domain:
    syntax = DomainParser()(source.lower())
    _requirements(syntax.requirements)
    types = {"object": None}
    types.update({name: parent or "object" for name, parent in syntax.types.items() if name != "object"})
    for start in types:
        seen = set()
        node = start
        while node is not None:
            if node in seen or node not in types:
                raise ValueError(f"Invalid PDDL type hierarchy at {node}")
            seen.add(node)
            node = types[node]
    constants = _typed_terms(syntax.constants)
    predicates = {p.name: tuple(_typed_terms(p.terms).values()) for p in syntax.predicates}
    domain = Domain(syntax.name, {}, types, constants, predicates, source)
    for action in syntax.actions:
        parameters = _typed_terms(action.parameters)
        unknown = (set(constants.values()) | set(parameters.values())) - types.keys()
        if unknown:
            raise ValueError(f"Unknown types: {', '.join(sorted(unknown))}")
        pre_pos, pre_neg = _literals(action.precondition)
        add, delete = _literals(action.effect)
        if any(fact[0] == "=" for fact in add | delete):
            raise ValueError(f"Equality is immutable in action {action.name}")
        _validate_facts(domain, pre_pos | pre_neg | add | delete, constants | parameters)
        domain.actions[action.name] = Action(tuple(parameters.items()), pre_pos, pre_neg, add, delete)
    return domain


def parse_domain(path: Path) -> Domain:
    try:
        return _model_domain(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"{path}: {exc}") from exc


def parse_problem_text(source: str, domain: Domain) -> Problem:
    try:
        syntax = ProblemParser()(source.lower())
    except (LarkError, PDDLError) as error:
        raise ValueError(str(error)) from error
    _requirements(syntax.requirements)
    if syntax.domain_name != domain.name:
        raise ValueError(f"Problem refers to {syntax.domain_name}, expected {domain.name}")
    if syntax.metric is not None:
        raise ValueError("Unsupported PDDL metric")
    objects = _typed_terms(syntax.objects)
    if duplicate := objects.keys() & domain.constants.keys():
        raise ValueError(f"Objects redeclare domain constants: {', '.join(sorted(duplicate))}")
    if unknown := set(objects.values()) - domain.types.keys():
        raise ValueError(f"Unknown types: {', '.join(sorted(unknown))}")
    init, init_neg = _literals(And(*syntax.init))
    if init & init_neg or any(fact[0] == "=" for fact in init | init_neg):
        raise ValueError("Invalid initial literals")
    goal_pos, goal_neg = _literals(syntax.goal)
    _validate_facts(domain, init | init_neg | goal_pos | goal_neg, domain.constants | objects)
    return Problem(syntax.name, domain.name, objects, init, goal_pos, goal_neg)


def parse_problem(path: Path, domain: Domain) -> Problem:
    try:
        return parse_problem_text(Path(path).read_text(encoding="utf-8"), domain)
    except Exception as exc:
        raise ValueError(f"{path}: {exc}") from exc
