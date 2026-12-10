"""Render state and action schemas without domain-specific instructions."""

from .model import Domain, Fact, State


def atom(fact: Fact) -> str:
    return "(" + " ".join(fact) + ")"


def facts(positive: State, negative: State = frozenset()) -> str:
    return "\n".join([*(atom(item) for item in sorted(positive)),
                      *(f"(not {atom(item)})" for item in sorted(negative))])


def rules(domain: Domain) -> str:
    return "\n".join(
        f"(:action {name}\n"
        f"  :parameters ({' '.join(f'{param} - {kind}' for param, kind in action.parameters)})\n"
        f"  :precondition (and {' '.join(facts(action.pre_pos, action.pre_neg).splitlines())})\n"
        f"  :effect (and {' '.join(facts(action.add, action.delete).splitlines())}))"
        for name, action in sorted(domain.actions.items())
    )
