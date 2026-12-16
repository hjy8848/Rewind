"""Binary reward, kept separate from the environment so it can be swapped.

The default, `calls_and_state`, needs both:
  1. every remaining reference call was made successfully (any order; extra calls allowed; arguments
     listed in `masked_arguments` are free; numbers compare with a small tolerance, as in EnvFactory);
  2. the final state of every task server equals the state the reference solution produces.
Doing nothing fails (1), because a legal start always leaves at least one reference call.
"""

import math


def _same(left, right) -> bool:
    if left == right:
        return True
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(left, right, rel_tol=1e-6)
    return False


def call_matches(made: dict, reference: dict) -> bool:
    if made.get("name") != reference.get("name"):
        return False
    arguments = made.get("arguments") or {}
    masked = set(reference.get("masked_arguments") or ())
    return all(key in masked or (key in arguments and _same(arguments[key], value))
               for key, value in (reference.get("arguments") or {}).items())


def calls_covered(made: list[dict], required: list[dict]) -> bool:
    """Can every required call be paired with its own made call? (bipartite matching)"""
    owner: dict[int, int] = {}

    def assign(index, seen):
        for other, call in enumerate(made):
            if other in seen or not call_matches(call, required[index]):
                continue
            seen.add(other)
            if other not in owner or assign(owner[other], seen):
                owner[other] = index
                return True
        return False

    return all(assign(index, set()) for index in range(len(required)))


def calls_and_state(task, k: int, made: list[dict], state: dict) -> dict:
    """`made` holds the successful calls of this episode (the reference prefix is not included)."""
    calls_ok = calls_covered(made, task.calls[k:])
    state_ok = state == task.expected
    return {"reward": float(calls_ok and state_ok), "calls_ok": calls_ok, "state_ok": state_ok}


VERIFIERS = {"calls_and_state": calls_and_state}
