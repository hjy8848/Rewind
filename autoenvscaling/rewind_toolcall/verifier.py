"""Binary reward, kept separate from the environment so it can be swapped.

The default, `calls_and_state`, needs both:
  1. every remaining reference call was made successfully (any order; extra calls allowed; arguments
     listed in `masked_arguments` are free; numbers compare with a small tolerance, as in EnvFactory);
  2. the final state of every task server equals the state the reference solution produces.
Doing nothing fails (1), because a legal start always leaves at least one reference call.

Two things are not held against the Solver:
  * free wording: a note, title, message or search phrase that the task never spells out cannot be
    reproduced word for word. It must be non-empty, keep the numbers, emails and links it took from
    the task, and share some words with the reference; the expected state is then the reference
    replayed with the Solver's wording. This is a lexical check, not a judgement of meaning.
  * extra look-ups: read-only calls beyond the reference are replayed too, since some tools record them.
"""

import math
import re

# Argument names whose value may be composed by the model rather than copied from the task.
WORDING_ARGUMENTS = frozenset({
    "body", "body_html", "comment", "comment_content", "content", "description", "keywords", "message",
    "notes", "q", "query", "subject", "summary", "text", "title",
})
_READ_ONLY = re.compile(r"(ticktick_)?(get|list|search|view|find|read|lookup|show|query|fetch|retrieve)(_|$)")
_FACT = re.compile(r"https?://[^\s\"'<>)\]]+|[\w.+-]+@[\w-]+(?:\.[\w-]+)+|\d+(?:[.,:/-]\d+)*")
_WORD = re.compile(r"[^\W_㐀-鿿]{3,}")
_CJK = re.compile(r"[㐀-鿿]{2,}")
_STOPWORDS = frozenset("and are but can for from has have our per that the their this was were will with you your".split())
# Share of the reference's words that the Solver's wording must also use. Deliberately low.
OVERLAP = 0.2


def normalized(text: str) -> str:
    return " ".join(text.lower().split())


def facts(text: str) -> set[str]:
    """Numbers, emails and links; numbers are compared without their separators."""
    found = set()
    for match in _FACT.findall(text.lower()):
        match = match.rstrip(".,")
        if "@" in match or match.startswith("http"):
            found.add(match)
        elif len(digits := re.sub(r"\D", "", match)) >= 2:
            found.add(digits)
    return found


def words(text: str) -> set[str]:
    text = text.lower()
    pairs = {run[i:i + 2] for run in _CJK.findall(text) for i in range(len(run) - 1)}
    return (set(_WORD.findall(text)) - _STOPWORDS) | pairs


def wording_ok(made, reference: str, required_facts: set[str]) -> bool:
    if not isinstance(made, str) or not made.strip():
        return False
    if normalized(made) == normalized(reference):
        return True
    wanted = words(reference)
    return required_facts <= facts(made) and len(wanted & words(made)) >= math.ceil(OVERLAP * len(wanted))


def composed_arguments(instruction: list[dict], calls: list[dict], results: list[str]) -> list[dict]:
    """Per reference call: the wording arguments the task does not spell out -> facts they must keep."""
    seen = normalized(" ".join(message["content"] for message in instruction))
    written, composed = set(), []
    for index, call in enumerate(calls):
        free = {}
        for name, value in call["arguments"].items():
            if not isinstance(value, str) or not value.strip():
                continue
            text = normalized(value)
            # Besides the known names, a masked phrase (a file name, say) is wording as well.
            phrase = name in call.get("masked_arguments", ()) and len(value.split()) >= 4
            if (name in WORDING_ARGUMENTS or phrase) and (text in written or text not in seen):
                written.add(text)
                free[name] = facts(value) & facts(seen)
        composed.append(free)
        seen += " " + normalized(results[index])
    return composed


def _same(left, right) -> bool:
    if left == right:
        return True
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(left, right, rel_tol=1e-6)
    return False


def call_matches(made: dict, reference: dict, free: dict | None = None) -> bool:
    if made.get("name") != reference.get("name"):
        return False
    arguments = made.get("arguments") or {}
    masked = set(reference.get("masked_arguments") or ())
    free = free or {}
    for key, value in (reference.get("arguments") or {}).items():
        if key in free:
            if key not in arguments:
                if key not in masked:
                    return False
            elif not wording_ok(arguments[key], value, free[key]):
                return False
        elif key not in masked and (key not in arguments or not _same(arguments[key], value)):
            return False
    return True


def assign_calls(made: list[dict], required: list[dict], free: list[dict] | None = None) -> dict[int, int] | None:
    """{made index: required index} pairing every required call with its own made call, or None."""
    owner: dict[int, int] = {}
    free = free or [{}] * len(required)

    def assign(index, seen):
        for other, call in enumerate(made):
            if other in seen or not call_matches(call, required[index], free[index]):
                continue
            seen.add(other)
            if other not in owner or assign(owner[other], seen):
                owner[other] = index
                return True
        return False

    return owner if all(assign(index, set()) for index in range(len(required))) else None


def calls_covered(made: list[dict], required: list[dict], free: list[dict] | None = None) -> bool:
    return assign_calls(made, required, free) is not None


def read_only(name: str) -> bool:
    return bool(_READ_ONLY.match(str(name).partition("-")[2]))


def _replayed_state(task, k: int, made: list[dict], owner: dict[int, int]):
    """The reference's state when it uses the Solver's wording and also does its extra look-ups."""
    calls = [dict(call["arguments"]) for call in task.calls]
    for other, index in owner.items():
        for name in task.composed[k + index]:
            if name in (made[other].get("arguments") or {}):
                calls[k + index][name] = made[other]["arguments"][name]
    # An extra look-up goes after the reference calls the Solver had made before it.
    extras, reached = {}, -1
    for other, call in enumerate(made):
        if other in owner:
            reached = max(reached, owner[other])
        elif read_only(call.get("name")):
            extras.setdefault(reached, []).append(call)
    session, _ = task.session_at(k)
    for call in extras.get(-1, []):
        session.call(call["name"], call.get("arguments") or {})
    for index, reference in enumerate(task.calls[k:]):
        if not session.call(reference["name"], calls[k + index])[0]:
            return None
        for call in extras.get(index, []):
            session.call(call["name"], call.get("arguments") or {})
    return session.state()


def calls_and_state(task, k: int, made: list[dict], state: dict) -> dict:
    """`made` holds the successful calls of this episode (the reference prefix is not included)."""
    owner = assign_calls(made, task.calls[k:], task.composed[k:])
    state_ok = state == task.expected
    if not state_ok and owner is not None and state is not None:
        state_ok = state == _replayed_state(task, k, made, owner)
    calls_ok = owner is not None
    return {"reward": float(calls_ok and state_ok), "calls_ok": calls_ok, "state_ok": state_ok}


VERIFIERS = {"calls_and_state": calls_and_state}
