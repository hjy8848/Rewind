"""Validated tool-call tasks: reference replay, legal intermediate starts, start-from-step-k."""

from dataclasses import dataclass, field

from .env import ONLINE_SERVERS, ToolError, ToolLibrary
from .verifier import VERIFIERS, composed_arguments

# Every reference observation must fit, so that a start at step k never hides what the steps produced.
OBSERVATION_CHARS = 16000


class InvalidTask(ValueError):
    pass


@dataclass
class ToolCallTask:
    task_id: str
    servers: list[str]
    instruction: list[dict]  # the user (and optional system) messages, without any solution
    initial: dict
    calls: list[dict]  # reference calls: {"name", "arguments", "masked_arguments"}
    library: ToolLibrary = field(repr=False)
    verifier: str = "calls_and_state"
    depth: int = 0
    parent_bottleneck_id: str | None = None
    expected: dict = field(default_factory=dict)
    results: list[str] = field(default_factory=list)
    startable_k: list[int] = field(default_factory=list)
    composed: list[dict] = field(default_factory=list)  # per call: free-wording arguments (verifier)

    @property
    def n_steps(self) -> int:
        return len(self.calls)

    def session_at(self, k: int):
        """A fresh environment with reference calls 0..k-1 applied, and their observations."""
        if k not in range(self.n_steps):
            raise ValueError(f"{self.task_id}: invalid start {k}")
        session = self.library.session(self.servers, self.initial)
        observations = []
        for index, call in enumerate(self.calls[:k]):
            ok, text = session.call(call["name"], call["arguments"])
            if not ok or text != self.results[index]:
                raise InvalidTask(f"{self.task_id}: prefix replay diverged at step {index}")
            observations.append(text)
        return session, observations

    def score(self, k: int, made: list[dict], state: dict) -> dict:
        return VERIFIERS[self.verifier](self, k, made, state)

    def spec(self) -> dict:
        """What is needed to rebuild this task (used by pool snapshots and task tables)."""
        return {"task_id": self.task_id, "servers": self.servers, "instruction": self.instruction,
                "initial": self.initial, "calls": self.calls, "verifier": self.verifier,
                "depth": self.depth, "parent_bottleneck_id": self.parent_bottleneck_id,
                "expected": self.expected}


def _run(library, servers, initial, calls):
    session = library.session(servers, initial)
    results, states = [], []
    for call in calls:
        ok, text = session.call(call["name"], call["arguments"])
        if not ok:
            raise InvalidTask(f"Reference call {call['name']} failed: {text}")
        results.append(text)
        states.append(session.state())
    return results, states


def build_task(library: ToolLibrary, spec: dict, *, observation_chars: int = OBSERVATION_CHARS,
               free_wording: bool = False) -> ToolCallTask:
    """Replay the reference twice and keep the task only if it is usable as a REWIND oracle.

    If the spec carries `expected` (a stored final state), the replay must reproduce it; otherwise
    the replayed final state becomes the expected one.

    A task whose reference composes text of its own (a note, a message, a search phrase that appears
    nowhere before) cannot be graded objectively and is rejected unless `free_wording` is set, which
    leaves such text to the verifier's lexical check.
    """
    servers = list(dict.fromkeys(spec["servers"]))
    calls = [{"name": call["name"], "arguments": call.get("arguments") or {},
              "masked_arguments": list(call.get("masked_arguments") or ())} for call in spec["calls"]]
    instruction = spec["instruction"]
    if not calls:
        raise InvalidTask("No reference calls")
    # The instruction may hold earlier, already finished turns; the reference covers the last request.
    if not instruction or any(m.get("role") not in {"system", "user", "assistant"}
                              or not isinstance(m.get("content"), str) for m in instruction) \
            or instruction[-1]["role"] != "user" or not instruction[-1]["content"].strip() \
            or instruction[-1]["content"].lstrip().startswith("<tool_response>"):
        raise InvalidTask("The instruction must end with a non-empty user request")
    if online := ONLINE_SERVERS & set(servers):
        raise InvalidTask(f"Needs the network: {sorted(online)}")
    if missing := [s for s in servers if s not in spec["initial"] or not library.has(s)]:
        raise InvalidTask(f"No module or initial state for {missing}")
    if spec.get("verifier", "calls_and_state") not in VERIFIERS:
        raise InvalidTask(f"Unknown verifier: {spec['verifier']}")
    try:
        names = {tool["function"]["name"] for tool in library.schemas(servers)}
        if unknown := [c["name"] for c in calls if c["name"] not in names]:
            raise InvalidTask(f"Reference uses unknown tools: {unknown}")
        results, states = _run(library, servers, spec["initial"], calls)
        if (results, states) != _run(library, servers, spec["initial"], calls):
            raise InvalidTask("Reference replay is not deterministic")
        stored = spec.get("expected")
        if stored and library.session(servers, stored).state() != states[-1]:
            raise InvalidTask("Reference replay does not reach the stored final state")
    except InvalidTask:
        raise
    except (ToolError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise InvalidTask(f"{type(exc).__name__}: {str(exc)[:300]}") from exc
    if observation_chars and max(map(len, results)) > observation_chars:
        raise InvalidTask("A reference observation is too long to show completely")
    composed = composed_arguments(instruction, calls, results)
    if not free_wording and any(composed):
        names = sorted({f"{call['name']}.{name}" for call, free in zip(calls, composed) for name in free})
        raise InvalidTask(f"Free wording cannot be graded objectively: {', '.join(names)} must appear "
                          "word for word in the request or an earlier result")

    task = ToolCallTask(
        spec["task_id"], servers, instruction, spec["initial"], calls, library,
        verifier=spec.get("verifier", "calls_and_state"), depth=spec.get("depth", 0),
        parent_bottleneck_id=spec.get("parent_bottleneck_id"), expected=states[-1], results=results,
        composed=composed,
    )
    signature = [(c["name"], repr(sorted(c["arguments"].items()))) for c in calls]
    for k in range(len(calls)):
        # A remaining call identical to a prefix call would ask the model to repeat what it can
        # already read in the history, so that step is not offered as a start.
        if set(signature[k:]) & set(signature[:k]):
            continue
        session, _ = task.session_at(k)
        noop = task.score(k, [], session.state())["reward"]
        made = []
        for call in calls[k:]:
            ok, _ = session.call(call["name"], call["arguments"])
            if ok:
                made.append(call)
        if noop == 0 and task.score(k, made, session.state())["reward"] == 1:
            task.startable_k.append(k)
    if 0 not in task.startable_k:
        raise InvalidTask("The reference does not solve the task from the beginning")
    return task
