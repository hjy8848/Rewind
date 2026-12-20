"""Multi-turn tool calling in Qwen3's own chat format, one episode from start step k.

Tools are written into the system message and tool calls/results are ordinary message text, exactly
as Qwen3's chat template would render `tools=`, `tool_calls` and the `tool` role. So rollout and
training need only plain messages, and the existing veRL sampled-token-ID path applies unchanged.
"""

import json
import re
from dataclasses import asdict, dataclass, field
from math import ceil
from random import Random

from autoenvscaling.rewind_pddl.solver.client import InferenceError
from autoenvscaling.trajectories.schema import SolverTrajectory, Turn

from .oracle import OBSERVATION_CHARS

_HEAD = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
         "You are provided with function signatures within <tools></tools> XML tags:\n<tools>")
_TAIL = ("\n</tools>\n\nFor each function call, return a json object with function name and arguments "
         "within <tool_call></tool_call> XML tags:\n<tool_call>\n"
         "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>")
_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


@dataclass(frozen=True)
class EpisodeConfig:
    budget_factor: float = 2.0  # replies allowed per remaining reference call
    min_turns: int = 4
    max_turns: int = 20
    max_calls_per_turn: int = 8
    max_tokens_per_turn: int = 2048
    temperature: float = 1.0
    thinking: bool = True
    credit_unchanged_state: bool = True  # False: no state credit where nothing had to change


def system_message(tools: list[dict], base: str = "") -> str:
    listed = "".join("\n" + json.dumps(tool, ensure_ascii=False) for tool in tools)
    return (base + "\n\n" if base else "") + _HEAD + listed + _TAIL


def call_text(call: dict) -> str:
    payload = json.dumps(call["arguments"], ensure_ascii=False)
    return f"<tool_call>\n{{\"name\": {json.dumps(call['name'])}, \"arguments\": {payload}}}\n</tool_call>"


def response_text(observations: list[str]) -> str:
    return "\n".join(f"<tool_response>\n{text}\n</tool_response>" for text in observations)


def parse_calls(text: str) -> tuple[list[dict], int]:
    """(calls, number of unreadable tool_call blocks), ignoring anything inside thinking."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        return [], 0
    calls, bad = [], 0
    for block in _CALL.findall(text):
        try:
            data = json.loads(block.strip())
            calls.append({"name": str(data["name"]), "arguments": data.get("arguments") or {}})
        except (ValueError, KeyError, TypeError):
            bad += 1
    return calls, bad


def build_messages(task, k: int, observations: list[str]) -> list[dict]:
    """Request, then the k already executed reference calls with their results. Nothing later."""
    instruction = [dict(m) for m in task.instruction]
    base = instruction.pop(0)["content"] if instruction[0]["role"] == "system" else ""
    messages = [{"role": "system", "content": system_message(task.library.schemas(task.servers), base)},
                *instruction]
    for call, observation in zip(task.calls[:k], observations, strict=True):
        messages.append({"role": "assistant", "content": call_text(call)})
        messages.append({"role": "user", "content": response_text([observation])})
    return messages


@dataclass
class ToolTrajectory:
    trajectory_id: str
    task_id: str
    model: str
    reward: float | None
    k: int
    messages: list[dict] = field(default_factory=list)
    prompt_messages: int = 0  # messages before the first generated reply (context, never trained)
    turns: list[dict] = field(default_factory=list)  # one per generated reply
    calls_ok: bool = False
    state_ok: bool = False
    outcome: str = "budget_exhausted"
    n_calls: int = 0
    failed_calls: int = 0
    task_success: bool = False
    episode_success: bool = False
    train_reward: float | None = None
    extra_calls: int = 0
    format_errors: int = 0
    termination_reason: str = ""

    def to_solver_trajectory(self) -> SolverTrajectory:
        turns = [Turn("user", self.messages[self.prompt_messages - 1]["content"])] if self.messages else []
        for message in self.messages[self.prompt_messages:]:
            role = "assistant" if message["role"] == "assistant" else "tool"
            turns.append(Turn(role, message["content"][:4000]))
        return SolverTrajectory(self.trajectory_id, self.task_id, self.model, turns=turns, reward=self.reward,
                                verifier_output=f"calls_ok={self.calls_ok} state_ok={self.state_ok}")


def episode_turns(cfg: EpisodeConfig, remaining: int) -> int:
    return min(cfg.max_turns, max(cfg.min_turns, ceil(cfg.budget_factor * remaining)))


def compute_train_reward(*, calls_ok: bool, state_ok: bool, n_made: int,
                         extra_calls: int, failed_calls: int, format_errors: int,
                         termination_reason: str, state_credit: bool = True) -> float:
    """Continuous RL training reward in [0, 1], separate from binary episode_success.

    Zero on non-stopped episodes (budget_exhausted / truncated) and guards read-only no-op
    (state_ok with 0 successful calls) from earning free 0.5 credit. `state_credit=False` means the state
    was already right at the start: it then earns its half only together with all required calls.
    """
    if termination_reason != "answered":
        return 0.0
    r_trace = 1.0 if calls_ok else 0.0
    r_state = 1.0 if (state_ok and n_made > 0 and (state_credit or calls_ok)) else 0.0
    r_base = 0.5 * r_trace + 0.5 * r_state
    penalty = 0.05 * extra_calls + 0.05 * failed_calls + 0.05 * format_errors
    return round(max(0.0, r_base - penalty), 6)


async def run_episode(task, k: int, client, cfg: EpisodeConfig, seed: int) -> ToolTrajectory:
    session, observations = task.session_at(k)
    state_credit = cfg.credit_unchanged_state or session.state() != task.expected
    messages = build_messages(task, k, observations)
    result = ToolTrajectory(f"{task.task_id}@k{k}@{seed}", task.task_id, client.model, 0.0, k,
                            messages=messages, prompt_messages=len(messages))
    rng = Random(seed)
    made = []
    for _ in range(episode_turns(cfg, task.n_steps - k)):
        try:
            answer = await client.complete(list(messages), max_tokens=cfg.max_tokens_per_turn,
                                           temperature=cfg.temperature, seed=rng.randrange(2**31),
                                           thinking=cfg.thinking)
        except InferenceError:
            result.reward, result.train_reward = None, None
            result.outcome = result.termination_reason = "infra_error"
            return result
        calls, bad = parse_calls(answer.text)
        result.format_errors += bad
        messages.append({"role": "assistant", "content": answer.text})
        result.turns.append({**asdict(answer), "text": None, "calls": calls, "unreadable_calls": bad})
        if not calls and not bad:
            result.outcome = "truncated" if answer.finish_reason == "length" else "answered"
            break
        observations = []
        for call in calls[:cfg.max_calls_per_turn]:
            ok, text = session.call(call["name"], call["arguments"])
            result.n_calls += 1
            result.failed_calls += not ok
            if ok:
                made.append(call)
            # Reference results always fit; the model's own, different calls may not.
            if len(text) > OBSERVATION_CHARS:
                text = text[:OBSERVATION_CHARS] + "\n... [result truncated]"
            observations.append(text)
        if bad:
            observations.append("Error: a tool_call block was not valid JSON")
        if len(calls) > cfg.max_calls_per_turn:
            observations.append(f"Error: only {cfg.max_calls_per_turn} calls per reply are executed")
        messages.append({"role": "user", "content": response_text(observations)})
    try:
        state = session.state()
    except Exception:  # third-party tool code: a call left the environment unable to save itself
        state = None
    verdict = task.score(k, made, state)
    result.calls_ok, result.state_ok = verdict["calls_ok"], verdict["state_ok"]
    result.task_success = bool(result.calls_ok and result.state_ok)
    result.extra_calls = max(0, len(made) - (task.n_steps - k))
    result.termination_reason = result.outcome
    result.episode_success = bool(result.task_success and result.termination_reason == "answered")
    result.reward = 1.0 if result.episode_success else 0.0
    result.train_reward = compute_train_reward(
        calls_ok=result.calls_ok,
        state_ok=result.state_ok,
        n_made=len(made),
        extra_calls=result.extra_calls,
        failed_calls=result.failed_calls,
        format_errors=result.format_errors,
        termination_reason=result.termination_reason,
        state_credit=state_credit,
    )
    if result.episode_success:
        result.outcome = "success"
    return result
