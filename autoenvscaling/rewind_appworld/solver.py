"""Solver protocol for AppWorld: the model writes Python, the official executor runs it, the official verifier scores."""

import re
import time
from dataclasses import asdict, dataclass

SYSTEM_PROMPT = """\
You are an AI assistant that completes tasks for a user by writing Python code against their apps.

Each turn, reply with exactly one Python code block (```python ... ```). The code runs in a persistent \
interactive session, so variables and imports from earlier turns remain available. You see its printed \
output (or the error) in the next message.

Rules:
- Use only the `apis` object. For example `apis.spotify.show_playlist(...)`. Call `apis.api_docs.show_app_descriptions()`, \
`apis.api_docs.show_api_descriptions(app_name='spotify')` and \
`apis.api_docs.show_api_doc(app_name='spotify', api_name='login')` to look up what exists. Do not guess API names or arguments.
- Most apps need a login first. The user's own account details are available from `apis.supervisor`: \
`apis.supervisor.show_profile()` and `apis.supervisor.show_account_passwords()`.
- Print what you need to see. Output is truncated when long, so print selectively.
- Some endpoints return pages. Check for further pages when you need every item.
- When the task asks a question, finish with `apis.supervisor.complete_task(answer=<answer>)`, giving only the answer \
without extra words (a number as a number). When it asks for an action, finish with `apis.supervisor.complete_task()`.
- Part of the work may already be done. Look at the current state of the apps before you change anything."""

_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_code(text: str) -> str | None:
    """Return the last non-empty fenced code block after any thinking, or None when there is no usable code."""
    text = text or ""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        return None
    blocks = [block.strip("\n") for block in _BLOCK.findall(text)]
    blocks = [block for block in blocks if block.strip()]
    return blocks[-1] if blocks else None


def render_task(world) -> str:
    supervisor = getattr(world.task, "supervisor", None)
    who = " ".join(filter(None, (getattr(supervisor, "first_name", ""), getattr(supervisor, "last_name", ""))))
    lines = ["Using these APIs, now generate code to solve the actual task.", ""]
    if who:
        lines.append(f"My name is: {who}. My personal email is {getattr(supervisor, 'email', '')} "
                     f"and my phone number is {getattr(supervisor, 'phone_number', '')}.")
    lines.append(f"Task: {world.task.instruction}")
    return "\n".join(lines)


def clip(observation: str, limit: int) -> str:
    if limit <= 0 or len(observation) <= limit:
        return observation
    kept = limit // 2
    return f"{observation[:kept]}\n... [{len(observation) - limit} characters omitted] ...\n{observation[-kept:]}"


@dataclass
class Turn:
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    seconds: float
    finish_reason: str
    kind: str  # ok | invalid_code | execution_error | truncated
    output_chars: int = 0


@dataclass
class EpisodeConfig:
    max_turns: int = 20
    max_tokens: int = 4096
    temperature: float = 1.0
    thinking: bool = True
    observation_chars: int = 3000
    seed: int = 0


def _wall_clock() -> float:
    # AppWorld freezes time.monotonic while a World is open.
    if hasattr(time, "clock_gettime"):
        return time.clock_gettime(time.CLOCK_MONOTONIC)
    return time.monotonic()


async def run_episode(client, world, cfg: EpisodeConfig, *, evaluate) -> dict:
    """One rollout. Counts invalid replies and execution errors; inference failures propagate to the caller."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": render_task(world)}]
    turns: list[Turn] = []
    reasoning: list[str] = []
    started = _wall_clock()
    for index in range(cfg.max_turns):
        began = _wall_clock()
        completion = await client.complete(messages, max_tokens=cfg.max_tokens, temperature=cfg.temperature,
                                           seed=cfg.seed + index, thinking=cfg.thinking)
        code = extract_code(completion.text)
        record = Turn(completion.prompt_tokens, completion.completion_tokens, completion.reasoning_tokens,
                      0.0, completion.finish_reason, "ok")
        messages.append({"role": "assistant", "content": completion.text})
        reasoning.append(completion.reasoning)
        if code is None:
            record.kind = "truncated" if completion.finish_reason == "length" else "invalid_code"
            observation = ("Reply with one Python code block in ```python ... ``` fences."
                           if record.kind == "invalid_code" else
                           "Your reply was cut off before the code finished. Write shorter code.")
        else:
            # AppWorld's per-execution SIGALRM needs the rollout process's main thread.
            observation = world.execute(code)
            if observation.startswith("Execution failed."):
                record.kind = "execution_error"
        record.output_chars = len(observation)
        record.seconds = round(_wall_clock() - began, 3)
        turns.append(record)
        if world.task_completed():
            break
        messages.append({"role": "user", "content": "Output:\n" + clip(observation, cfg.observation_chars)})
    result = evaluate(world)
    kinds = [turn.kind for turn in turns]
    return {"success": bool(result["success"]), "passed": result["passed"], "total": result["total"],
            "completed": bool(world.task_completed()), "turns": len(turns),
            "invalid_code": kinds.count("invalid_code"), "execution_errors": kinds.count("execution_error"),
            "truncated": kinds.count("truncated"),
            "prompt_tokens": sum(t.prompt_tokens for t in turns),
            "completion_tokens": sum(t.completion_tokens for t in turns),
            "reasoning_tokens": sum(t.reasoning_tokens for t in turns),
            "wall_s": round(_wall_clock() - started, 3), "turn_log": [asdict(t) for t in turns],
            "messages": messages, "reasoning": reasoning}


def training_rows(episode: dict, *, group_id: str, advantage: float) -> list[dict]:
    """One veRL row per generated reply, with loss on that reply only.

    Observations and earlier replies are context. The Oracle prefix is executed, never shown, so it
    cannot enter a row. Truncated replies are left out: rendering them would add tokens the model
    never produced (a closing think tag and end of turn).
    """
    rows, replies = [], 0
    messages = episode["messages"]
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        turn, replies = replies, replies + 1
        if episode["turn_log"][turn]["finish_reason"] == "length":
            continue
        reply = dict(message)
        if episode["reasoning"][turn]:
            reply["reasoning_content"] = episode["reasoning"][turn]
        rows.append({"group_id": group_id, "advantage": advantage, "role": "solver", "solver_step": turn + 1,
                     "messages": [*messages[:index], reply], "loss_last_turn_only": True})
    return rows
