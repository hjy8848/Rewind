"""Solver protocol for AppWorld: the model writes Python, the official executor runs it, the official verifier scores."""

import json
import re
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

_DEFAULT_APP_DESCRIPTIONS = {
    "api_docs": "An app to query the API documentation of all apps.",
    "supervisor": "An app to access your supervisor's personal information, account credentials, addresses, payment cards, and to mark tasks complete.",
    "amazon": "An online shopping app to buy products and manage orders.",
    "phone": "An app to manage contacts, call logs, text messages, and alarms.",
    "file_system": "An app to manage files and directories.",
    "spotify": "A music streaming app to manage playlists, songs, albums, and playback.",
    "venmo": "A social payment app to send, receive, and request money.",
    "gmail": "An email app to read, send, search, and organize emails.",
    "splitwise": "An app to track and split shared expenses with friends and groups.",
    "simple_note": "A note-taking app to create, read, update, and delete notes.",
    "todoist": "A task management app to manage projects, sections, tasks, and labels.",
}

_OFFICIAL_PROMPT_PATH = Path(__file__).with_name("official_react_instructions.txt")
_REWIND_NOTE = (
    "- Part of the work may already be done. Check the current state of the apps before making changes."
)
_ROLE_HEADER = re.compile(r"^(USER|ASSISTANT):[ \t]*$", re.MULTILINE)


@lru_cache(maxsize=1)
def _load_official_template() -> list[tuple[str, str]]:
    """Parse AppWorld's official react_code_agent/instructions.txt into alternating (role, text) pairs."""
    raw = _OFFICIAL_PROMPT_PATH.read_text(encoding="utf-8")
    matches = list(_ROLE_HEADER.finditer(raw))
    if not matches:
        raise ValueError(f"No USER/ASSISTANT blocks found in {_OFFICIAL_PROMPT_PATH}")
    blocks: list[tuple[str, str]] = []
    for idx, match in enumerate(matches):
        role = match.group(1).lower()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw)
        content = raw[start:end].strip()
        if not content:
            continue
        if blocks and blocks[-1][0] == role:
            blocks[-1] = (role, blocks[-1][1] + "\n\n" + content)
        else:
            blocks.append((role, content))
    # Add one concise REWIND-specific reminder to the official General instructions section.
    role, text = blocks[-1]
    marker = "A. General instructions:\n"
    if marker in text and _REWIND_NOTE not in text:
        text = text.replace(marker, marker + "\n" + _REWIND_NOTE + "\n", 1)
    blocks[-1] = (role, text)
    return blocks


def build_initial_messages(world) -> list[dict[str, str]]:
    """Render AppWorld's official ReAct prompt messages for a task."""
    supervisor = getattr(world.task, "supervisor", None)
    raw_descs = getattr(world.task, "app_descriptions", None)
    if raw_descs is None and hasattr(world, "apis"):
        api_docs = getattr(world.apis, "api_docs", None)
        if api_docs is not None and hasattr(api_docs, "show_app_descriptions"):
            raw_descs = api_docs.show_app_descriptions()
    if raw_descs is None:
        raw_descs = _DEFAULT_APP_DESCRIPTIONS
    app_descriptions = raw_descs if isinstance(raw_descs, str) else json.dumps(raw_descs, indent=1)
    subs = {
        "{{ main_user.first_name }}": getattr(supervisor, "first_name", "") or "",
        "{{ main_user.last_name }}": getattr(supervisor, "last_name", "") or "",
        "{{ main_user.email }}": getattr(supervisor, "email", "") or "",
        "{{ main_user.phone_number }}": getattr(supervisor, "phone_number", "") or "",
        "{{ app_descriptions }}": app_descriptions,
        "{{ instruction }}": getattr(world.task, "instruction", "") or "",
    }
    messages: list[dict[str, str]] = []
    for role, content in _load_official_template():
        for placeholder, value in subs.items():
            if placeholder in content:
                content = content.replace(placeholder, value)
        messages.append({"role": role, "content": content})
    return messages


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
    prompt_token_ids: list[int] | None = None
    response_token_ids: list[int] | None = None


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
    messages = build_initial_messages(world)
    prompt_messages = len(messages)
    turns: list[Turn] = []
    reasoning: list[str] = []
    started = _wall_clock()
    for index in range(cfg.max_turns):
        began = _wall_clock()
        completion = await client.complete(messages, max_tokens=cfg.max_tokens, temperature=cfg.temperature,
                                           seed=cfg.seed + index, thinking=cfg.thinking)
        code = extract_code(completion.text)
        record = Turn(completion.prompt_tokens, completion.completion_tokens, completion.reasoning_tokens,
                      0.0, completion.finish_reason, "ok", prompt_token_ids=completion.prompt_token_ids,
                      response_token_ids=completion.response_token_ids)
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
            "prompt_messages": prompt_messages, "messages": messages, "reasoning": reasoning}


def training_rows(episode: dict, *, group_id: str, advantage: float) -> list[dict]:
    """One veRL row per generated reply, with loss on that reply only.

    Observations, official few-shot prefix turns, and earlier replies are context. The Oracle prefix
    is executed, never shown, so it cannot enter a row. Truncated replies are left out: rendering
    them would add tokens the model never produced (a closing think tag and end of turn).
    """
    rows, replies = [], 0
    messages = episode["messages"]
    start = episode.get("prompt_messages", 0)
    for index in range(start, len(messages)):
        message = messages[index]
        if message["role"] != "assistant":
            continue
        turn, replies = replies, replies + 1
        trace = episode["turn_log"][turn]
        prompt_ids, response_ids = trace.get("prompt_token_ids"), trace.get("response_token_ids")
        sampled = prompt_ids is not None and response_ids is not None
        if (sampled and not response_ids) or (not sampled and trace["finish_reason"] == "length"):
            continue
        reply = dict(message)
        if episode["reasoning"][turn]:
            reply["reasoning_content"] = episode["reasoning"][turn]
        row = {"group_id": group_id, "advantage": advantage, "role": "solver", "solver_step": turn + 1,
               "messages": [*messages[:index], reply], "loss_last_turn_only": True}
        if sampled:
            row.update(prompt_token_ids=prompt_ids, response_token_ids=response_ids)
        rows.append(row)
    return rows
