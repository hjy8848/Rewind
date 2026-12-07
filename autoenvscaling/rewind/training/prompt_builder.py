"""Shared prompts and the B3 text-only intervention."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from autoenvscaling.calibration.solver import SolverEndpoint
from autoenvscaling.rewind.schemas import ParsedTask
from autoenvscaling.trajectories.export import ChatFormat

ORACLE_MILESTONES = (
    "Write solution/solve.sh with 3–10 numbered '# STEP N: title' milestone comments. "
    "Use complete shell command boundaries and leave observable filesystem progress at each milestone."
)
NEUTRAL_PROMPT = "The workspace may already contain some progress. Inspect its current state first."


def configure_solver(endpoint: SolverEndpoint, *, neutral: bool) -> SolverEndpoint:
    if not neutral:
        return endpoint
    return replace(endpoint, agent_kwargs={**endpoint.agent_kwargs, "neutral_prompt": NEUTRAL_PROMPT})


def shared_proposer_prompt(text: str) -> str:
    return f"{text.rstrip()}\n\n{ORACLE_MILESTONES}\n"


def load_chat(system_prompt: Path, tools: list[dict], *, neutral: bool) -> ChatFormat:
    prompt = system_prompt.read_text(encoding="utf-8")
    if neutral:
        prompt = f"{prompt.rstrip()}\n\n{NEUTRAL_PROMPT}\n"
    return ChatFormat(system_prompt=prompt, tools=tools)


def prompt_hash(prompt: str) -> str:
    return sha256(prompt.encode("utf-8")).hexdigest()


def text_hint(task: ParsedTask, k: int, solver: SolverEndpoint, *, base_max_turns: int):
    if base_max_turns <= 0 or not 0 <= k < max(1, task.n_steps):
        raise ValueError("invalid base turn budget or requested hint start")
    if k == 0:
        return None, solver
    # Harbor 0.23.0 Pi has no hard max_turns option. Use the same ratio as calibration.
    timeout = solver.timeout_sec * (base_max_turns + k) / base_max_turns
    return "".join(step.script for step in task.steps[:k]), replace(solver, timeout_sec=timeout)
