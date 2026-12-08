"""Shared prompts and the B3 text-only intervention."""

from collections.abc import Sequence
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


def shared_proposer_prompt(
    text: str,
    *,
    max_turns: int | None = None,
    allowed_base_images: Sequence[str] = (),
) -> str:
    sections = [text.rstrip(), ORACLE_MILESTONES]
    if max_turns is not None and max_turns > 0:
        sections.append(
            f"Keep authoring focused and finish within {max_turns} agent turns: build, "
            "self-verify the reference and empty solutions, and submit promptly."
        )
    if allowed_base_images:
        images = ", ".join(allowed_base_images)
        sections.append(
            f"Use only one of these prebuilt base images in environment/Dockerfile ({images}) "
            "and only COPY task files/lightweight setup instead of slow package installations."
        )
    return "\n\n".join(sections) + "\n"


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
