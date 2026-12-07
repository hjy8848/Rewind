"""Split a Harbor reference solution at explicit Bash milestone comments."""

from __future__ import annotations

import re
import shlex

from autoenvscaling.rewind.schemas import OracleStep, ParsedTask
from autoenvscaling.tasks import HarborTask

_MARKER = re.compile(r"^# STEP[ \t]+[0-9]+(?:[ \t]*:[ \t]*|[ \t]+|$)(.*)$")
_SESSION_COMMANDS = {"cd", "export", "alias", "unset", "echo", "set"}
_SHELL_OPERATORS = re.compile(r"^[();<>|&]+$")
_COMMAND_SEPARATORS = {";", "&&", "||", "|"}
_DAEMON = re.compile(
    r"\b(?:systemctl|nohup|supervisord|daemon)\b"
    r"|\bservice[ \t]+\S+[ \t]+(?:start|restart)\b"
    r"|(?<![&>])&[ \t]*(?:#.*)?$"
)


def _is_session_only(script: str) -> bool:
    for line in script.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line.endswith("\\") or "$(" in line or "`" in line:
            return False
        lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        # shlex treats an unquoted '#' inside a word as a comment. Keep it so
        # that a redirection later in that line cannot be mistaken for a no-op.
        lexer.commenters = ""
        try:
            tokens = list(lexer)
        except ValueError:
            return False
        expect_command = True
        for token in tokens:
            if expect_command:
                if token not in _SESSION_COMMANDS:
                    return False
                expect_command = False
            elif token in _COMMAND_SEPARATORS:
                expect_command = True
            elif _SHELL_OPERATORS.fullmatch(token):
                return False
        if expect_command and tokens[-1] != ";":
            return False
    return True


def parse_steps(script: str, *, max_steps: int = 10) -> tuple[str, list[OracleStep]]:
    """Preserve Bash lines and coalesce boundaries that leave no filesystem progress."""
    if not 3 <= max_steps <= 10:
        raise ValueError("max_steps must be between 3 and 10")
    preamble: list[str] = []
    lines = preamble
    blocks: list[tuple[str, list[str]]] = []
    for line in script.splitlines(keepends=True):
        marker = _MARKER.fullmatch(line.rstrip("\r\n"))
        if marker:
            lines = []
            blocks.append((marker[1].strip(), lines))
        else:
            lines.append(line)

    merged: list[tuple[str, str]] = []
    pending: list[str] = []
    for title, lines in blocks:
        body = "".join(lines)
        pending.append(body)
        if not _is_session_only(body):
            merged.append((title, "".join(pending)))
            pending.clear()
    if pending and merged:
        title, body = merged[-1]
        merged[-1] = (title, body + "".join(pending))
    elif pending:
        merged.append((blocks[0][0], "".join(pending)))

    while len(merged) > max_steps:
        index = min(range(len(merged) - 1), key=lambda i: len(merged[i][1]) + len(merged[i + 1][1]))
        title, first = merged[index]
        next_title, second = merged[index + 1]
        merged[index:index + 2] = [(f"{title} / {next_title}", first + second)]

    steps = [
        OracleStep(index=index, title=title, script=body, starts_daemon=any(
            _DAEMON.search(line) for line in body.splitlines() if not line.lstrip().startswith("#")
        ))
        for index, (title, body) in enumerate(merged, start=1)
    ]
    return "".join(preamble), steps


def parse_task(task: HarborTask, *, max_steps: int = 10) -> ParsedTask:
    preamble, steps = parse_steps(
        (task.path / "solution" / "solve.sh").read_text(encoding="utf-8"), max_steps=max_steps
    )
    return ParsedTask(
        task_id=task.task_id,
        task_dir=str(task.path),
        instruction_path=str(task.path / "instruction.md"),
        dockerfile_path=str(task.path / "environment" / "Dockerfile"),
        test_cmd="bash /tests/test.sh",
        preamble=preamble,
        steps=steps,
        n_steps=len(steps),
        # Parsing alone cannot certify a nonzero start. The validator supplies those later.
        sliceable=False,
    )
