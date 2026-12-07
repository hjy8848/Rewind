"""Split a Harbor reference solution at explicit Bash milestone comments."""

from __future__ import annotations

import re
import shlex
from collections.abc import Iterator

from autoenvscaling.rewind.schemas import OracleStep, ParsedTask
from autoenvscaling.tasks import HarborTask

_MARKER = re.compile(r"^# STEP[ \t]+[0-9]+(?:[ \t]*:[ \t]*|[ \t]+|$)(.*)$")
_SESSION_COMMANDS = {"cd", "export", "alias", "unset", "echo", "set"}
_PREAMBLE_COMMANDS = (_SESSION_COMMANDS - {"echo"}) | {"shopt", "trap"}
_SHELL_OPERATORS = re.compile(r"^[();<>|&]+$")
_COMMAND_SEPARATORS = {";", "&&", "||", "|"}
_QUOTED_WORD_OR_BOUNDARY = re.compile(
    r"'[^']*'|\"(?:\\.|[^\"\\])*\"|`(?:\\.|[^`\\])*`|\\.|"
    r"(?<![^\s;&|()])#.*|(?<!;);(?![;&])|[{}()]|<<|['\"`\\]$"
)
_DAEMON = re.compile(
    r"\b(?:systemctl|nohup|supervisord|daemon)\b"
    r"|\bservice[ \t]+\S+[ \t]+(?:start|restart)\b"
    r"|(?<![&>])&[ \t]*(?:#.*)?$"
)


def _is_session_only(script: str, commands: set[str] = _SESSION_COMMANDS) -> bool:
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
                if token not in commands:
                    return False
                expect_command = False
            elif token in _COMMAND_SEPARATORS:
                expect_command = True
            elif _SHELL_OPERATORS.fullmatch(token):
                return False
        if expect_command and tokens[-1] != ";":
            return False
    return True


def _line_parts(line: str) -> tuple[list[str], str, bool]:
    """Find unquoted command separators and a comment in a simple shell line."""
    parts: list[str] = []
    offset = 0
    for match in _QUOTED_WORD_OR_BOUNDARY.finditer(line):
        value = match[0]
        if value.startswith("#"):
            return parts + [line[offset:match.start()]], line[match.start():], False
        if value == ";":
            parts.append(line[offset:match.end()])
            offset = match.end()
        elif value in {"{", "}", "(", ")", "<<", "'", '"', "`", "\\"}:
            return [line], "", True
    return parts + [line[offset:]], "", False


def _partition_preamble(lines: list[str]) -> tuple[str, str]:
    for index, line in enumerate(lines):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts, _, complex_syntax = _line_parts(line.rstrip("\r\n"))
        if complex_syntax or not _is_session_only("".join(parts), _PREAMBLE_COMMANDS):
            return "".join(lines[:index]), "".join(lines[index:])
    return "".join(lines), ""


def _marked_lines(script: str) -> Iterator[tuple[str, str | None]]:
    seen_marker = False
    for line in script.splitlines(keepends=True):
        marker = _MARKER.fullmatch(line.strip())
        if marker:
            seen_marker = True
            yield "", marker[1].strip()
            continue
        if not seen_marker and ";" in line:
            content = line.rstrip("\r\n")
            parts, comment, _ = _line_parts(content)
            marker = _MARKER.fullmatch(comment)
            if marker and "".join(parts).rstrip().endswith(";"):
                seen_marker = True
                # A legacy inline marker is a comment. Keep its command and line ending.
                yield "".join(parts) + line[len(content):], marker[1].strip()
                continue
        yield line, None


def strip_step_markers(script: str) -> str:
    """Remove milestone comments while retaining the original command bytes."""
    return "".join(content for content, _ in _marked_lines(script))


def parse_steps(script: str, *, max_steps: int = 10) -> tuple[str, list[OracleStep]]:
    """Preserve Bash lines and coalesce boundaries that leave no filesystem progress."""
    if not 3 <= max_steps <= 10:
        raise ValueError("max_steps must be between 3 and 10")
    header: list[str] = []
    lines = header
    blocks: list[tuple[str, list[str]]] = []
    for content, title in _marked_lines(script):
        if content:
            lines.append(content)
        if title is not None:
            lines = []
            blocks.append((title, lines))

    if not blocks:
        return script, []
    preamble, first_step = _partition_preamble(header)
    if first_step:
        blocks[0][1].insert(0, first_step)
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
    return preamble, steps


def parse_task(task: HarborTask, *, max_steps: int = 10) -> ParsedTask:
    preamble, steps = parse_steps(
        (task.path / "solution" / "solve.sh").read_bytes().decode("utf-8"), max_steps=max_steps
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
