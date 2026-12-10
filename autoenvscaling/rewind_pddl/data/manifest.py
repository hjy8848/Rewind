"""Split access and canonical identities for PDDL data."""

import json
import os
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from ..pddl.model import Problem

type Split = Literal["train", "scan", "test"]
type Mode = Literal["train", "scan", "generate", "eval"]
_mode: ContextVar[Mode] = ContextVar("pddl_mode", default="train")


@dataclass(frozen=True)
class Entry:
    domain: str
    split: Split
    difficulty: str
    path: str
    generator: str
    params: dict[str, int]
    seed: int | None
    sha256: str
    canonical_hash: str
    n_objects: int
    ipc_commit: str


@contextmanager
def process_mode(mode: Mode) -> Iterator[None]:
    token = _mode.set(mode)
    try:
        yield
    finally:
        _mode.reset(token)


def _assert_access(split: Split) -> None:
    if split == "test" and _mode.get() != "eval":
        raise AssertionError("Official test problems require eval mode")


def canonical_hash(problem: Problem) -> str:
    facts = [sorted(problem.init), sorted(problem.goal_pos), sorted(problem.goal_neg)]
    return sha256(json.dumps(facts, separators=(",", ":")).encode()).hexdigest()


def _checked_path(root: Path, entry: Entry) -> Path:
    relative = Path(entry.path)
    if relative.is_absolute() or relative.parts[:2] != (entry.domain, entry.split):
        raise ValueError(f"Manifest path does not match its declared split: {entry.path}")
    root = root.resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or path.relative_to(root).parts[:2] != (
        entry.domain, entry.split,
    ):
        raise ValueError(f"Manifest path escapes its declared split: {entry.path}")
    return path


def read_problem(root: Path, entry: Entry) -> Path:
    _assert_access(entry.split)
    path = _checked_path(root, entry)
    if sha256(path.read_bytes()).hexdigest() != entry.sha256:
        raise ValueError(f"Manifest hash mismatch: {entry.path}")
    return path


def load(root: Path, *, split: Split) -> list[Entry]:
    _assert_access(split)
    entries = []
    for line in (root / "manifest.jsonl").read_text().splitlines():
        data = json.loads(line)
        if data["split"] == split:
            entry = Entry(**data)
            _checked_path(root, entry)
            entries.append(entry)
    return entries


def write(path: Path, rows: Iterable[Entry]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            for row in rows:
                stream.write(json.dumps(asdict(row), sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def append(path: Path, row: Entry) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(asdict(row), sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def recover(path: Path) -> list[Entry]:
    if not path.exists():
        return []
    with path.open("r+b") as stream:
        data = stream.read()
        end = data.rfind(b"\n") + 1
        if end < len(data):
            stream.truncate(end)
            os.fsync(stream.fileno())
    return [Entry(**json.loads(line)) for line in data[:end].splitlines()]


def assert_disjoint(entries: Iterable[Entry]) -> None:
    seen: dict[tuple[str, str], Entry] = {}
    for entry in entries:
        key = entry.domain, entry.canonical_hash
        earlier = seen.setdefault(key, entry)
        if earlier.split != entry.split:
            raise ValueError(f"Cross-split duplicate: {earlier.path} and {entry.path}")
