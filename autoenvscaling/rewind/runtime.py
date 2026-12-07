"""Shared runtime guards, Apptainer task staging, and durable JSONL helpers."""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any

from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.sandbox.apptainer_tasks import prepare_task
from autoenvscaling.tasks import HarborTask

logger = logging.getLogger(__name__)


def require_loopback_network(message: str) -> None:
    """Ensure the current Linux network namespace only exposes loopback (lo)."""
    proc_net = Path("/proc/net/dev")
    if not proc_net.exists():
        raise ValueError(message)
    interfaces = {
        line.partition(":")[0].strip()
        for line in proc_net.read_text(encoding="utf-8").splitlines()[2:]
        if ":" in line
    }
    if interfaces != {"lo"}:
        raise ValueError(message)


async def prepare_singularity_task(
    source: Path,
    work: Path,
    task_name: str,
    bases: dict[str, str],
    ledger: BudgetLedger,
) -> HarborTask:
    """Stage a Harbor task into a work directory and build its Apptainer SIF once."""
    task_path = work / task_name
    marker = work / "prepared"
    if not marker.is_file():
        work.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, task_path, dirs_exist_ok=True)
        build = work / f"build-{os.urandom(5).hex()}"
        build.mkdir()
        with ledger.measure("validate"):
            await prepare_task(task_path, build, bases)
        marker.touch()
    return HarborTask(task_path)


def append_jsonl(path: Path, payload: dict[str, Any] | str, *, fsync: bool = False) -> None:
    """Append one JSON record to an append-only JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
        if fsync:
            stream.flush()
            os.fsync(stream.fileno())


def load_jsonl_rows(path: Path, *, allow_truncated_tail: bool = False) -> list[dict[str, Any]]:
    """Read JSON object rows from a JSONL file, optionally tolerating a truncated final line."""
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    rows: list[dict[str, Any]] = []
    for index, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if allow_truncated_tail and index == len(lines):
                logger.warning("Ignoring truncated trailing JSONL line at %s:%d", path, index)
                break
            raise
    return rows
