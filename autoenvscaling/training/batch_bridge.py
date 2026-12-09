"""File protocol between Rewind and a training worker."""

import json
import time
from pathlib import Path
from typing import Any

from autoenvscaling.trajectories.export import read_jsonl

STOP_FILE = "stop.json"


def ready_path(control_dir: Path, rollout_id: int) -> Path:
    return Path(control_dir) / f"ready_{rollout_id:06d}.json"


def batch_path(control_dir: Path, rollout_id: int) -> Path:
    return Path(control_dir) / f"batch_{rollout_id:06d}.jsonl"


def update_receipt_path(control_dir: Path, rollout_id: int) -> Path:
    return Path(control_dir) / f"confirmed_update_{rollout_id:06d}.jsonl"


def confirm_training_update(control_dir: Path, rollout_id: int) -> None:
    receipt = update_receipt_path(control_dir, rollout_id)
    staged = receipt.with_suffix(".pending")
    if staged.exists():
        staged.replace(receipt)


def write_ready(control_dir: Path, rollout_id: int, router_url: str, *, model: str | None = None) -> None:
    path = ready_path(control_dir, rollout_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    info = {"rollout_id": rollout_id, "router_url": router_url, "time": time.time()}
    if model is not None:
        info["model"] = model
    tmp.write_text(json.dumps(info))
    tmp.replace(path)


def wait_for_batch(control_dir: Path, rollout_id: int, *, poll_s: float = 5.0,
                   timeout_s: float | None = None) -> list[dict[str, Any]] | None:
    """Block until the batch for `rollout_id` exists. Returns None if the loop stopped instead."""
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    batch = batch_path(control_dir, rollout_id)
    while True:
        if batch.exists():
            return read_jsonl(batch)
        if (Path(control_dir) / STOP_FILE).exists():
            return None
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError(f"no batch for rollout {rollout_id} in {control_dir} after {timeout_s}s")
        time.sleep(poll_s)
