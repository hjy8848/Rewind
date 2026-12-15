"""Thin wrappers around the official AppWorld SDK."""

import json
from hashlib import sha256
from pathlib import Path


def train_ids(*, difficulty: int | None = None) -> list[str]:
    from appworld import load_task_ids

    return load_task_ids("train", difficulty=difficulty)


def open_world(task_id: str, *, experiment: str, seed: int, timeout: int):
    from appworld import AppWorld

    return AppWorld(task_id=task_id, experiment_name=experiment, ground_truth_mode="full",
                    random_seed=seed, timeout_seconds=timeout)


def application_state(world) -> str:
    """Hash the SDK's persisted model state, leaving completion and session bookkeeping aside."""
    path = Path(world.output_db_home_path_on_disk) / "model_hashes.json"
    hashes = json.loads(path.read_text())
    state = {
        app: {model: value for model, value in models.items()
              if model not in {"AccessToken", "RefreshToken", "Token", "Session"}}
        for app, models in hashes.items()
        if app not in {"admin", "api_docs", "supervisor"}
    }
    return sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()


def evaluation(world) -> dict:
    completed = world.task_completed()
    tracker = world.evaluate()
    return {"success": tracker.num_tests > 0 and tracker.success,
            "passed": tracker.pass_count, "total": tracker.num_tests, "completed": completed}
