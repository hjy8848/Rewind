"""Reuse the k=0 evaluation harness on a frozen pre-training hard set."""

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from random import Random

from autoenvscaling.config import CalibrationSettings
from autoenvscaling.rewind.evaluation.tb21_runner import evaluate

DEFAULT_BAND_LOW = CalibrationSettings().band_low


def hard_task_names(scan_path: Path, *, band_low=DEFAULT_BAND_LOW) -> list[str]:
    names = set()
    for line in scan_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        point = row.get("value", row)
        if not isinstance(point, dict):
            continue
        mean = point.get("mean") if point.get("k") == 0 else point.get("p0")
        if mean is not None and mean < band_low:
            task_id = point.get("task_id") or row["id"].split("/", 1)[0].rsplit("-", 1)[0]
            names.add(task_id)
    if not names:
        raise ValueError("the frozen pre-training hard set is empty")
    return sorted(names)


def freeze_holdout(scan_path: Path, output: Path, *, size=None, seed=0) -> list[str]:
    band_low = DEFAULT_BAND_LOW
    names = hard_task_names(scan_path, band_low=band_low)
    if size is not None:
        if not 1 <= size <= len(names):
            raise ValueError("holdout size exceeds the number of eligible tasks")
        names = sorted(Random(seed).sample(names, size))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump({"task_ids": names, "band_low": band_low, "seed": seed,
                   "source_sha256": sha256(scan_path.read_bytes()).hexdigest()}, stream, indent=2)
        stream.write("\n")
    return names


def load_holdout(path: Path) -> tuple[set[str], str]:
    raw = path.read_bytes()
    ids = json.loads(raw).get("task_ids")
    if not isinstance(ids, list) or not ids or not all(isinstance(name, str) and name for name in ids):
        raise ValueError(f"invalid frozen holdout file: {path}")
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate task IDs in frozen holdout: {path}")
    return set(ids), sha256(raw).hexdigest()


async def evaluate_heldout(settings, *, dataset: Path, holdout: Path, **kwargs):
    names = sorted(load_holdout(holdout)[0])
    missing = [name for name in names if not (dataset / name / "task.toml").is_file()]
    if missing:
        raise ValueError(f"held-out tasks missing from dataset: {', '.join(missing)}")
    selected = replace(settings, benchmark="tb2.1", dataset_override=str(dataset.resolve()),
                       task_names=names, n_tasks=len(names))
    report = await evaluate(selected, **kwargs)
    report["benchmark"] = "rewind-heldout-p0-below-band"
    report["heldout_tasks"] = names
    return report
