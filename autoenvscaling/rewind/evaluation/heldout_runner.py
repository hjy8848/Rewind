"""Reuse the k=0 evaluation harness on a frozen pre-training hard set."""

import json
from dataclasses import replace
from pathlib import Path

from autoenvscaling.rewind.evaluation.tb21_runner import evaluate


def hard_task_names(scan_path: Path) -> list[str]:
    names = set()
    for line in scan_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        point = row.get("value", row)
        if isinstance(point, dict) and point.get("k") == 0 and point.get("mean") == 0:
            task_id = point.get("task_id") or row["id"].split("/", 1)[0].rsplit("-", 1)[0]
            names.add(task_id)
    if not names:
        raise ValueError("the frozen pre-training hard set is empty")
    return sorted(names)


async def evaluate_heldout(settings, *, dataset: Path, frozen_scan: Path, **kwargs):
    names = hard_task_names(frozen_scan)
    missing = [name for name in names if not (dataset / name / "task.toml").is_file()]
    if missing:
        raise ValueError(f"held-out tasks missing from dataset: {', '.join(missing)}")
    selected = replace(settings, benchmark="tb2.1", dataset_override=str(dataset.resolve()),
                       task_names=names, n_tasks=len(names))
    report = await evaluate(selected, **kwargs)
    report["benchmark"] = "rewind-heldout-p0-zero"
    report["heldout_tasks"] = names
    return report
