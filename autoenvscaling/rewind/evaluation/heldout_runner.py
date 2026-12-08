"""Reuse the k=0 evaluation harness on a frozen pre-training hard set."""

import json
import shutil
from collections.abc import Sequence
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import fmean

from autoenvscaling.config import CalibrationSettings, Settings
from autoenvscaling.rewind.evaluation.tb21_runner import evaluate, task_bootstrap_ci
from autoenvscaling.rewind.oracle.step_parser import parse_task
from autoenvscaling.tasks import HarborTask
from autoenvscaling.validation.contamination import split_sources

DEFAULT_BAND_LOW = CalibrationSettings().band_low
SLICEABLE = "sliceable"
NON_SLICEABLE = "non_sliceable"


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


def tag_holdout_tasks(dataset: Path, task_ids: Sequence[str]) -> dict[str, str]:
    """Tag each holdout task as 'sliceable' (oracle parses >=3 steps) or 'non_sliceable'."""
    tags: dict[str, str] = {}
    for task_id in task_ids:
        task_dir = Path(dataset) / task_id
        if not (task_dir / "task.toml").is_file():
            raise ValueError(f"held-out task missing from dataset: {task_id}")
        parsed = parse_task(HarborTask(task_dir))
        tags[task_id] = SLICEABLE if parsed.n_steps >= 3 else NON_SLICEABLE
    return tags


def freeze_holdout(scan_path: Path, output: Path, *, size=None, seed=0,
                   dataset: Path | None = None) -> list[str]:
    band_low = DEFAULT_BAND_LOW
    names = hard_task_names(scan_path, band_low=band_low)
    if size is not None:
        if not 1 <= size <= len(names):
            raise ValueError("holdout size exceeds the number of eligible tasks")
        names = sorted(Random(seed).sample(names, size))
    payload: dict[str, object] = {
        "task_ids": names,
        "band_low": band_low,
        "seed": seed,
        "source_sha256": sha256(scan_path.read_bytes()).hexdigest(),
    }
    if dataset is not None:
        payload["dataset_dir"] = str(Path(dataset).resolve())
        payload["task_tags"] = tag_holdout_tasks(dataset, names)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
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


def load_holdout_tags(holdout: Path, dataset: Path | None = None) -> dict[str, str]:
    """Return {task_id: 'sliceable' | 'non_sliceable'} from holdout metadata or dataset."""
    data = json.loads(holdout.read_bytes())
    task_ids = data.get("task_ids") or []
    raw_tags = data.get("task_tags")
    if isinstance(raw_tags, dict) and all(
        tid in raw_tags and raw_tags[tid] in (SLICEABLE, NON_SLICEABLE) for tid in task_ids
    ):
        return {tid: str(raw_tags[tid]) for tid in task_ids}
    if dataset is None:
        recorded = data.get("dataset_dir")
        if recorded:
            dataset = Path(recorded)
    if dataset is None:
        raise ValueError("holdout has no task_tags and no dataset directory was provided")
    return tag_holdout_tasks(dataset, task_ids)


def build_holdout_contamination_dir(
    holdout: Path,
    dataset_dirs: Sequence[Path],
    dest_dir: Path,
) -> Path:
    """Materialize held-out task instruction.md files into dest_dir for 13-gram dedup."""
    task_ids = sorted(load_holdout(holdout)[0])
    roots = [Path(d) for d in dataset_dirs if d is not None]
    data = json.loads(holdout.read_bytes())
    if data.get("dataset_dir"):
        recorded = Path(data["dataset_dir"])
        if recorded not in roots:
            roots.append(recorded)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    missing: list[str] = []
    for task_id in task_ids:
        found: Path | None = None
        for root in roots:
            candidate = root / task_id / "instruction.md"
            if candidate.is_file():
                found = candidate
                break
        if found is None:
            missing.append(task_id)
            continue
        target = dest_dir / task_id / "instruction.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(found, target)
    if missing:
        raise ValueError(f"held-out task instructions missing for contamination index: {', '.join(missing)}")
    return dest_dir


def configure_heldout_contamination(
    settings: Settings,
    *,
    holdout: Path,
    dataset_dirs: Sequence[Path],
    dest_dir: Path,
) -> str:
    """Ensure 13-gram contamination checks compare against BOTH TB 2.1 and frozen holdout."""
    frozen_dir = build_holdout_contamination_dir(holdout, dataset_dirs, dest_dir).resolve()
    existing = split_sources(settings.validation.heldout_dataset)
    if not existing:
        existing = ["terminal-bench@2.1"]
    frozen_str = str(frozen_dir)
    if frozen_str not in existing:
        existing.append(frozen_str)
    combined = ",".join(existing)
    settings.validation.heldout_dataset = combined
    return combined


def group_scores_by_tag(tasks: Sequence[dict], *, repeats: int, seed: int = 0) -> dict[str, dict]:
    """Compute grouped mean + bootstrap CI95 for sliceable vs non_sliceable holdout tasks."""
    grouped: dict[str, dict] = {}
    for tag in (SLICEABLE, NON_SLICEABLE):
        subset = [t for t in tasks if t.get("slice_tag") == tag]
        complete = [t["mean"] for t in subset if len(t.get("rewards", [])) == repeats]
        grouped[tag] = {
            "n_tasks": len(subset),
            "complete_tasks": len(complete),
            "mean": fmean(complete) if complete else None,
            "mean_ci95": task_bootstrap_ci(complete, seed=seed) if complete else None,
            "task_ids": [t["task_id"] for t in subset],
        }
    return grouped


async def evaluate_heldout(settings, *, dataset: Path, holdout: Path, **kwargs):
    names = sorted(load_holdout(holdout)[0])
    missing = [name for name in names if not (dataset / name / "task.toml").is_file()]
    if missing:
        raise ValueError(f"held-out tasks missing from dataset: {', '.join(missing)}")
    tags = load_holdout_tags(holdout, dataset=dataset)
    selected = replace(settings, benchmark="tb2.1", dataset_override=str(dataset.resolve()),
                       task_names=names, n_tasks=len(names))
    report = await evaluate(selected, **kwargs)
    for task_entry in report.get("tasks", []):
        tid = task_entry.get("task_id")
        if tid in tags:
            task_entry["slice_tag"] = tags[tid]
    repeats = kwargs.get("repeats", 1)
    seed = kwargs.get("seed", 0)
    report["benchmark"] = "rewind-heldout-p0-below-band"
    report["heldout_tasks"] = names
    report["task_tags"] = tags
    report["grouped_scores"] = group_scores_by_tag(report.get("tasks", []), repeats=repeats, seed=seed)
    return report
