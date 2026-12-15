"""Scan the official AppWorld train split and validate REWIND starts without model inference."""

import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import monotonic
from uuid import uuid4

from autoenvscaling.rewind.runtime import append_jsonl, load_jsonl_rows
from autoenvscaling.trajectories.export import write_jsonl_atomic

from .oracle import verify_task
from .world import train_ids


def scan_one(task_id, *, experiment, timeout, seed):
    started = monotonic()
    try:
        row = verify_task(task_id, experiment=experiment, timeout=timeout, seed=seed)
    except Exception as exc:
        row = {"task_id": task_id, "error": f"{type(exc).__name__}: {exc}"}
    return {**row, "wall_s": round(monotonic() - started, 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="AppWorld root with official train data")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--difficulty", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--task", action="append", help="Use only these official train IDs")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=30, help="Seconds per AppWorld execution")
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args()
    if args.workers < 1 or args.timeout < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers, timeout and limit must be positive")
    root = args.root.resolve()
    os.environ["APPWORLD_ROOT"] = str(root)
    tasks = train_ids(difficulty=args.difficulty)
    if args.task:
        invalid = set(args.task) - set(tasks)
        if invalid:
            parser.error(f"Tasks outside train at this difficulty: {sorted(invalid)}")
        requested = set(args.task)
        tasks = [task for task in tasks if task in requested]
    tasks = tasks[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    rows_path = args.out / "oracle.jsonl"
    metadata_path = args.out / "run_meta.json"
    meta = {"appworld": version("appworld"), "data_version": (root / "data/version.txt").read_text().strip(),
            "train_sha256": sha256((root / "data/datasets/train.txt").read_bytes()).hexdigest(),
            "difficulty": args.difficulty, "tasks": tasks, "seed": args.seed, "timeout": args.timeout}
    source = root / "data/rewind_source.json"
    if source.is_file():
        meta["bundle_sha256"] = json.loads(source.read_text())["bundle_sha256"]
    if metadata_path.exists() and json.loads(metadata_path.read_text()) != meta:
        parser.error("This output directory contains a different scan configuration")
    metadata_path.write_text(json.dumps(meta, indent=2) + "\n")
    existing = load_jsonl_rows(rows_path, allow_truncated_tail=True)
    if rows_path.is_file():
        write_jsonl_atomic(rows_path, existing)
    rows = {row["task_id"]: row for row in existing}
    todo = [task for task in tasks if task not in rows or "error" in rows[task]]
    experiment = f"rewind-oracle/{uuid4().hex}"
    verify = partial(scan_one, experiment=experiment, timeout=args.timeout, seed=args.seed)
    if todo:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(verify, task) for task in todo]
            for future in as_completed(futures):
                row = future.result()
                rows[row["task_id"]] = row
                append_jsonl(rows_path, row, fsync=True)
                print(row["task_id"], "error" if "error" in row else
                      f"replay={row['replayed']} starts={len(row['starts'])}", flush=True)

    print(json.dumps({"tasks": len(tasks), "replayed": sum(bool(r.get("replayed")) for r in rows.values()),
                      "with_rewind": sum(len(r.get("starts", [])) > 1 for r in rows.values()),
                      "errors": sum("error" in r for r in rows.values())}, sort_keys=True))
    return int(any("error" in r for r in rows.values()))


if __name__ == "__main__":
    raise SystemExit(main())
