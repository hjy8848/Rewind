"""Inventory TMax-15K without unpacking fixtures or running task code."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from autoenvscaling.baselines.tmax import parse_container_def
from autoenvscaling.trajectories.export import write_jsonl_atomic


def inventory(archive: Path):
    with ZipFile(archive) as dataset:
        tasks = defaultdict(dict)
        for member in dataset.infolist():
            task_id, separator, relative = member.filename.partition("/")
            if separator and not member.is_dir():
                tasks[task_id][relative] = member
        for task_id, files in sorted(tasks.items()):
            if "task.json" not in files:
                continue
            meta = json.loads(dataset.read(files["task.json"]))
            image, copies, post, environment, unhandled = parse_container_def(
                dataset.read(files["container.def"]).decode() if "container.def" in files else ""
            )
            build = "\n".join(post + environment)
            instruction = meta.get("description", "")
            yield {
                "task_id": task_id,
                **{key: meta.get(key) for key in (
                    "domain", "tier", "skill_type", "task_complexity", "command_complexity",
                    "scenario", "language",
                )},
                "base_image": image,
                "instruction_bytes": len(instruction.encode()),
                "fixture_bytes": sum(member.file_size for name, member in files.items()
                                     if name.startswith("fixtures/")),
                "fixture_copies": len(copies),
                "build_lines": sum(bool(line.strip()) for line in post),
                "verifier_bytes": files["test_final_state.py"].file_size if "test_final_state.py" in files else None,
                "unhandled_sections": sorted(unhandled),
                "build_or_install_signal": bool(re.search(
                    r"\b(?:make|cmake|ninja|gcc|g\+\+|cargo build|go build|mvn)\b", build, re.I
                )),
                "service_signal": bool(re.search(
                    r"\b(?:systemd|systemctl|docker compose|kubernetes|nginx|sshd|postgresql)\b",
                    build + "\n" + instruction, re.I,
                )),
                "accelerator_signal": bool(re.search(
                    r"\b(?:cuda|nvidia|rocm|gpu|ascend)\b", f"{image}\n{build}\n{instruction}", re.I
                )),
            }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--zip", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(f"Inventoried {write_jsonl_atomic(args.out, inventory(args.zip))} TMax tasks")


if __name__ == "__main__":
    main()
