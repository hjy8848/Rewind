"""Prepare seeded train and scan splits from the official IPC 2023 generators."""

import argparse
import json
import os
import shlex
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from ..pddl.model import Domain
from ..pddl.parser import parse_domain, parse_problem
from . import manifest

IPC_COMMIT = "19d6a8ad4b354328154a2cc1f1a95f7c09fa9db6"
CORE = ("sokoban", "floortile", "childsnack", "spanner", "blocksworld")
GENERALIZATION = ("rovers", "transport", "satellite", "ferry", "miconic")
DIFFICULTIES = ("easy", "medium", "hard")


def verify_source(source: Path) -> None:
    result = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    if result != IPC_COMMIT:
        raise ValueError(f"Expected IPC 2023 commit {IPC_COMMIT}, found {result}")
    changes = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                      cwd=source, text=True)
    if changes:
        raise ValueError(f"The pinned IPC checkout has modified tracked files: {source}")


def copy_entry(source: Path, root: Path, relative: Path, domain: Domain, *,
               difficulty: str, generator: str, params: dict[str, int] | None = None,
               seed: int | None = None) -> manifest.Entry:
    problem = parse_problem(source, domain)
    data = source.read_bytes()
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return manifest.Entry(relative.parts[0], relative.parts[1], difficulty, relative.as_posix(),
                          generator, params or {}, seed, sha256(data).hexdigest(),
                          manifest.canonical_hash(problem), len(problem.objects), IPC_COMMIT)


# The pinned scripts enumerate the official difficulty schedules in main(). Capture
# their commands in a child process. Actual generation runs only the single-task
# script, with a new seed and a scratch output directory.
_PROFILE_SCRIPT = """
import contextlib, io, json, runpy
captured = []
script = runpy.run_path('generate_all.py')
script['main'].__globals__['execute_command'] = lambda command, **kw: captured.append(command) or 0
with contextlib.redirect_stdout(io.StringIO()):
    script['main']()
print(json.dumps(captured))
"""


def _profiles(source: Path, domain: str) -> dict[str, list[dict[str, int]]]:
    if not (source / domain / "generate_all.py").is_file() or not (
        source / domain / f"{domain}.py"
    ).is_file():
        raise FileNotFoundError(f"Missing official generator or schedules for {domain}")
    output = subprocess.check_output(
        [sys.executable, "-c", _PROFILE_SCRIPT], cwd=source / domain, text=True, timeout=30,
        env={**os.environ, "PYTHONPATH": str(source)},
    )
    profiles: dict[str, list[dict[str, int]]] = {"easy": [], "medium": []}
    for command in json.loads(output):
        words = shlex.split(command) if isinstance(command, str) else command
        if f"{domain}.py" not in words:
            continue
        options = words[words.index(f"{domain}.py") + 1:]
        args = dict(zip(options[::2], options[1::2], strict=True))
        folder = args.pop("-o" if "-o" in args else "-out")
        if folder not in ("training/easy", "testing/medium"):
            continue
        args.pop("--seed")
        args.pop("-i" if "-i" in args else "-id")
        params = {key: int(value) for key, value in args.items()}
        group = profiles[folder.rsplit("/", 1)[-1]]
        if params not in group:
            group.append(params)
    if not all(profiles.values()):
        raise ValueError(f"No official easy or medium generator parameters for {domain}")
    return profiles


def _generate(source: Path, root: Path, domain_name: str, domain: Domain, split: manifest.Split,
              profiles: dict, count: int, rng: Random, excluded: set[str]) -> list[manifest.Entry]:
    result = []
    generator = source / domain_name / f"{domain_name}.py"
    with TemporaryDirectory(prefix="ipc-generator-") as tmp:
        candidate = Path(tmp) / "p00.pddl"
        for _ in range(count * 5):
            if len(result) == count:
                break
            difficulty = "easy" if len(result) % 2 == 0 else "medium"
            params = rng.choice(profiles[difficulty])
            seed = rng.randrange(2**31)
            output_flag = "-out" if domain_name in {"sokoban", "blocksworld"} else "-o"
            args = [value for key, number in params.items() for value in (key, str(number))]
            subprocess.run(
                [sys.executable, str(generator), *args, "--seed", str(seed), output_flag, tmp],
                check=True, timeout=60, stdout=subprocess.DEVNULL,
                cwd=source / domain_name, env={**os.environ, "PYTHONHASHSEED": "0"},
            )
            problem = parse_problem(candidate, domain)
            digest = manifest.canonical_hash(problem)
            if digest not in excluded:
                relative = Path(domain_name) / split / f"generated-{len(result):04}.pddl"
                result.append(copy_entry(candidate, root, relative, domain, difficulty=difficulty,
                                         generator=f"{domain_name}/{domain_name}.py", params=params,
                                         seed=seed))
                excluded.add(digest)
            candidate.unlink()
    if len(result) != count:
        raise RuntimeError(f"{domain_name}/{split}: generated {len(result)} unique tasks, expected {count}")
    return result


def prepare(source: Path, root: Path, *, train_count: int, scan_count: int, seed: int) -> None:
    verify_source(source)
    test_index = root / "official-test.jsonl"
    rows = [manifest.Entry(**json.loads(line)) for line in test_index.read_text().splitlines()]
    if {row.domain for row in rows} != set(CORE + GENERALIZATION) or any(
        row.split != "test" or row.ipc_commit != IPC_COMMIT for row in rows
    ):
        raise ValueError("Expected official test metadata from the pinned IPC repository")
    rng = Random(seed)
    for domain_name in CORE:
        domain = parse_domain(source / domain_name / "domain.pddl")
        official = sorted((source / domain_name / "training").glob("*/*.pddl"))
        train = [copy_entry(path, root, Path(domain_name) / "train" / path.name, domain,
                            difficulty=path.parent.name, generator="official") for path in official]
        manifest.assert_disjoint([*rows, *train])
        rows.extend(train)
        blocked = {row.canonical_hash for row in rows if row.domain == domain_name}
        profiles = _profiles(source, domain_name)
        rows.extend(_generate(source, root, domain_name, domain, "train", profiles, train_count,
                              rng, blocked))
        rows.extend(_generate(source, root, domain_name, domain, "scan", profiles, scan_count,
                              rng, blocked))
    manifest.assert_disjoint(rows)
    manifest.write(root / "manifest.jsonl", rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ipc", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-count", type=int, default=100)
    parser.add_argument("--scan-count", type=int, default=100)
    args = parser.parse_args()
    with manifest.process_mode("generate"):
        prepare(args.ipc.resolve(), args.out.resolve(), train_count=args.train_count,
                scan_count=args.scan_count, seed=args.seed)


if __name__ == "__main__":
    main()
