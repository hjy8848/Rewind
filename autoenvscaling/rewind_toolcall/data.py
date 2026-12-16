"""Build the initial task pool from LARK-Lab/EnvFactory-RL (Apache-2.0).

    python -m autoenvscaling.rewind_toolcall.data fetch --out data/toolcall/envfactory_rows.jsonl.gz
    python -m autoenvscaling.rewind_toolcall.data build --rows ... --tools <EnvFactory/tools> --out data/toolcall/pool.jsonl

A row is kept when its reference has at least --min-calls calls, replays without errors, is
deterministic, reaches the stored final state, has at least --min-dependent calls that use an
earlier result, and passes the checks in `oracle.build_task`.
"""

import argparse
import gzip
import json
import re
import time
import urllib.request
from collections import Counter
from hashlib import sha256
from pathlib import Path

from .env import ToolLibrary
from .holdout import Holdout
from .oracle import OBSERVATION_CHARS, InvalidTask, ToolCallTask, build_task

ROWS_URL = ("https://datasets-server.huggingface.co/rows?dataset=LARK-Lab/EnvFactory-RL"
            "&config=default&split=train&offset={}&length=100")


def fetch(out: Path) -> None:
    def page(offset):
        for attempt in range(6):
            try:
                request = urllib.request.Request(ROWS_URL.format(offset), headers={
                    "User-Agent": "research-client", "Accept-Encoding": "gzip"})
                with urllib.request.urlopen(request, timeout=120) as response:
                    body = response.read()
                    if response.headers.get("Content-Encoding") == "gzip":
                        body = gzip.decompress(body)
                return json.loads(body)
            except OSError:
                time.sleep(5 * (attempt + 1))
        raise SystemExit(f"Gave up at offset {offset}")

    out.parent.mkdir(parents=True, exist_ok=True)
    offset, total = 0, None
    with gzip.open(out, "wt", encoding="utf-8") as stream:
        while total is None or offset < total:
            payload = page(offset)
            total = payload["num_rows_total"]
            for item in payload["rows"]:
                if item.get("truncated_cells"):
                    raise SystemExit(f"Row {item['row_idx']} came back truncated")
                stream.write(json.dumps(item["row"], ensure_ascii=False) + "\n")
            offset += 100


def read_rows(path: Path) -> list[dict]:
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def decode(value):
    while isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            break
    return value


def spec_from_row(index: int, row: dict) -> dict:
    kwargs = row["extra_info"]["mcp_factory_kwargs"]
    calls = decode(row["reward_model"]["ground_truth"])
    servers = list(dict.fromkeys([*decode(kwargs["mcp_servers"]), *(c["name"].split("-")[0] for c in calls)]))
    initial = {name: decode(value) for name, value in decode(kwargs["initial_config"]).items()}
    final = {name: decode(value) for name, value in decode(kwargs["final_config"]).items()}
    return {"task_id": f"envfactory/{index}", "servers": servers, "instruction": decode(row["prompt"]),
            "initial": {s: initial[s] for s in servers if s in initial}, "calls": calls,
            "expected": {s: final[s] for s in servers if s in final}}


def _values(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _values(item)
    elif isinstance(value, list):
        for item in value:
            yield from _values(item)
    else:
        yield value


def dependent_calls(task: ToolCallTask) -> int:
    """Calls with an argument found in an earlier result but not in the request or earlier arguments.

    A string heuristic: it estimates how often a later step needs what an earlier step returned.
    """
    request = " ".join(str(m.get("content", "")) for m in task.instruction).lower()
    seen, count = set(), 0
    for index, call in enumerate(task.calls):
        found = False
        for value in _values(call["arguments"]):
            if isinstance(value, bool) or value is None:
                continue
            text = str(value)
            if len(text) < 3 or text.lower() in request or text in seen:
                continue
            pattern = re.compile(r"(?<![A-Za-z0-9])" + re.escape(json.dumps(text, ensure_ascii=False)[1:-1])
                                 + r"(?![A-Za-z0-9])")
            found = found or any(pattern.search(result) for result in task.results[:index])
        count += found
        seen.update(str(v) for v in _values(call["arguments"]))
    return count


def row_digest(row: dict) -> str:
    return sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def build_pool(rows: list[dict], library: ToolLibrary, *, min_calls: int = 4, min_dependent: int = 1,
               observation_chars: int = OBSERVATION_CHARS, holdout: Holdout | None = None):
    """Return (kept specs, rejection counts). Kept specs carry the source row's digest."""
    kept, rejected, requests = [], Counter(), set()
    for index, row in enumerate(rows):
        spec = spec_from_row(index, row)
        if len(spec["calls"]) < min_calls:
            rejected["too few calls"] += 1
            continue
        request = json.dumps(spec["instruction"], sort_keys=True)
        if request in requests:
            rejected["duplicate request"] += 1
            continue
        if holdout is not None and holdout.overlaps(spec["instruction"]):
            rejected["overlaps evaluation data"] += 1
            continue
        try:
            task = build_task(library, spec, observation_chars=observation_chars)
        except InvalidTask as exc:
            rejected[str(exc).split(":")[0]] += 1
            continue
        except Exception as exc:  # third-party tool code can raise anything
            rejected[f"crash {type(exc).__name__}"] += 1
            continue
        dependent = dependent_calls(task)
        if dependent < min_dependent:
            rejected["no dependent call"] += 1
            continue
        requests.add(request)
        kept.append({**task.spec(), "row": index, "row_sha256": row_digest(row),
                     "dependent_calls": dependent, "startable_k": task.startable_k,
                     "changes_state": library.session(task.servers, task.initial).state() != task.expected})
    return kept, rejected


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_specs(path: Path) -> list[dict]:
    specs = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if len({spec["task_id"] for spec in specs}) != len(specs):
        raise ValueError(f"Duplicate task ids in {path}")
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("fetch")
    command.add_argument("--out", type=Path, required=True)
    command = commands.add_parser("build")
    command.add_argument("--rows", type=Path, required=True)
    command.add_argument("--tools", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--min-calls", type=int, default=4)
    command.add_argument("--min-dependent", type=int, default=1)
    command.add_argument("--holdout", type=Path, help="BFCL data directory; overlapping requests are dropped")
    command.add_argument("--manifest", type=Path, help="also write task ids and row digests (small, committable)")
    command.add_argument("--expect", type=Path, help="fail unless the kept rows match this manifest")
    args = parser.parse_args()
    if args.command == "fetch":
        fetch(args.out)
        return
    kept, rejected = build_pool(
        read_rows(args.rows), ToolLibrary(args.tools), min_calls=args.min_calls,
        min_dependent=args.min_dependent, holdout=Holdout(args.holdout) if args.holdout else None,
    )
    write_jsonl(args.out, kept)
    summary = [{"task_id": s["task_id"], "row_sha256": s["row_sha256"]} for s in kept]
    if args.manifest:
        write_jsonl(args.manifest, summary)
    print(json.dumps({"kept": len(kept), "state_changing": sum(s["changes_state"] for s in kept),
                      "rejected": dict(rejected.most_common())}, indent=2))
    if args.expect and load_specs(args.expect) != summary:
        raise SystemExit("The built pool differs from the expected manifest")


if __name__ == "__main__":
    main()
