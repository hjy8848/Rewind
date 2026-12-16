"""Run BFCL's own multi-turn generation and scoring against a served checkpoint.

    pip install bfcl-eval        # in a separate environment from training
    python -m autoenvscaling.rewind_toolcall.evaluate run --model Qwen/Qwen3-8B-FC --out runs/eval/step0 \
        --host 127.0.0.1 --port 8000 --checkpoint step0
    python -m autoenvscaling.rewind_toolcall.evaluate summary --out runs/eval/step0

This only calls the official `bfcl` command and reads its score files; nothing is re-implemented.
Evaluation output must live outside the training directories.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path


def commands(model: str, category: str, *, extra_generate=()) -> list[list[str]]:
    return [
        ["bfcl", "generate", "--model", model, "--test-category", category, "--skip-server-setup",
         *extra_generate],
        ["bfcl", "evaluate", "--model", model, "--test-category", category],
    ]


def run(args, *, execute=subprocess.run) -> None:
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "pool.jsonl").exists() or (out / "rollouts.jsonl").exists():
        raise SystemExit("Use a separate directory: --out already holds training files")
    env = os.environ | {"BFCL_PROJECT_ROOT": str(out), "LOCAL_SERVER_ENDPOINT": args.host,
                        "LOCAL_SERVER_PORT": str(args.port)}
    (out / "evaluation.json").write_text(json.dumps(
        {"model": args.model, "category": args.category, "checkpoint": args.checkpoint}, indent=2) + "\n",
        encoding="utf-8")
    for command in commands(args.model, args.category, extra_generate=args.generate_arg):
        execute(command, check=True, env=env)


def summarize(out: Path) -> dict:
    """The first line of each BFCL score file is its overall record."""
    result = {}
    for path in sorted(out.glob("score/**/*multi_turn*_score.json")):
        with path.open(encoding="utf-8") as stream:
            head = json.loads(stream.readline())
        result[path.stem.removesuffix("_score")] = {
            key: head[key] for key in ("accuracy", "correct_count", "total_count")}
    if not result:
        raise FileNotFoundError(f"No multi-turn score files under {out / 'score'}")
    total = sum(r["total_count"] for r in result.values())
    result["overall"] = {"correct_count": sum(r["correct_count"] for r in result.values()), "total_count": total}
    result["overall"]["accuracy"] = result["overall"]["correct_count"] / total
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("run")
    command.add_argument("--model", required=True, help="BFCL model name, e.g. Qwen/Qwen3-8B-FC")
    command.add_argument("--category", default="multi_turn")
    command.add_argument("--checkpoint", required=True, help="label recorded with the results")
    command.add_argument("--host", required=True)
    command.add_argument("--port", type=int, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--generate-arg", action="append", default=[], help="passed to `bfcl generate`")
    command = sub.add_parser("summary")
    command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    else:
        print(json.dumps(summarize(args.out), indent=2))


if __name__ == "__main__":
    main()
