"""Train one experiment arm through the existing veRL bridge.

    python -m autoenvscaling.rewind_toolcall.train --arm ours --tools <EnvFactory/tools> \
        --pool data/toolcall/pool.jsonl --holdout <bfcl data dir> --out runs/toolcall/ours \
        --bridge-dir <dir> --gpus 8

All arms share the initial pool, seed, Solver settings, Proposer and budgets.
"""

import argparse
import asyncio
import json
import tomllib
from pathlib import Path
from random import Random

from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.rewind.training.bottleneck import BottleneckConfig
from autoenvscaling.rewind.training.staircase_pool import StaircaseConfig
from autoenvscaling.rewind_pddl.rewind.loop import LoopConfig
from autoenvscaling.training.verl.bridge import VerlBridgeTrainer

from .data import load_specs
from .env import ToolLibrary
from .holdout import Holdout
from .loop import ARMS, ToolCallLoop, ToolCallPool, task_from_spec
from .ordinary import SynthesisConfig
from .proposer import Generator
from .rollouts import Rollouts
from .solver import EpisodeConfig
from .targeted import TargetedConfig

CONFIG = Path("cmd/rewind_toolcall/base.toml")


def load_config(path: Path, arm: str, *, steps: int | None = None):
    """(LoopConfig, budget, proposer settings, synthesis enabled) for one arm; see also `load_targeted`."""
    with path.open("rb") as stream:
        contents = tomllib.load(stream)
    mode, synthesis = ARMS[arm]
    budget = contents.pop("budget")
    proposer = contents.pop("proposer")
    episode = EpisodeConfig(**contents.pop("episode"))
    staircase = StaircaseConfig(**contents.pop("staircase"))
    bottleneck = BottleneckConfig(**contents.pop("bottleneck") | {"enabled": arm == "ours"})
    contents.pop("targeted", None)
    contents.pop("synthesis", None)
    if steps is not None:
        contents["total_steps"] = steps
    cfg = LoopConfig(mode=mode, online_calibration=True, episode=episode, staircase=staircase,
                     bottleneck=bottleneck, **contents)
    return cfg, budget, proposer, synthesis


def load_synthesis(path: Path) -> SynthesisConfig:
    with path.open("rb") as stream:
        return SynthesisConfig(**tomllib.load(stream).get("synthesis", {}))


def load_targeted(path: Path, arm: str) -> TargetedConfig:
    with path.open("rb") as stream:
        return TargetedConfig(**tomllib.load(stream).get("targeted", {}) | {"enabled": arm == "targeted"})


async def train(args):
    cfg, budget, proposer, synthesis = load_config(args.config, args.arm, steps=args.steps)
    holdout = Holdout(args.holdout) if args.holdout else None
    if holdout is None and not args.no_holdout_check:
        raise SystemExit("Pass --holdout <BFCL data dir>, or --no-holdout-check for a smoke run")
    if holdout is not None:
        holdout.assert_outside(args.pool, args.tools)
    specs = load_specs(args.pool)
    if holdout is not None:
        dropped = [s["task_id"] for s in specs if holdout.overlaps(s["instruction"])]
        if dropped:
            raise SystemExit(f"{len(dropped)} pool tasks overlap the evaluation data: {dropped[:10]}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "run.json").write_text(json.dumps(
        {"arm": args.arm, "pool_tasks": len(specs), "holdout_checked": holdout is not None,
         "seed": cfg.seed, "steps": cfg.total_steps}, indent=2) + "\n", encoding="utf-8")
    ledger = BudgetLedger(args.out / "budget.jsonl", "toolcall-train", budget["gpu_hours_total"], gpus=args.gpus)
    pool = ToolCallPool(cfg.pool_capacity, ToolLibrary(args.tools.resolve()), {s["task_id"]: s for s in specs},
                        extra_capacity=cfg.bottleneck.extra_capacity)
    generate = (Generator(args.out, proposer, args.proposer_endpoint, holdout=holdout) if synthesis else None)
    trainer = VerlBridgeTrainer(args.bridge_dir, public_base_url=args.public_base_url)
    loop = ToolCallLoop(cfg, pool, trainer, Rollouts(args.out / "rollouts.jsonl", ledger), ledger,
                        args.out, generate=generate, targeted=load_targeted(args.config, args.arm),
                        synthesis=load_synthesis(args.config))
    entries = list(specs)
    Random(cfg.seed).shuffle(entries)  # same seed => same admission order in every arm
    await loop.run(entries, task_factory=task_from_spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=tuple(ARMS), required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--tools", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bridge-dir", type=Path, required=True)
    parser.add_argument("--public-base-url")
    parser.add_argument("--proposer-endpoint")
    parser.add_argument("--holdout", type=Path)
    parser.add_argument("--no-holdout-check", action="store_true")
    parser.add_argument("--gpus", type=int, required=True)
    parser.add_argument("--steps", type=int)
    asyncio.run(train(parser.parse_args()))


if __name__ == "__main__":
    main()
