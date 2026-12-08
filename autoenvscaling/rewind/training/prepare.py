"""Freeze an evaluation cohort and then build a disjoint training manifest."""

import argparse
from pathlib import Path

from autoenvscaling.rewind.evaluation.heldout_runner import freeze_holdout
from autoenvscaling.rewind.training.train import export_prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze-holdout")
    freeze.add_argument("--scan", required=True, type=Path)
    freeze.add_argument("--out", required=True, type=Path)
    freeze.add_argument("--size", type=int)
    freeze.add_argument("--seed", type=int, default=0)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--validated", required=True, type=Path)
    prepare.add_argument("--holdout", required=True, type=Path)
    prepare.add_argument("--out", required=True, type=Path)
    prepare.add_argument("--week1-model",
                         help="solver model ID in the LiteCoder Week 1 sweep.jsonl passed to --validated")
    args = parser.parse_args()
    if args.command == "freeze-holdout":
        names = freeze_holdout(args.scan, args.out, size=args.size, seed=args.seed)
        print(f"Frozen held-out tasks: {len(names)}")
    else:
        export_prepared(args.validated, args.holdout, args.out, week1_model=args.week1_model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
