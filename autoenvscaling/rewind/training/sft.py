"""Run the original Miles cold-start preset against the shared budget."""

import argparse
import tomllib
from pathlib import Path

from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.training.miles.__main__ import main as miles_main


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("cmd/rewind/base.toml"))
    parser.add_argument("--out", required=True, type=Path, help="B2 experimental run directory")
    args, miles_args = parser.parse_known_args(argv)
    if miles_args[:1] == ["--"]:
        miles_args.pop(0)
    config = tomllib.loads(args.base.read_text(encoding="utf-8"))
    if config["gpus"] < 1 or config["budget"]["gpu_hours_total"] <= 0:
        parser.error("B2 SFT requires positive gpus and budget.gpu_hours_total")
    ledger = BudgetLedger(args.out / "budget_ledger.jsonl", args.out.name,
                          config["budget"]["gpu_hours_total"], gpus=config["gpus"])
    if ledger.should_stop():
        parser.error("the experiment already reached its GPU budget")
    with ledger.measure("sft_collect"):
        return miles_main(["run", "--preset", "cold-start", *miles_args])


if __name__ == "__main__":
    raise SystemExit(main())
