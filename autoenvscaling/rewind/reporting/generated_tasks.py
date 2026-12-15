"""Summarize generated_task_audit.jsonl files by experimental condition."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from autoenvscaling.rewind.runtime import load_jsonl_rows


def summarize(paths: list[Path]) -> dict:
    conditions = defaultdict(list)
    for path in paths:
        rows = {}
        for row in load_jsonl_rows(path, allow_truncated_tail=True):
            rows.setdefault(row["trajectory_id"], {}).update(row)
        for row in rows.values():
            conditions[row["condition"]].append(row)

    summary = {}
    for condition, rows in sorted(conditions.items()):
        steps = [r["oracle_steps"] for r in rows if r["oracle_steps"] is not None]
        starts = Counter(r["k_star"] for r in rows if r["k_star"] is not None)
        summary[condition] = {
            "generated": len(rows),
            "validated": sum(r["validation_passed"] is True for r in rows),
            "admitted": sum(r["admitted"] is True for r in rows),
            "b1_measured": sum(r["would_b1_admit"] is not None for r in rows),
            "would_b1_admit": sum(r["would_b1_admit"] is True for r in rows),
            "k_star_counts": dict(sorted(starts.items())),
            "oracle_steps_measured": len(steps),
            "mean_oracle_steps": fmean(steps) if steps else None,
            "api_cost_usd": round(sum(r["api_cost_usd"] for r in rows), 8),
        }
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    for path in args.audit:
        if not path.is_file():
            parser.error(f"audit file not found: {path}")
    report = json.dumps(summarize(args.audit), indent=2) + "\n"
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    else:
        print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
