"""Render four REWIND paper figures and an appendix from experiment logs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median


def read_rows(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _fixtures():
    scans = [{"model": model, "p0": value, "task_category": category,
              "positive": [{"k": 1, "mean": value + 0.2}, {"k": 2, "mean": value + 0.4}]}
             for model in ("4B", "9B", "35B-A3B") for value, category in
             ((0.0, "multi_stage_build"), (0.2, "root_cause_debug"), (0.4, "atomic_algorithm"))]
    groups = [{"condition": condition, "step": step, "k_star": max(0, 3-step), "n_steps": depth,
               "valid_group": condition == "rewind" or depth <= 4}
              for condition in ("b1", "rewind") for step in range(1, 5) for depth in (4, 6, 8)]
    budgets = [{"condition": name, "admitted": 20 + 10 * i, "api_cost_usd": 35,
                "gpu_hours": 20, "n_steps": [3, 4, 6, 6, 8][:3+i]}
               for i, name in enumerate(("b1", "rewind"))]
    checkpoints = [{"condition": condition, "gpu_hours": h, "complete_task_mean": 0.2 + i / 25 + h/100,
                    "mean_ci95": [0.16 + i / 25 + h/100, 0.24 + i / 25 + h/100]}
                   for i, condition in enumerate(("b0", "b1", "b2", "b3", "rewind"))
                   for h in (0, 10, 20)]
    return scans, groups, budgets, checkpoints


def render(out: Path, scans, groups, budgets, checkpoints) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    groups = [row for row in groups if row.get("phase", "train") == "train"]

    def save(figure, name):
        for suffix in ("pdf", "png"):
            figure.savefig(out / f"{name}.{suffix}", dpi=240, bbox_inches="tight")
        plt.close(figure)

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    models = defaultdict(list)
    for row in scans:
        models[row["model"]].append(row["p0"] == 0)
    left.bar(list(models), [fmean(values) for values in models.values()])
    left.set(ylabel="Fraction with zero reward at k=0", ylim=(0, 1), xlabel="Solver size")
    stages = defaultdict(dict)
    for row in groups:
        if row["condition"] == "rewind" and row["n_steps"]:
            stages[row["step"]][row.get("task_id", str(row["n_steps"]))] = row
    steps = sorted(stages)
    for name, statistic in (("Median k*/n", lambda rows: median(r["k_star"]/r["n_steps"] for r in rows)),
                            ("Fraction at k*=0", lambda rows: fmean(r["k_star"] == 0 for r in rows))):
        right.plot(steps, [statistic(stages[step].values()) for step in steps], label=name)
    right.set(xlabel="Solver update", ylim=(0, 1))
    if steps:
        right.legend()
    save(fig, "figure1_difficulty_and_staircase")

    fig, axis = plt.subplots(figsize=(6, 3.8), layout="constrained")
    by_condition = defaultdict(lambda: defaultdict(list))
    for row in groups:
        by_condition[row["condition"]][row["n_steps"]].append(row["valid_group"])
    for condition, depths in by_condition.items():
        axis.plot(sorted(depths), [fmean(depths[n]) for n in sorted(depths)], marker="o", label=condition)
    axis.set(xlabel="Oracle steps", ylabel="Fraction of groups with reward variance", ylim=(0, 1.05))
    if by_condition:
        axis.legend()
    save(fig, "figure2_valid_groups")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for axis, key, label in zip(axes[:2], ("api_cost_usd", "gpu_hours"),
                                ("Admitted tasks per API dollar", "Admitted tasks per GPU hour"), strict=True):
        observed = [row for row in budgets if row[key] > 0]
        axis.bar([r["condition"] for r in observed], [r["admitted"] / r[key] for r in observed])
        axis.set_ylabel(label)
    for row in budgets:
        if row["n_steps"]:
            axes[2].hist(row["n_steps"], bins=range(12), histtype="step", label=row["condition"])
    axes[2].set(xlabel="Oracle steps in training pool", ylabel="Tasks")
    if any(row["n_steps"] for row in budgets):
        axes[2].legend()
    save(fig, "figure3_efficiency")

    fig, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    series = defaultdict(list)
    for row in checkpoints:
        if row["complete_task_mean"] is not None:
            series[row["condition"]].append(row)
    for condition, rows in series.items():
        rows.sort(key=lambda row: row["gpu_hours"])
        line, = axis.plot([r["gpu_hours"] for r in rows], [r["complete_task_mean"] for r in rows],
                          marker="o", label=condition)
        final = rows[-1]
        if final.get("mean_ci95"):
            lo, hi = final["mean_ci95"]
            axis.vlines(final["gpu_hours"], lo, hi, color=line.get_color(), lw=2)
    axis.set(xlabel="Total GPU hours", ylabel="Terminal-Bench 2.1 mean reward", ylim=(-0.02, 1.02))
    if series:
        axis.legend()
    save(fig, "figure4_benchmark_vs_budget")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for row in scans:
        category = row.get("task_category")
        points = row.get("positive", [])
        if points and category in {"multi_stage_build", "root_cause_debug", "atomic_algorithm"}:
            axis = axes[int(category != "multi_stage_build")]
            axis.plot([0, *(p["k"] for p in points)], [row["p0"], *(p["mean"] for p in points)], alpha=0.55)
    for axis, label in zip(axes, ("Multi-stage builds", "Debugging and atomic algorithms"), strict=True):
        axis.set(title=label, xlabel="Start k", ylabel="Mean reward", ylim=(-0.02, 1.02))
    save(fig, "appendix_start_curves")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--mock", action="store_true")
    for source in ("scans", "groups", "budgets", "checkpoints"):
        cli.add_argument(f"--{source}", type=Path, nargs="+")
    args = cli.parse_args(argv)
    if args.mock:
        rows = _fixtures()
    else:
        inputs = (args.scans, args.groups, args.budgets, args.checkpoints)
        if not all(inputs):
            cli.error("supply all four JSONL inputs or --mock")
        rows = [[row for path in paths for row in read_rows(path)] for paths in inputs]
    render(args.out, *rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
