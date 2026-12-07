"""Write the week-one decision table and a seeded audit sample."""

import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from random import Random
from statistics import fmean, pstdev


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _format(value):
    return f"{value:.1%}" if value is not None else "N/A"


def write_reports(out: Path, rows: list[dict], *, seed: int) -> None:
    scored = [row for row in rows if row.get("p0") is not None]
    scanned = [row for row in scored if row.get("positive")]
    zero = _ratio(sum(row["p0"] == 0 for row in scored), len(scored))
    recovered = _ratio(sum(any(0.25 <= p["mean"] <= 0.75 and p["std"] >= 0.1
                               for p in row["positive"]) for row in scanned), len(scanned))
    eligible = [row for row in rows if row.get("n_steps", 0) >= 3]
    sliceable = _ratio(sum(len(row["startable_k"]) > 1 for row in eligible), len(eligible))
    coverage = _ratio(sum(len(row["startable_k"]) - 1 for row in eligible),
                      sum(row["n_steps"] - 1 for row in eligible))

    def check(value, threshold):
        return "N/A" if value is None else "PASS" if value >= threshold else "FAIL"

    sizes = (f"Completed tasks: {len(rows)}. Scored at k=0: {len(scored)}. "
             f"Scanned at positive k: {len(scanned)}.")
    lines = ["# REWIND week 1", "", sizes, "", "| Check | Observed | Result |",
             "| --- | ---: | --- |",
             f"| Zero score at k=0 | {_format(zero)} | {check(zero, 0.30)} |",
             f"| Recovered with variance | {_format(recovered)} | {check(recovered, 0.50)} |",
             f"| Sliceable among 3+ steps | {_format(sliceable)} | {check(sliceable, 0.70)} |",
             f"| Legal positive starts among potential starts | {_format(coverage)} | |",
             "", "## By category", "",
             "| Category | Tasks | Unsliceable | Downward adjacent pairs | Mean Spearman |",
             "| --- | ---: | ---: | ---: | ---: |"]
    groups = defaultdict(list)
    for row in rows:
        groups[row.get("task_category", "unknown")].append(row)
    for category, tasks in sorted(groups.items()):
        curves = [[row["p0"], *(p["mean"] for p in row["positive"])]
                  for row in tasks if row.get("positive")]
        pairs = [(a, b) for curve in curves for a, b in pairwise(curve)]
        correlations = [_spearman(curve) for curve in curves if pstdev(curve) > 0]
        uncut = _ratio(sum(len(row.get("startable_k", [])) <= 1 for row in tasks), len(tasks))
        reversals = _ratio(sum(a > b for a, b in pairs), len(pairs))
        rho = f"{fmean(correlations):.3f}" if correlations else "N/A"
        lines.append(f"| {category} | {len(tasks)} | {_format(uncut)} | {_format(reversals)} | {rho} |")

    samples = [trial for row in scanned for point in row["positive"] for trial in point["trials"]]
    audit = Random(seed).sample(samples, min(20, len(samples)))
    lines += ["", f"Audit sample: {len(audit)} trajectories.", "", "## Neutral prompt A/B", ""]
    compared = [row for row in scanned if row.get("neutral")]
    if compared:
        lines += ["| Condition | Recovered | Downward adjacent pairs |", "| --- | ---: | ---: |"]
        for condition in ("positive", "neutral"):
            recoveries = sum(any(0.25 <= p["mean"] <= 0.75 and p["std"] >= 0.1
                                 for p in row[condition]) for row in compared)
            pairs = [(a["mean"], b["mean"]) for row in compared
                     for a, b in pairwise(row[condition])]
            lines.append(f"| {condition} | {_format(recoveries / len(compared))} | "
                         f"{_format(_ratio(sum(a > b for a, b in pairs), len(pairs)))} |")
    else:
        lines.append("No paired observations.")
    (out / "week1_stopgo_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "audit_20_traces.md").write_text(
        "# REWIND trajectory audit\n\n" + "\n\n".join(
            f"## {trial['trajectory_id']}\n\n```json\n{json.dumps(trial, ensure_ascii=False)}\n```"
            for trial in audit
        ) + "\n", encoding="utf-8",
    )


def _spearman(values):
    order = sorted(values)
    ranks = [(order.index(value) + len(order) - order[::-1].index(value) - 1) / 2
             for value in values]
    center = (len(ranks) - 1) / 2
    covariance = fmean((index - center) * (rank - center) for index, rank in enumerate(ranks))
    return covariance / (pstdev(range(len(ranks))) * pstdev(ranks))
