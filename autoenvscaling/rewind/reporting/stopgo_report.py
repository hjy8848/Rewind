"""Write the week-one decision table and a seeded audit sample."""

import json
from collections import defaultdict
from itertools import pairwise
from math import sqrt
from pathlib import Path
from random import Random
from statistics import fmean, pstdev

from autoenvscaling.config import CalibrationSettings


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _format(value):
    return f"{value:.1%}" if value is not None else "N/A"


def wilson95(successes: int, total: int) -> tuple[float, float] | None:
    if not total:
        return None
    p = successes / total
    z = 1.959963984540054
    denominator = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denominator
    radius = z * sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def write_reports(out: Path, rows: list[dict], *, seed: int,
                  rules: CalibrationSettings | None = None) -> None:
    if rules is None:
        rules = CalibrationSettings()

    def in_band(point):
        return (rules.band_low <= point["mean"] <= rules.band_high
                and point["std"] >= rules.min_reward_std)

    scored = [row for row in rows if row.get("p0") is not None]
    scanned = [row for row in scored if row.get("positive")]
    hard_count = sum(row["p0"] < rules.band_low for row in scored)
    hard = _ratio(hard_count, len(scored))
    interval = wilson95(hard_count, len(scored))
    decision = bool(interval and hard_count >= 30 and (interval[0] > 0.30 or interval[1] < 0.30))
    interval_text = f"{interval[0]:.1%}–{interval[1]:.1%}" if interval else "N/A"
    zero = _ratio(sum(row["p0"] == 0 for row in scored), len(scored))
    recovered = _ratio(sum(any(in_band(p) for p in row["positive"]) for row in scanned),
                       len(scanned))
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
             f"| Too hard at k=0 (mean < {rules.band_low:g}) | {_format(hard)} | {check(hard, 0.30)} |",
             f"| Zero score at k=0 | {_format(zero)} | |",
             f"| Recovered with variance | {_format(recovered)} | {check(recovered, 0.50)} |",
             f"| Sliceable among 3+ steps | {_format(sliceable)} | {check(sliceable, 0.70)} |",
             f"| Legal positive starts among potential starts | {_format(coverage)} | |",
             "", f"Gate 1 Wilson 95% CI: {interval_text} ({hard_count}/{len(scored)} too hard).",
             "Batch decision: Do not expand." if decision else "Batch decision: Expand to 200 tasks.",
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
    compared = []
    for row in scanned:
        for neutral in row.get("neutral", []):
            baseline = next((point for point in row["positive"] if point["k"] == neutral["k"]), None)
            if baseline is not None:
                compared.append((baseline, neutral))
    if compared:
        lines += [f"Paired tasks: {len(compared)}.", "",
                  "| Condition | Mean reward at matched k | In band with variance |",
                  "| --- | ---: | ---: |"]
        for name, points in zip(("No prompt", "Neutral prompt"), zip(*compared, strict=True),
                                strict=True):
            mean = fmean(point["mean"] for point in points)
            rate = fmean(in_band(point) for point in points)
            lines.append(f"| {name} | {mean:.3f} | {_format(rate)} |")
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
