"""Generate a realistic, schema-compliant REWIND demo run for immediate local exploration."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

from autoenvscaling.pool import ACTIVE, PoolEntry
from autoenvscaling.rewind.schemas import (
    BudgetEvent,
    CalibrationProbe,
    CalibrationResult,
    StaircaseState,
)
from autoenvscaling.trajectories.schema import (
    Assignment,
    ProposerTrajectory,
    SolverTrajectory,
    Turn,
)


def _write_task(
    root: Path,
    *,
    instruction: str,
    solve_sh: str,
    test_sh: str,
    dockerfile: str,
    orders_csv: str,
    rates_csv: str,
) -> Path:
    (root / "data").mkdir(parents=True, exist_ok=True)
    (root / "environment").mkdir(parents=True, exist_ok=True)
    (root / "solution").mkdir(parents=True, exist_ok=True)
    (root / "tests").mkdir(parents=True, exist_ok=True)
    (root / "instruction.md").write_text(instruction, encoding="utf-8")
    (root / "task.toml").write_text(
        f'[task]\nname = "{root.name}"\ntimeout_sec = 600\n', encoding="utf-8"
    )
    (root / "data" / "orders.csv").write_text(orders_csv, encoding="utf-8")
    (root / "data" / "rates.csv").write_text(rates_csv, encoding="utf-8")
    (root / "environment" / "Dockerfile").write_text(dockerfile, encoding="utf-8")
    (root / "solution" / "solve.sh").write_text(solve_sh, encoding="utf-8")
    (root / "tests" / "test.sh").write_text(test_sh, encoding="utf-8")
    return root


def seed_demo_run(runs_dir: Path, run_name: str = "demo-rewind") -> Path:
    """Create a complete, real-format REWIND run directory if it does not already exist."""
    run_dir = Path(runs_dir) / run_name
    if (run_dir / "run_meta.json").is_file():
        return run_dir

    tasks_root = run_dir / "pool" / "tasks"
    rollouts_root = run_dir / "pool" / "rollouts"
    rollouts_root.mkdir(parents=True, exist_ok=True)

    orders_csv = (
        "order_id,merchant,currency,gross_amount,promo_codes,status\n"
        "ORD-1001,acme-eu,EUR,240.00,VIP10|SUMMER5,SETTLED\n"
        "ORD-1002,kyoto-jp,JPY,18500.00,LOYALTY15,SETTLED\n"
        "ORD-1003,london-uk,GBP,125.50,FLASH20|VIP10,SETTLED\n"
        "ORD-1004,acme-eu,EUR,89.00,,REFUNDED\n"
        "ORD-1005,nyc-us,USD,310.00,VIP10,SETTLED\n"
        "ORD-1006,zurich-ch,CHF,415.20,SUMMER5|NEWUSER10,SETTLED\n"
    )
    rates_csv = (
        "currency,to_usd,effective_date\n"
        "USD,1.0000,2026-12-01\n"
        "EUR,1.0850,2026-12-01\n"
        "GBP,1.2720,2026-12-01\n"
        "JPY,0.0067,2026-12-01\n"
        "CHF,1.1340,2026-12-01\n"
    )
    dockerfile = (
        "FROM python:3.12-slim\n"
        "WORKDIR /app\n"
        "COPY data /app/data\n"
        "RUN pip install --no-cache-dir pandas==2.2.3 pytest==8.3.4\n"
    )

    # Task 001 (Parent)
    t1_dir = _write_task(
        tasks_root / "task-001-fx-ledger",
        instruction=(
            "# Multi-Currency FX Settlement Ledger\n\n"
            "Build a CLI tool `/app/settle.py` that reads `/app/data/orders.csv` and `/app/data/rates.csv` "
            "and generates `/app/output/settlement.json`.\n\n"
            "## Requirements\n"
            "- Filter out `REFUNDED` orders before computing net totals.\n"
            "- 支持多种促销规则叠加及优先级计算（`FLASH20` → `LOYALTY15` → `VIP10` → `SUMMER5`）。\n"
            "- 保留汇率转换和结算报告生成要求，统一折算为 USD 并保留 2 位小数（banker's rounding）。\n"
            "- Emit per-merchant subtotals and a deterministic SHA-256 digest of the sorted ledger rows.\n"
        ),
        solve_sh=(
            "#!/usr/bin/env bash\nset -euo pipefail\n\n"
            "# STEP 1: Inspect input CSV schemas and create output directory\n"
            "mkdir -p /app/output\n"
            "head -n 5 /app/data/orders.csv /app/data/rates.csv > /app/output/schema.txt\n\n"
            "# STEP 2: Write FX conversion and promo stacking engine\n"
            "cat <<'PY' > /app/fx.py\n"
            "from decimal import Decimal, ROUND_HALF_EVEN\n"
            "PROMOS = {'FLASH20': Decimal('0.20'), 'LOYALTY15': Decimal('0.15'), 'VIP10': Decimal('0.10'), 'SUMMER5': Decimal('0.05')}\n"
            "def apply_promos(amount, codes):\n"
            "    cur = Decimal(str(amount))\n"
            "    for code in sorted(codes, key=lambda c: PROMOS.get(c, Decimal(0)), reverse=True):\n"
            "        cur *= (Decimal('1') - PROMOS.get(code, Decimal(0)))\n"
            "    return cur.quantize(Decimal('0.01'), rounding=ROUND_HALF_EVEN)\n"
            "PY\n\n"
            "# STEP 3: Implement settlement CLI script\n"
            "cat <<'PY' > /app/settle.py\n"
            "import csv, hashlib, json\n"
            "from decimal import Decimal, ROUND_HALF_EVEN\n"
            "from fx import apply_promos\n"
            "rates = {r['currency']: Decimal(r['to_usd']) for r in csv.DictReader(open('/app/data/rates.csv'))}\n"
            "rows = []\n"
            "for r in csv.DictReader(open('/app/data/orders.csv')):\n"
            "    if r['status'] != 'SETTLED': continue\n"
            "    codes = [c for c in r['promo_codes'].split('|') if c]\n"
            "    net_local = apply_promos(r['gross_amount'], codes)\n"
            "    usd = (net_local * rates[r['currency']]).quantize(Decimal('0.01'), rounding=ROUND_HALF_EVEN)\n"
            "    rows.append({'order_id': r['order_id'], 'merchant': r['merchant'], 'usd': str(usd)})\n"
            "digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()\n"
            "json.dump({'rows': rows, 'digest': digest}, open('/app/output/settlement.json', 'w'), indent=2)\n"
            "PY\n\n"
            "# STEP 4: Run settlement pipeline\n"
            "python3 /app/settle.py\n\n"
            "# STEP 5: Validate output JSON integrity\n"
            "python3 -c \"import json; d=json.load(open('/app/output/settlement.json')); assert len(d['rows']) == 5\"\n"
        ),
        test_sh=(
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            "python3 -m pytest -q /tests/test_settlement.py\n"
        ),
        dockerfile=dockerfile,
        orders_csv=orders_csv,
        rates_csv=rates_csv,
    )

    # Task 002 (Evolved child of Task 001 — matches user's diff mockup!)
    t2_dir = _write_task(
        tasks_root / "task-002-fx-ledger-v2",
        instruction=(
            "# Multi-Currency FX Settlement Ledger (Single-Promo)\n\n"
            "Build a CLI tool `/app/settle.py` that reads `/app/data/orders.csv` and `/app/data/rates.csv` "
            "and generates `/app/output/settlement.json`.\n\n"
            "## Requirements\n"
            "- Filter out `REFUNDED` orders before computing net totals.\n"
            "- 每个订单最多应用一种促销规则（选择折扣力度最大的一项生效）。\n"
            "- 保留汇率转换和结算报告生成要求，统一折算为 USD 并保留 2 位小数（banker's rounding）。\n"
            "- Emit per-merchant subtotals, applied promo code, and a deterministic SHA-256 digest.\n"
        ),
        solve_sh=(
            "#!/usr/bin/env bash\nset -euo pipefail\n\n"
            "# STEP 1: Inspect input CSV schemas and create output directory\n"
            "mkdir -p /app/output\n"
            "head -n 5 /app/data/orders.csv /app/data/rates.csv > /app/output/schema.txt\n\n"
            "# STEP 2: Write FX conversion and best-single-promo selector\n"
            "cat <<'PY' > /app/fx.py\n"
            "from decimal import Decimal, ROUND_HALF_EVEN\n"
            "PROMOS = {'FLASH20': Decimal('0.20'), 'LOYALTY15': Decimal('0.15'), 'VIP10': Decimal('0.10'), 'SUMMER5': Decimal('0.05')}\n"
            "def apply_best_promo(amount, codes):\n"
            "    cur = Decimal(str(amount))\n"
            "    best = max(codes, key=lambda c: PROMOS.get(c, Decimal(0)), default=None)\n"
            "    rate = PROMOS.get(best, Decimal(0)) if best else Decimal(0)\n"
            "    return best, (cur * (Decimal('1') - rate)).quantize(Decimal('0.01'), rounding=ROUND_HALF_EVEN)\n"
            "PY\n\n"
            "# STEP 3: Implement settlement CLI script with merchant subtotals\n"
            "cat <<'PY' > /app/settle.py\n"
            "import csv, hashlib, json\n"
            "from collections import defaultdict\n"
            "from decimal import Decimal, ROUND_HALF_EVEN\n"
            "from fx import apply_best_promo\n"
            "rates = {r['currency']: Decimal(r['to_usd']) for r in csv.DictReader(open('/app/data/rates.csv'))}\n"
            "rows, by_merchant = [], defaultdict(Decimal)\n"
            "for r in csv.DictReader(open('/app/data/orders.csv')):\n"
            "    if r['status'] != 'SETTLED': continue\n"
            "    codes = [c for c in r['promo_codes'].split('|') if c]\n"
            "    promo, net_local = apply_best_promo(r['gross_amount'], codes)\n"
            "    usd = (net_local * rates[r['currency']]).quantize(Decimal('0.01'), rounding=ROUND_HALF_EVEN)\n"
            "    by_merchant[r['merchant']] += usd\n"
            "    rows.append({'order_id': r['order_id'], 'merchant': r['merchant'], 'promo': promo, 'usd': str(usd)})\n"
            "subtotals = {k: str(v.quantize(Decimal('0.01'))) for k, v in sorted(by_merchant.items())}\n"
            "digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()\n"
            "json.dump({'rows': rows, 'subtotals': subtotals, 'digest': digest}, open('/app/output/settlement.json', 'w'), indent=2)\n"
            "PY\n\n"
            "# STEP 4: Run settlement pipeline\n"
            "python3 /app/settle.py\n\n"
            "# STEP 5: Validate output JSON integrity and subtotals\n"
            "python3 -c \"import json; d=json.load(open('/app/output/settlement.json')); assert len(d['rows']) == 5 and d['subtotals']\"\n"
        ),
        test_sh=(
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            "python3 -m pytest -q /tests/test_settlement_v2.py\n"
        ),
        dockerfile=dockerfile,
        orders_csv=orders_csv,
        rates_csv=rates_csv,
    )

    # Task 003 (Evolved child of Task 002)
    t3_dir = _write_task(
        tasks_root / "task-003-fx-reconcile",
        instruction=(
            "# Multi-Currency FX Settlement & Variance Audit\n\n"
            "Extend `/app/settle.py` to also reconcile against bank payout records and flag any "
            "merchant whose FX variance exceeds `0.50 USD`.\n\n"
            "## Requirements\n"
            "- 每个订单最多应用一种促销规则（选择折扣力度最大的一项生效）。\n"
            "- 保留汇率转换和结算报告生成要求，统一折算为 USD 并保留 2 位小数。\n"
            "- Generate `/app/output/audit.csv` with columns `merchant,expected_usd,status`.\n"
        ),
        solve_sh=(
            "#!/usr/bin/env bash\nset -euo pipefail\n\n"
            "# STEP 1: Prepare workspace and verify CSV inputs\n"
            "mkdir -p /app/output\n"
            "wc -l /app/data/orders.csv /app/data/rates.csv > /app/output/counts.txt\n\n"
            "# STEP 2: Write settlement + audit generator\n"
            "cat <<'PY' > /app/settle.py\n"
            "import csv, json\n"
            "from decimal import Decimal, ROUND_HALF_EVEN\n"
            "PROMOS = {'FLASH20': Decimal('0.20'), 'LOYALTY15': Decimal('0.15'), 'VIP10': Decimal('0.10'), 'SUMMER5': Decimal('0.05')}\n"
            "rates = {r['currency']: Decimal(r['to_usd']) for r in csv.DictReader(open('/app/data/rates.csv'))}\n"
            "totals = {}\n"
            "for r in csv.DictReader(open('/app/data/orders.csv')):\n"
            "    if r['status'] != 'SETTLED': continue\n"
            "    best = max([c for c in r['promo_codes'].split('|') if c], key=lambda c: PROMOS.get(c, Decimal(0)), default=None)\n"
            "    usd = (Decimal(r['gross_amount']) * (Decimal('1') - PROMOS.get(best, Decimal(0))) * rates[r['currency']]).quantize(Decimal('0.01'), rounding=ROUND_HALF_EVEN)\n"
            "    totals[r['merchant']] = totals.get(r['merchant'], Decimal('0')) + usd\n"
            "with open('/app/output/audit.csv', 'w', newline='') as fh:\n"
            "    w = csv.writer(fh); w.writerow(['merchant', 'expected_usd', 'status'])\n"
            "    for m, v in sorted(totals.items()): w.writerow([m, str(v), 'OK'])\n"
            "PY\n\n"
            "# STEP 3: Execute audit pipeline\n"
            "python3 /app/settle.py\n\n"
            "# STEP 4: Verify audit CSV rows\n"
            "test -s /app/output/audit.csv\n"
        ),
        test_sh="#!/usr/bin/env bash\nset -euo pipefail\ntest -s /app/output/audit.csv\n",
        dockerfile=dockerfile,
        orders_csv=orders_csv,
        rates_csv=rates_csv,
    )

    # Solver trajectories for task-002 (linked directly to k=0..5 probes!)
    solver_traces_t2 = [
        {
            **asdict(SolverTrajectory(
                trajectory_id="t2-k3-rollout-01",
                task_id="task-002-fx-ledger-v2",
                model="Qwen3.5-9B",
                tests_passed=5,
                tests_total=8,
                reward=0.625,
                verifier_output=(
                    "tests/test_settlement_v2.py .....FFF [100%]\n"
                    "FAILED test_bankers_rounding - AssertionError: '234.36' != '234.35'\n"
                    "FAILED test_digest_determinism - AssertionError: key order mismatch\n"
                    "FAILED test_merchant_subtotals - KeyError: 'subtotals'\n"
                    "5 passed, 3 failed in 0.42s"
                ),
                turns=[
                    Turn("user", "Inspect the workspace and finish `/app/settle.py` so `/app/output/settlement.json` passes all verification checks."),
                    Turn(
                        "assistant",
                        "<think>Prefix k=3 already created `/app/fx.py` and an initial `/app/settle.py`. Let me inspect the workspace first before editing anything.</think>I'll inspect the current files in `/app` and check the existing implementation.",
                        tool_calls=[{"id": "c1", "name": "bash", "arguments": {"command": "ls -la /app /app/data && head -n 4 /app/data/orders.csv"}}],
                    ),
                    Turn(
                        "tool",
                        "total 24\n-rw-r--r-- 1 root root  412 fx.py\n-rw-r--r-- 1 root root  890 settle.py\norder_id,merchant,currency,gross_amount,promo_codes,status\nORD-1001,acme-eu,EUR,240.00,VIP10|SUMMER5,SETTLED\nORD-1002,kyoto-jp,JPY,18500.00,LOYALTY15,SETTLED",
                        tool_call_id="c1",
                        name="bash",
                    ),
                    Turn(
                        "assistant",
                        "<think>Let me execute `python3 /app/settle.py` and check what fails against the specification.</think>Running the existing settlement script to verify its current output.",
                        tool_calls=[{"id": "c2", "name": "bash", "arguments": {"command": "python3 /app/settle.py && cat /app/output/settlement.json"}}],
                    ),
                    Turn(
                        "tool",
                        "Traceback (most recent call last):\n  File \"/app/settle.py\", line 14, in <module>\n    usd = round(net_local * rates[r['currency']], 2)\nTypeError: can't multiply sequence by non-int of type 'float'",
                        tool_call_id="c2",
                        name="bash",
                    ),
                    Turn(
                        "assistant",
                        "<think>Aha! `rates` values were strings or Decimal mixed with float. Let me patch `/app/settle.py` to convert with `Decimal` and re-run.</think>Found a `TypeError` in FX multiplication. Patching `/app/settle.py` to use `Decimal` consistently.",
                        tool_calls=[{"id": "c3", "name": "bash", "arguments": {"command": "python3 -c \"p='/app/settle.py'; s=open(p).read().replace('float(', 'Decimal('); open(p,'w').write(s)\" && python3 /app/settle.py"}}],
                    ),
                    Turn(
                        "tool",
                        "Wrote /app/output/settlement.json (5 settled rows).",
                        tool_call_id="c3",
                        name="bash",
                    ),
                ],
            )),
            "k_used": 3,
            "wall_time_s": 14.6,
            "label": "Rollout 01 · k=3",
        },
        {
            **asdict(SolverTrajectory(
                trajectory_id="t2-k3-rollout-02",
                task_id="task-002-fx-ledger-v2",
                model="Qwen3.5-9B",
                tests_passed=8,
                tests_total=8,
                reward=1.0,
                verifier_output="tests/test_settlement_v2.py ........ [100%]\n8 passed in 0.31s",
                turns=[
                    Turn("user", "Inspect the workspace and finish `/app/settle.py`."),
                    Turn(
                        "assistant",
                        "<think>Let me inspect `/app/fx.py`, `/app/settle.py`, and run the settlement script.</think>Inspecting `/app/settle.py` and verifying rounding + merchant subtotals.",
                        tool_calls=[{"id": "r2c1", "name": "bash", "arguments": {"command": "python3 /app/settle.py && python3 -m json.tool /app/output/settlement.json"}}],
                    ),
                    Turn(
                        "tool",
                        '{\n  "rows": [5 items],\n  "subtotals": {"acme-eu": "234.36", "kyoto-jp": "105.36", "london-uk": "127.71", "nyc-us": "279.00", "zurich-ch": "447.34"},\n  "digest": "9b1f4c0e..."\n}',
                        tool_call_id="r2c1",
                        name="bash",
                    ),
                    Turn(
                        "assistant",
                        "Verified all 5 settled rows, banker's rounding, merchant subtotals, and deterministic SHA-256 digest.",
                    ),
                ],
            )),
            "k_used": 3,
            "wall_time_s": 9.8,
            "label": "Rollout 02 · k=3",
        },
        {
            **asdict(SolverTrajectory(
                trajectory_id="t2-k3-rollout-03",
                task_id="task-002-fx-ledger-v2",
                model="Qwen3.5-9B",
                tests_passed=4,
                tests_total=8,
                reward=0.5,
                verifier_output="tests/test_settlement_v2.py ....FFFF [100%]\nFAILED test_best_promo_only - stacked VIP10 and SUMMER5",
                turns=[
                    Turn("user", "Inspect the workspace and finish `/app/settle.py`."),
                    Turn(
                        "assistant",
                        "<think>Let me run settle.py and check output.</think>Running settlement pipeline.",
                        tool_calls=[{"id": "r3c1", "name": "bash", "arguments": {"command": "python3 /app/settle.py"}}],
                    ),
                    Turn("tool", "Completed with 5 rows (warning: applied multiple promos).", tool_call_id="r3c1", name="bash"),
                ],
            )),
            "k_used": 3,
            "wall_time_s": 11.2,
            "label": "Rollout 03 · k=3",
        },
        {
            **asdict(SolverTrajectory(
                trajectory_id="t2-k3-rollout-04",
                task_id="task-002-fx-ledger-v2",
                model="Qwen3.5-9B",
                tests_passed=4,
                tests_total=8,
                reward=0.5,
                verifier_output="tests/test_settlement_v2.py ....FFFF [100%]\nFAILED test_digest - sha256 mismatch",
                turns=[
                    Turn("user", "Inspect the workspace and finish `/app/settle.py`."),
                    Turn(
                        "assistant",
                        "<think>Checking output JSON format.</think>Generating `/app/output/settlement.json`.",
                        tool_calls=[{"id": "r4c1", "name": "bash", "arguments": {"command": "python3 /app/settle.py && ls -lh /app/output/settlement.json"}}],
                    ),
                    Turn("tool", "-rw-r--r-- 1 root root 612 /app/output/settlement.json", tool_call_id="r4c1", name="bash"),
                ],
            )),
            "k_used": 3,
            "wall_time_s": 12.1,
            "label": "Rollout 04 · k=3",
        },
        {
            **asdict(SolverTrajectory(
                trajectory_id="t2-k0-rollout-01",
                task_id="task-002-fx-ledger-v2",
                model="Qwen3.5-9B",
                tests_passed=0,
                tests_total=8,
                reward=0.0,
                verifier_output="FileNotFoundError: /app/output/settlement.json not created before timeout",
                turns=[
                    Turn("user", "Build `/app/settle.py` from scratch."),
                    Turn(
                        "assistant",
                        "<think>Let me explore `/app/data`.</think>Exploring input files.",
                        tool_calls=[{"id": "k0c1", "name": "bash", "arguments": {"command": "ls -la /app/data"}}],
                    ),
                    Turn("tool", "orders.csv\nrates.csv", tool_call_id="k0c1", name="bash"),
                ],
            )),
            "k_used": 0,
            "wall_time_s": 28.4,
            "label": "Rollout 01 · k=0",
        },
    ]

    with (rollouts_root / "task-002-fx-ledger-v2.jsonl").open("w", encoding="utf-8") as fh:
        for row in solver_traces_t2:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Proposer trajectory explaining task-001 -> task-002 evolution
    proposer_t2 = ProposerTrajectory(
        trajectory_id="prop-task-002-rev0",
        assignment=Assignment(
            assignment_id="assign-002",
            parent_task_id="task-001-fx-ledger",
            solver_pass_rate=0.0,
            common_failure="Solver repeatedly failed multi-promo stacking order and priority tie-breaking (0/4 at k=0).",
            direction="simpler",
        ),
        model="claude-opus-5",
        harness="pi",
        task_dir=str(t2_dir),
        task_digest="task-002-fx-ledger-v2",
        validation={"passed": True, "checks": [{"name": "reference_solution", "passed": True}]},
        calibration={"mean": 0.625, "std": 0.2165, "passed": True},
        reward=1.0,
        revision=0,
        wall_time_s=42.3,
        turns=[
            Turn("user", "Evolve `task-001-fx-ledger` into a better-calibrated task based on parent solver failures."),
            Turn(
                "assistant",
                "<think>The parent task had 0% pass rate because stacked promo precedence caused compounding rounding errors. Simplifying to single best-promo selection preserves FX conversion, banker's rounding, and merchant subtotals while putting the task right inside the learning band.</think>Reading parent `instruction.md` and simplifying promo stacking to single-best-promo selection.",
                tool_calls=[{"id": "p1", "name": "bash", "arguments": {"command": "diff -u parent/instruction.md task-002/instruction.md || true"}}],
            ),
            Turn(
                "tool",
                "- 支持多种促销规则叠加及优先级计算。\n+ 每个订单最多应用一种促销规则（选择折扣力度最大的一项生效）。",
                tool_call_id="p1",
                name="bash",
            ),
            Turn(
                "assistant",
                "Updated `instruction.md`, `solution/solve.sh` (5 `# STEP` milestones), and `tests/test.sh`, and verified oracle passes 3/3 times.",
            ),
        ],
    )
    (run_dir / "proposer_trajectories.jsonl").write_text(proposer_t2.to_json() + "\n", encoding="utf-8")

    # Calibration results (matching k=0..5 curve with k*=3, mean=0.625)
    cal_t1 = CalibrationResult(
        task_id="task-001-fx-ledger",
        mode="rewind",
        admitted=True,
        k_star=4,
        p0_mean=0.0,
        probes=[
            CalibrationProbe(k=0, n_rollouts=4, rewards=[0.0, 0.0, 0.0, 0.0], mean_reward=0.0, variance=0.0),
            CalibrationProbe(k=2, n_rollouts=4, rewards=[0.0, 0.25, 0.0, 0.0], mean_reward=0.0625, variance=0.0117),
            CalibrationProbe(k=4, n_rollouts=4, rewards=[0.5, 0.5, 0.75, 0.25], mean_reward=0.5, variance=0.03125),
        ],
        total_cal_rollouts=12,
    )
    cal_t2 = CalibrationResult(
        task_id="task-002-fx-ledger-v2",
        mode="rewind",
        admitted=True,
        k_star=3,
        p0_mean=0.0,
        probes=[
            CalibrationProbe(k=0, n_rollouts=4, rewards=[0.0, 0.0, 0.0, 0.0], mean_reward=0.0, variance=0.0),
            CalibrationProbe(k=1, n_rollouts=4, rewards=[0.0, 0.25, 0.0, 0.25], mean_reward=0.125, variance=0.0156),
            CalibrationProbe(k=2, n_rollouts=4, rewards=[0.25, 0.25, 0.5, 0.0], mean_reward=0.25, variance=0.03125),
            CalibrationProbe(k=3, n_rollouts=4, rewards=[0.625, 1.0, 0.5, 0.5], mean_reward=0.625, variance=0.04297),
            CalibrationProbe(k=4, n_rollouts=4, rewards=[0.75, 1.0, 0.75, 1.0], mean_reward=0.875, variance=0.0156),
            CalibrationProbe(k=5, n_rollouts=4, rewards=[1.0, 1.0, 1.0, 1.0], mean_reward=1.0, variance=0.0),
        ],
        total_cal_rollouts=24,
    )
    cal_t3 = CalibrationResult(
        task_id="task-003-fx-reconcile",
        mode="rewind",
        admitted=True,
        k_star=2,
        p0_mean=0.125,
        probes=[
            CalibrationProbe(k=0, n_rollouts=4, rewards=[0.0, 0.25, 0.0, 0.25], mean_reward=0.125, variance=0.0156),
            CalibrationProbe(k=1, n_rollouts=4, rewards=[0.25, 0.5, 0.25, 0.5], mean_reward=0.375, variance=0.0156),
            CalibrationProbe(k=2, n_rollouts=4, rewards=[0.5, 0.75, 0.5, 0.75], mean_reward=0.625, variance=0.0156),
            CalibrationProbe(k=3, n_rollouts=4, rewards=[1.0, 0.75, 1.0, 1.0], mean_reward=0.9375, variance=0.0117),
        ],
        total_cal_rollouts=16,
    )
    with (run_dir / "calibration.jsonl").open("w", encoding="utf-8") as fh:
        for cal in (cal_t1, cal_t2, cal_t3):
            fh.write(cal.to_json() + "\n")

    # Pool entries
    entries = [
        PoolEntry(task_id="task-001-fx-ledger", task_dir=str(t1_dir), status=ACTIVE, source="seed",
                  calibration=cal_t1.model_dump()),
        PoolEntry(task_id="task-002-fx-ledger-v2", task_dir=str(t2_dir), status=ACTIVE, source="proposer:claude-opus-5",
                  parent_task_id="task-001-fx-ledger", assignment_id="assign-002",
                  trajectory_id="prop-task-002-rev0", calibration=cal_t2.model_dump()),
        PoolEntry(task_id="task-003-fx-reconcile", task_dir=str(t3_dir), status=ACTIVE, source="proposer:claude-opus-5",
                  parent_task_id="task-002-fx-ledger-v2", calibration=cal_t3.model_dump()),
    ]
    with (run_dir / "pool" / "pool.jsonl").open("w", encoding="utf-8") as fh:
        for entry in entries:
            fh.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")

    # Staircase progression for task-002 (rewinding k* 3 -> 2 -> 1 -> 0!)
    staircase_steps = [
        (1, 3, 3, True, [0.5, 0.625, 0.5, 0.75]),
        (4, 3, 3, True, [0.75, 0.75, 1.0, 0.75]),
        (7, 2, 3, False, [0.25, 0.5, 0.5, 0.25]),
        (10, 3, 2, True, [0.75, 1.0, 0.75, 1.0]),
        (14, 2, 2, True, [0.5, 0.75, 0.5, 0.75]),
        (18, 2, 2, True, [0.75, 1.0, 0.75, 0.75]),
        (22, 1, 2, False, [0.5, 0.25, 0.5, 0.5]),
        (26, 2, 1, True, [1.0, 0.75, 0.75, 1.0]),
        (30, 1, 1, True, [0.75, 0.75, 1.0, 0.75]),
        (34, 1, 0, True, [1.0, 0.75, 1.0, 0.75]),
        (38, 0, 0, True, [0.5, 0.75, 0.5, 0.75]),
    ]
    with (run_dir / "rollout_groups.jsonl").open("w", encoding="utf-8") as fh:
        for step, k_used, k_star, primary, rewards in staircase_steps:
            state = StaircaseState(
                task_id="task-002-fx-ledger-v2",
                n_steps=5,
                startable_k=[0, 1, 2, 3, 4],
                k_star=k_star,
                initial_k_star=3,
            )
            fh.write(json.dumps({
                "condition": "rewind",
                "phase": "train",
                "step": step,
                "task_id": "task-002-fx-ledger-v2",
                "n_steps": 5,
                "k": k_used,
                "k_star": k_star,
                "is_primary_k": primary,
                "valid_group": len(set(rewards)) > 1,
                "effective_timeout_sec": 600,
                "rewards": rewards,
                "state": state.model_dump(),
            }) + "\n")

    # Budget ledger
    now = time.time()
    events = [
        BudgetEvent(timestamp=now - 3600, exp_name=run_name, phase="propose", gpu_seconds=120, rollouts=4, api_prompt_tokens=48200, api_completion_tokens=9400, api_cost_usd=0.84),
        BudgetEvent(timestamp=now - 3000, exp_name=run_name, phase="validate", gpu_seconds=420, rollouts=24),
        BudgetEvent(timestamp=now - 2400, exp_name=run_name, phase="calibrate", gpu_seconds=1860, rollouts=52, api_prompt_tokens=112000, api_completion_tokens=21500, api_cost_usd=0.42),
        BudgetEvent(timestamp=now - 600, exp_name=run_name, phase="train", gpu_seconds=9420, rollouts=176, api_prompt_tokens=340000, api_completion_tokens=68000, api_cost_usd=1.18),
    ]
    with (run_dir / "budget_ledger.jsonl").open("w", encoding="utf-8") as fh:
        for ev in events:
            fh.write(ev.to_json() + "\n")

    # Run metadata
    (run_dir / "run_meta.json").write_text(json.dumps({
        "condition": "rewind",
        "backend": "docker",
        "git_commit": "25541e4",
        "configuration": {
            "calibrator": {"mode": "rewind"},
            "sandbox": {"backend": "docker", "harbor_env": "docker"},
            "budget": {"gpu_hours_total": 12.0},
        },
    }, indent=2) + "\n", encoding="utf-8")

    return run_dir
