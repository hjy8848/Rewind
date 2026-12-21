"""The pool audit (analysis/run4_targeted_1.7b/audit_pool.py), applied to every new task before it is tried.

Same prompt, model and rules as the audit that removed 401 of 1,523 initial tasks, with one addition: the
results the reference calls return. The pool audit lacked them and so took IDs found by an earlier call for
unguessable values (envfactory/2075).
"""

import json
import re
from time import time

from autoenvscaling.rewind.runtime import append_jsonl
from autoenvscaling.rewind.schemas import BudgetEvent

PROMPT = """You are auditing a tool-calling benchmark task to check whether the reference solution for the CURRENT user turn is FAIR and UNAMBIGUOUS, or if the task/reference itself has a clear defect.

Earlier user turns (context only, already completed):
{history}

CURRENT user request (the reference tool calls below are ONLY for this request):
{current}

Reference tool calls for the CURRENT request (an agent must match these calls and final state):
{calls}

What each reference call returns, in order (an agent sees these results, so a value that appears here can be deduced):
{results}

CRITICAL CONTEXT: Our verifier gives 0 reward unless the agent calls EVERY reference tool call.
Check ONLY for these 4 clear defects (do NOT drop hard-but-fair multi-step tasks where each call is explicitly requested or returns an ID/value strictly passed into a later call):
1. "unrequested_step": A reference call performs a status/precondition check (e.g., check_login_status, get_fuel_level, check_battery, extra lookup) that the user did NOT ask for and whose return value is NOT passed as an argument into any later call. NEVER excuse such an unrequested check as a "standard prerequisite" — drop it!
2. "missing_requested_action": The user explicitly asked to perform a concrete action (e.g., restart engine, delete, send, book), yet the reference calls omit that action (so following the user would be scored wrong).
3. "unguessable_value": A reference call requires an arbitrary/unmentioned literal value (e.g., exact date "2020-01-01" when user only said "recent years") that cannot be deduced from the user request or earlier context.
4. "brittle_query": A search/lookup query arbitrarily strips or alters the user wording (e.g., user says "canned chickpeas", reference searches "chickpeas" where exact literal match would fail on the user phrase).

Reply with ONLY ONE JSON object (no markdown):
{{"verdict": "keep" or "drop", "defect": "none" | "unrequested_step" | "missing_requested_action" | "unguessable_value" | "brittle_query", "reason": "one short sentence"}}"""


def audit_prompt(task) -> str:
    """As `format_task` of the pool audit, plus the results of the reference calls."""
    current = task.instruction[-1]["content"].strip()
    earlier = [m["content"].strip() for m in task.instruction[:-1]
               if m["role"] == "user" and not m["content"].lstrip().startswith("<tool_response>")]
    history = "\n---\n".join(earlier[-3:]) if earlier else "(none)"
    calls = json.dumps(task.calls, ensure_ascii=False, indent=1)
    results = "\n".join(f"{i}. {text[:1500]}" for i, text in enumerate(task.results, 1))
    return PROMPT.format(history=history[:1500], current=current[:3000], calls=calls[:5000], results=results[:6000])


def parse_audit(text: str) -> dict:
    """keep | drop with its defect; an unreadable reply keeps the task, as in the pool audit."""
    match = re.search(r"\{.*\}", text.rsplit("</think>", 1)[-1], re.DOTALL)
    try:
        data = json.loads(match[0]) if match else {}
    except ValueError:
        data = {}
    if not isinstance(data, dict):
        data = {}
    return {"verdict": "drop" if data.get("verdict") == "drop" else "keep",
            "defect": str(data.get("defect") or "none"), "reason": str(data.get("reason") or "")}


async def audit(loop, calls_path, client, task, key: str) -> dict:
    """One call at temperature 0. Endpoint trouble raises, so the job is asked again at the next step."""
    error = None
    for attempt in range(3):
        try:
            with loop.ledger.measure("propose"):
                answer = await client.complete([{"role": "user", "content": audit_prompt(task)}], max_tokens=2048,
                                               temperature=0.0, seed=0)
        except Exception as exc:
            error = exc
            append_jsonl(calls_path, {"key": f"{key}:audit", "attempt": attempt, "error": repr(exc)[:500]}, fsync=True)
            continue
        loop.ledger.record(BudgetEvent(
            timestamp=time(), exp_name=loop.ledger.exp_name, phase="propose", rollouts=1,
            api_prompt_tokens=answer.prompt_tokens, api_completion_tokens=answer.completion_tokens,
            api_cost_usd=answer.cost_usd))
        result = parse_audit(answer.text)
        append_jsonl(calls_path, {"key": f"{key}:audit", "attempt": attempt, "text": answer.text, **result},
                     fsync=True)
        return result
    raise ConnectionError(f"The audit endpoint failed for {key}: {error!r}")


def audit_reason(result: dict) -> str:
    return f"audit: {result['defect']}: {result['reason']}"
