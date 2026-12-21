import asyncio, json, os, re, time
import urllib.request
from collections import Counter

BASE_URL = "http://10.130.138.46:8010/v1/chat/completions"
API_KEY = os.environ["LITELLM_API_KEY"]
MODEL = os.environ.get("AUDIT_MODEL", "local/DeepSeek-V4.1-Flash-1214")
REPORT = "/data/zju-48/hejingyu/data/toolcall/pool_audit_report.jsonl"
POOL = "/data/zju-48/hejingyu/data/toolcall/pool_min2.jsonl"
CLEAN = "/data/zju-48/hejingyu/data/toolcall/pool_min2_clean.jsonl"

PROMPT = """You are auditing a tool-calling benchmark task to check whether the reference solution for the CURRENT user turn is FAIR and UNAMBIGUOUS, or if the task/reference itself has a clear defect.

Earlier user turns (context only, already completed):
{history}

CURRENT user request (the reference tool calls below are ONLY for this request):
{current}

Reference tool calls for the CURRENT request (an agent must match these calls and final state):
{calls}

CRITICAL CONTEXT: Our verifier gives 0 reward unless the agent calls EVERY reference tool call.
Check ONLY for these 4 clear defects (do NOT drop hard-but-fair multi-step tasks where each call is explicitly requested or returns an ID/value strictly passed into a later call):
1. "unrequested_step": A reference call performs a status/precondition check (e.g., check_login_status, get_fuel_level, check_battery, extra lookup) that the user did NOT ask for and whose return value is NOT passed as an argument into any later call. NEVER excuse such an unrequested check as a "standard prerequisite" — drop it!
2. "missing_requested_action": The user explicitly asked to perform a concrete action (e.g., restart engine, delete, send, book), yet the reference calls omit that action (so following the user would be scored wrong).
3. "unguessable_value": A reference call requires an arbitrary/unmentioned literal value (e.g., exact date "2020-01-01" when user only said "recent years") that cannot be deduced from the user request or earlier context.
4. "brittle_query": A search/lookup query arbitrarily strips or alters the user wording (e.g., user says "canned chickpeas", reference searches "chickpeas" where exact literal match would fail on the user phrase).

Reply with ONLY ONE JSON object (no markdown):
{{"verdict": "keep" or "drop", "defect": "none" | "unrequested_step" | "missing_requested_action" | "unguessable_value" | "brittle_query", "reason": "one short sentence"}}"""

def call_llm(prompt):
    payload = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 2048,
    }).encode()
    req = urllib.request.Request(
        BASE_URL, data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read().decode())
    text = data["choices"][0]["message"]["content"]
    text = text.rsplit("</think>", 1)[-1].strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no json: {text[:120]}")
    return json.loads(m.group(0))

def format_task(spec):
    instr = spec.get("instruction", "")
    if isinstance(instr, list) and instr:
        current = str(instr[-1].get("content", "")).strip()
        prev_users = [str(m.get("content", "")).strip() for m in instr[:-1]
                      if m.get("role") == "user" and not str(m.get("content", "")).lstrip().startswith("<tool_response>")]
        history = "\n---\n".join(prev_users[-3:]) if prev_users else "(none)"
    else:
        current = str(instr).strip()
        history = "(none)"
    calls_s = json.dumps(spec.get("calls", []), ensure_ascii=False, indent=1)
    return history[:1500], current[:3000], calls_s[:5000]

async def audit_with_backoff(sem, spec):
    history, current, calls_s = format_task(spec)
    prompt = PROMPT.format(history=history, current=current, calls=calls_s)
    for attempt in range(8):
        async with sem:
            try:
                res = await asyncio.to_thread(call_llm, prompt)
                await asyncio.sleep(0.25)
                return {"task_id": spec["task_id"], "verdict": res.get("verdict", "keep"),
                        "defect": res.get("defect", "none"), "reason": res.get("reason", "")}
            except Exception as e:
                err = str(e)
                if attempt == 7:
                    return {"task_id": spec["task_id"], "verdict": "error", "defect": "error", "reason": err}
        wait_s = min(60, 4 * (2 ** min(attempt, 4))) if "429" in err else 3
        await asyncio.sleep(wait_s)

async def main():
    t0 = time.time()
    specs = [json.loads(l) for l in open(POOL) if l.strip()]
    existing = {}
    if os.path.exists(REPORT):
        for l in open(REPORT):
            if not l.strip(): continue
            r = json.loads(l)
            if r.get("verdict") in ("keep", "drop"):
                existing[r["task_id"]] = r
    todo = [s for s in specs if s["task_id"] not in existing]
    print(f"RESUME: already_done={len(existing)} todo={len(todo)}", flush=True)
    sem = asyncio.Semaphore(4)
    done = dict(existing)
    for i in range(0, len(todo), 50):
        batch = todo[i:i+50]
        res = await asyncio.gather(*(audit_with_backoff(sem, s) for s in batch))
        for r in res:
            done[r["task_id"]] = r
        with open(REPORT, "w") as f:
            for s in specs:
                if s["task_id"] in done:
                    f.write(json.dumps(done[s["task_id"]], ensure_ascii=False) + "\n")
        vc = Counter(r["verdict"] for r in done.values())
        print(f"  progress {len(done)}/{len(specs)} ({time.time()-t0:.0f}s): {dict(vc)}", flush=True)
    kept = [s for s in specs if done.get(s["task_id"], {}).get("verdict") != "drop"]
    with open(CLEAN, "w") as f:
        for s in kept:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    dropped = [r for r in done.values() if r["verdict"] == "drop"]
    errs = [r for r in done.values() if r["verdict"] == "error"]
    print(f"FINAL in {time.time()-t0:.1f}s: total={len(specs)} kept={len(kept)} dropped={len(dropped)} errors={len(errs)}", flush=True)
    print("DEFECT_COUNTS:", dict(Counter(r["defect"] for r in dropped)), flush=True)

if __name__ == "__main__":
    asyncio.run(main())
