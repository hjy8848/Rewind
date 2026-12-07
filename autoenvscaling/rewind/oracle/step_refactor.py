"""Annotate existing oracle scripts without accepting model-written shell commands."""

import json
import re
from time import time

import httpx

from autoenvscaling.rewind.ledger import BudgetLedger
from autoenvscaling.rewind.schemas import BudgetEvent

REFRACTOR_PROMPT = (
    'Insert 3 to 10 standalone comments of the form "# STEP 1: title" into this shell script. '
    'Use sequential numbers and only insert them at complete command boundaries with filesystem '
    'progress. Preserve every original line exactly. Return the script without Markdown fences.'
)
CLASSIFY_PROMPT = (
    "Classify this terminal task using exactly one label: multi_stage_build, root_cause_debug, "
    "forensics_extract, atomic_algorithm, coupled_refactor, ephemeral_state, unknown."
)
_LABELS = set(CLASSIFY_PROMPT.partition(": ")[2].removesuffix(".").split(", "))
_MARKER_LINE = re.compile(r"^# STEP [1-9][0-9]*: [^\r\n]+$")


class TaskAnnotationClient:
    def __init__(self, base_url: str, model: str, key: str | None, ledger: BudgetLedger):
        self.base_url = base_url
        self.model = model
        self.key = key
        self.ledger = ledger

    async def _complete(self, prompt: str, content: str) -> str:
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        with self.ledger.measure("validate"):
            async with httpx.AsyncClient(timeout=120, headers=headers) as client:
                response = await client.post(f"{self.base_url.rstrip('/')}/chat/completions", json={
                    "model": self.model, "messages": [{"role": "system", "content": prompt},
                                                      {"role": "user", "content": content}],
                })
                response.raise_for_status()
        data = response.json()
        usage = data.get("usage") or {}
        self.ledger.record(BudgetEvent(
            timestamp=time(), exp_name=self.ledger.exp_name, phase="validate",
            api_prompt_tokens=usage.get("prompt_tokens") or 0,
            api_completion_tokens=usage.get("completion_tokens") or 0,
            api_cost_usd=float(usage.get("cost") or 0),
        ))
        return data["choices"][0]["message"]["content"]

    async def annotate(self, script: str) -> str | None:
        candidate = await self._complete(REFRACTOR_PROMPT, script)
        original = script.splitlines()
        retained, inserted = [], []
        for line in candidate.splitlines():
            if len(retained) < len(original) and line == original[len(retained)]:
                retained.append(line)
            elif _MARKER_LINE.fullmatch(line):
                inserted.append(int(line.split()[2].removesuffix(":")))
            else:
                return None
        if retained != original or not 3 <= len(inserted) <= 10:
            return None
        if inserted != list(range(1, len(inserted) + 1)):
            return None
        return candidate.rstrip("\r\n") + ("\n" if script.endswith("\n") else "")

    async def classify(self, instruction: str, script: str) -> str:
        content = json.dumps({"instruction": instruction, "reference_solution": script})
        label = (await self._complete(CLASSIFY_PROMPT, content)).strip()
        return label if label in _LABELS else "unknown"
