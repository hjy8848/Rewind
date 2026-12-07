"""Collect successful, verifier-scored solver tool trajectories for B2."""

import json
from pathlib import Path

from autoenvscaling.calibration.solver import run_solver
from autoenvscaling.rewind.calibration.calibrator import AccountedRunner
from autoenvscaling.rewind.runner import RewindRunner
from autoenvscaling.trajectories.export import ChatFormat, turns_to_messages, write_jsonl_atomic


def _sft_row(task_id, trajectory, chat):
    if trajectory.reward != 1.0:
        return None
    observed_turns = set()
    pending = {}
    for index, turn in enumerate(trajectory.turns):
        if turn.role == "assistant":
            pending.update((call["id"], index) for call in turn.tool_calls if call.get("id"))
        elif turn.role == "tool" and turn.tool_call_id in pending:
            observed_turns.add(pending.pop(turn.tool_call_id))
    if pending or len(observed_turns) < 2:
        return None
    messages = turns_to_messages(trajectory.turns, system_prompt=chat.system_prompt,
                                 arguments_format=chat.arguments_format)
    return {"messages": messages, "tools": chat.tools, "metadata": {
        "task_id": task_id, "trajectory_id": trajectory.trajectory_id,
        "model": trajectory.model, "reward": trajectory.reward,
    }}


async def collect_sft(tasks, teacher, *, runner, settings, ledger, out: Path,
                      chat: ChatFormat, attempts_per_task: int) -> int:
    if attempts_per_task < 1 or not chat.tools:
        raise ValueError("B2 needs a positive rejection budget and the shared tool schema")
    out.mkdir(parents=True, exist_ok=True)
    journal = out / "b2_attempts.jsonl"
    previous = []
    if journal.is_file():
        previous = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
    wrapped = RewindRunner(AccountedRunner(runner, ledger, phase="sft_collect"),
                           offline=settings.sandbox.harbor_env == "singularity")
    active = set()
    for task in tasks:
        key = f"{task.task_id}:{task.digest()}:{teacher.model}"
        active.add(key)
        records = [row for row in previous if row["key"] == key]
        for _ in range(len(records), attempts_per_task):
            if ledger.should_stop() or any(row["sft"] for row in records):
                break
            found = await run_solver(task, teacher, n=1, harbor_env=settings.sandbox.harbor_env,
                                     runner=wrapped)
            if len(found) != 1 or found[0].reward is None:
                raise RuntimeError(f"{task.task_id}: SFT sampler did not return a scored trial")
            trajectory = found[0]
            row = {"key": key, "trajectory": json.loads(trajectory.to_json()),
                   "sft": _sft_row(task.task_id, trajectory, chat)}
            with journal.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            records.append(row)
            previous.append(row)
    return write_jsonl_atomic(out / "b2_sft.jsonl", (row["sft"] for row in previous
                                                    if row["key"] in active and row["sft"]))
