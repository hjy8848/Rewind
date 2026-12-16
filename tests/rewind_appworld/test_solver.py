import asyncio
import os
import time
from threading import current_thread, main_thread
from types import SimpleNamespace

from autoenvscaling.rewind_appworld.pilot import select_specs, summarize
from autoenvscaling.rewind_appworld.rollout import RolloutSpec, run_many, run_one
from autoenvscaling.rewind_appworld.solver import (
    EpisodeConfig,
    build_initial_messages,
    clip,
    extract_code,
    run_episode,
    training_rows,
)
from autoenvscaling.rewind_pddl.solver.client import Completion
from autoenvscaling.training.verl.worker import encode_row


class FakeWorld:
    def __init__(self, outputs, finish_on=None):
        self.task = SimpleNamespace(instruction="Do it", supervisor=SimpleNamespace(
            first_name="Ann", last_name="Lee", email="a@x.com", phone_number="1"))
        self.outputs = list(outputs)
        self.run = []
        self.finish_on = finish_on

    def execute(self, code):
        assert current_thread() is main_thread()
        self.run.append(code)
        return self.outputs.pop(0)

    def task_completed(self):
        return self.finish_on is not None and len(self.run) >= self.finish_on


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    async def complete(self, messages, **kwargs):
        self.seen.append((list(messages), kwargs))
        text, finish = self.replies.pop(0)
        return Completion(text, prompt_tokens=10, completion_tokens=5, reasoning_tokens=2, finish_reason=finish)


def evaluate(world):
    ok = world.task_completed()
    return {"success": ok, "passed": int(ok), "total": 1, "completed": ok}


def test_extract_code_takes_last_nonempty_block():
    assert extract_code("x\n```python\na=1\n```\ny\n```python\nprint(a)\n```") == "print(a)"
    assert extract_code("```\nprint(1)\n```") == "print(1)"
    assert extract_code("no code") is None
    assert extract_code("```python\n\n```") is None


def test_clip_keeps_both_ends():
    text = "a" * 100 + "b" * 100
    out = clip(text, 20)
    assert out.startswith("a" * 10) and out.endswith("b" * 10) and "180 characters omitted" in out
    assert clip("short", 20) == "short"


def test_episode_counts_error_kinds_and_stops_when_done():
    world = FakeWorld(["ok out", "Execution failed.\nTraceback", "done"], finish_on=3)
    client = FakeClient([("```python\nprint(1)\n```", "stop"), ("no code here", "stop"),
                         ("```python\nboom\n```", "stop"), ("```python\napis.supervisor.complete_task()\n```", "stop")])
    result = asyncio.run(run_episode(client, world, EpisodeConfig(max_turns=5), evaluate=evaluate))
    assert result["turns"] == 4 or result["turns"] == 3
    assert result["invalid_code"] == 1
    assert result["execution_errors"] == 1
    assert result["completed"] and result["success"]
    assert result["prompt_tokens"] == 10 * result["turns"]
    # a reply with no code gets a corrective user message, not an execution
    assert len(world.run) == result["turns"] - 1


def test_episode_truncated_reply_and_turn_cap():
    world = FakeWorld([])
    client = FakeClient([("```python\nprint(", "length")] * 2)
    result = asyncio.run(run_episode(client, world, EpisodeConfig(max_turns=2), evaluate=evaluate))
    assert result["turns"] == 2 and result["truncated"] == 2 and not result["success"]
    assert world.run == []
    # the model sees an observation turn between its replies and thinking was requested
    assert client.seen[1][0][-1]["role"] == "user"
    assert client.seen[0][1]["thinking"] is True


class ThinkingChatML:
    """Mimics Qwen3: only the newest assistant turn keeps its reasoning when rendered."""
    pad_token_id = 0

    def apply_chat_template(self, messages, *, tools, tokenize):
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        out = ""
        for i, m in enumerate(messages):
            think = f"<think>{m['reasoning_content']}</think>" if i > last_user and m.get("reasoning_content") else ""
            out += f"<|im_start|>{m['role']}\n{think}{m['content']}<|im_end|>\n"
        return out

    def __call__(self, text, **kwargs):
        return {"input_ids": list(map(ord, text)), "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def test_turn_rows_put_loss_only_on_the_generated_reply():
    world = FakeWorld(["OBS-ONE", "OBS-TWO"], finish_on=2)
    client = FakeClient([("```python\nfirst\n```", "stop"), ("```python\nsecond\n```", "stop")])
    result = asyncio.run(run_episode(client, world, EpisodeConfig(max_turns=3), evaluate=evaluate))
    result["reasoning"] = ["THINK-ONE", "THINK-TWO"]
    rows = training_rows(result, group_id="g", advantage=0.5)
    assert [r["solver_step"] for r in rows] == [1, 2]
    trained = []
    for row in rows:
        _, response, mask = encode_row(ThinkingChatML(), row, max_tokens=100_000)
        trained.append("".join(chr(t) for t, keep in zip(response, mask, strict=True) if keep))
    assert trained == ["<think>THINK-ONE</think>```python\nfirst\n```<|im_end|>",
                       "<think>THINK-TWO</think>```python\nsecond\n```<|im_end|>"]
    result["turn_log"][0]["finish_reason"] = "length"
    assert [r["solver_step"] for r in training_rows(result, group_id="g", advantage=0.5)] == [2]


def test_official_react_prompt_renders_alternating_messages():
    world = FakeWorld([])
    msgs = build_initial_messages(world)
    assert len(msgs) >= 19 and msgs[0]["role"] == "user" and msgs[-1]["role"] == "user"
    for a, b in zip(msgs, msgs[1:]):
        assert a["role"] != b["role"], "consecutive same-role messages break Qwen3 chat template"
    joined = "\n".join(m["content"] for m in msgs)
    assert "{{" not in joined
    assert "Ann Lee" in msgs[-1]["content"] and "Do it" in msgs[-1]["content"]
    assert "D. Task-completion instructions:" in msgs[-1]["content"]
    assert "omit the answer argument" in msgs[-1]["content"]
    assert "Part of the work may already be done." in msgs[-1]["content"]


def test_extract_code_ignores_thinking():
    assert extract_code("<think>```python\ndraft\n```</think>no code") is None
    assert extract_code("<think>```python\ndraft\n```</think>\n```python\nfinal\n```") == "final"
    assert extract_code("<think>```python\ncut off\n```") is None


def _sleeper(spec, conn):
    time.sleep(60)


def _crasher(spec, conn):
    os._exit(3)


def _answerer(spec, conn):
    conn.send({"status": "ok", "result": {"success": True, "turns": 1}})
    conn.close()


def spec(task="t", k=0, sample=0):
    return RolloutSpec(task_id=task, statement=0, source_sha256="s", state_sha256="h", k=k, root="r",
                       url="u", model="m", sample=sample)


def test_worker_timeout_crash_and_success_are_separate_records():
    assert run_one(spec(), wall_timeout=1, target=_sleeper)["status"] == "timeout"
    crashed = run_one(spec(), wall_timeout=20, target=_crasher)
    assert crashed["status"] == "infra_worker" and "3" in crashed["error"]
    fine = run_one(spec(), wall_timeout=20, target=_answerer)
    assert fine["status"] == "ok" and fine["success"] is True and "episode" not in fine


def test_run_many_returns_every_record():
    records = list(run_many([spec(sample=i) for i in range(3)], workers=2, wall_timeout=20, target=_answerer))
    assert sorted(r["sample"] for r in records) == [0, 1, 2]


def test_pilot_selection_and_summary():
    rows = [{"task_id": "a", "source_sha256": "s", "starts": [
        {"k": 0, "statement": 0, "state_sha256": "h0"}, {"k": 1, "statement": 3, "state_sha256": "h1"},
        {"k": 2, "statement": 5, "state_sha256": "h2"}]},
        {"task_id": "b", "source_sha256": "s", "starts": [{"k": 0, "statement": 0, "state_sha256": "h"}]},
        {"task_id": "c", "error": "x"}]
    specs = select_specs(rows, root="r", url="u", model="m", samples=2, max_tasks=5, starts=1,
                         episode=EpisodeConfig(), api_timeout=30)
    assert [(s.task_id, s.k, s.sample) for s in specs] == [("a", 0, 0), ("a", 0, 1), ("a", 1, 0), ("a", 1, 1)]
    base = {"status": "ok", "turns": 4, "invalid_code": 0, "execution_errors": 1, "prompt_tokens": 100,
            "completion_tokens": 50, "wall_s": 2.0}
    out = summarize([{**base, "k": 0, "success": False}, {**base, "k": 1, "success": True},
                     {"k": 1, "status": "timeout"}])
    assert out["k0"]["success"] == 0.0 and out["later"]["success"] == 1.0
    assert out["later"]["infra"] == {"timeout": 1} and out["later"]["scored"] == 1
