"""Synthetic tasks plus a scripted Solver, tokenizer and trainer. None of these is a real model."""

import json
from pathlib import Path
from types import SimpleNamespace

from autoenvscaling.rewind_pddl.solver.client import Completion, InferenceError
from autoenvscaling.rewind_toolcall.env import ToolLibrary
from autoenvscaling.rewind_toolcall.solver import call_text, parse_calls
from autoenvscaling.trajectories.export import rl_sample_rows
from autoenvscaling.training.verl.worker import training_batch

TOOLS = Path(__file__).parent / "tools"


def library() -> ToolLibrary:
    return ToolLibrary(TOOLS)


def spec(index: int = 0, *, title: str | None = None) -> dict:
    title = title or f"Volume {index} of the Harbor Atlas"
    books = {f"B-{index}77": {"title": title, "shelf": f"S-{index}42"},
             f"B-{index}88": {"title": "Unrelated", "shelf": "S-000"}}
    calls = [
        {"name": "Library-search_books", "arguments": {"title": title, "limit": 5}, "masked_arguments": ["limit"]},
        {"name": "Library-get_book", "arguments": {"book_id": f"B-{index}77"}},
        {"name": "Library-reserve_book", "arguments": {"book_id": f"B-{index}77"}},
        {"name": "Library-add_note", "arguments": {"text": f"Shelf S-{index}42"}},
    ]
    return {"task_id": f"test/{index}", "servers": ["Library"],
            "instruction": [{"role": "user", "content": f"Please reserve '{title}' and note its shelf."}],
            "initial": {"Library": {"books": books, "loans": [], "notes": []}}, "calls": calls}


class Tokenizer:
    """One id per character of the JSON form of the conversation: enough to check row alignment."""
    pad_token_id = 0

    def apply_chat_template(self, messages, **_):
        return [1 + ord(c) % 250 for c in json.dumps([[m["role"], m["content"]] for m in messages])]


THOUGHT = "<think>\nmock\n</think>\n\n"


class Solver:
    """Follows the reference of whatever task the request belongs to.

    `fails(task_id, k, seed)` is asked on the first reply of an episode; True ends it at once.
    Its own replies start with a think block, which is how it tells them from the reference prefix.
    """

    model = "mock-solver"

    def __init__(self, tasks, fails=None):
        self.tasks, self.fails = tasks, fails or (lambda task_id, k, seed: False)
        self.seen = []

    async def complete(self, messages, *, max_tokens, temperature, seed, thinking=None):
        self.seen.append([dict(m) for m in messages])
        task = next(t for t in self.tasks() if t.instruction[-1] in messages)
        replies = [m["content"] for m in messages[messages.index(task.instruction[-1]) + 1:]
                   if m["role"] == "assistant"]
        made = sum(len(parse_calls(text)[0]) for text in replies)
        first = not any(text.startswith(THOUGHT) for text in replies)
        if made >= task.n_steps or (first and self.fails(task.task_id, made, seed)):
            text = THOUGHT + "Done."
        else:
            text = THOUGHT + call_text(task.calls[made])
        prompt = Tokenizer().apply_chat_template(messages)
        return Completion(text, len(prompt), 3, prompt_token_ids=prompt, response_token_ids=[7, 8, 9],
                          finish_reason="stop")


class BrokenSolver:
    model = "broken"

    async def complete(self, *args, **kwargs):
        raise InferenceError("down")


class Trainer:
    """The bridge protocol with a CPU stand-in for the update: it only builds the training tensors."""

    def __init__(self):
        self.updates, self.batches = [], []

    async def acquire(self):
        endpoint = SimpleNamespace(base_url="http://mock", model="mock", api_key_env="")
        return SimpleNamespace(endpoint=endpoint, update_index=len(self.updates))

    async def recover_update(self, step):
        return self.updates[-1] if self.updates else None

    async def submit(self, handle, groups, *, role):
        rows = rl_sample_rows(groups)
        fields, group_ids = training_batch(Tokenizer(), rows, max_tokens=10**6, ranks=4)
        self.batches.append((rows, fields))
        self.updates.append({"step": len(self.updates) + 1, "update_index": handle.update_index,
                             "group_ids": group_ids})

    def confirmed_update(self, index):
        return self.updates[index]

    async def close(self):
        pass
