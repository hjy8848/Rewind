"""Keep BFCL evaluation requests out of training.

Only the evaluation data is read here, only to reject overlapping training requests; nothing from
it is ever put into a prompt or a task.
"""

import json
import re
from pathlib import Path

SHINGLE = 8
MAX_SHARED = 0.3  # share of a request's word 8-grams that may also occur in the evaluation data


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _shingles(words):
    return {tuple(words[i:i + SHINGLE]) for i in range(len(words) - SHINGLE + 1)}


def _user_turns(value):
    if isinstance(value, dict):
        content = value.get("content")
        if value.get("role") == "user" and isinstance(content, str) \
                and not content.lstrip().startswith("<tool_response>"):
            yield content
        for item in value.values():
            yield from _user_turns(item)
    elif isinstance(value, list):
        for item in value:
            yield from _user_turns(item)


class Holdout:
    def __init__(self, data_dir):
        self.root = Path(data_dir).resolve()
        files = sorted(self.root.rglob("BFCL_*multi_turn*.json"))
        if not files:
            raise FileNotFoundError(f"No BFCL multi-turn data files under {self.root}")
        self.requests, self.shingles = set(), set()
        for path in files:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                for text in _user_turns(json.loads(line)):
                    words = _words(text)
                    self.requests.add(tuple(words))
                    self.shingles |= _shingles(words)
        if not self.requests:
            raise ValueError(f"No user requests found under {self.root}")

    def overlaps(self, instruction: list[dict]) -> bool:
        for text in _user_turns(instruction):
            words = _words(text)
            if tuple(words) in self.requests:
                return True
            own = _shingles(words)
            if own and len(own & self.shingles) / len(own) > MAX_SHARED:
                return True
        return False

    def assert_outside(self, *paths) -> None:
        for path in paths:
            if Path(path).resolve().is_relative_to(self.root):
                raise ValueError(f"Training input lies inside the evaluation data: {path}")
