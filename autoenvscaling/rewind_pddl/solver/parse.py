"""Read actions from the last complete actions block."""

import re

from ..pddl.model import GroundAction

_BLOCK = re.compile(r"<actions>((?:(?!<actions>).)*?)</actions>", re.DOTALL | re.IGNORECASE)
_ACTION = re.compile(r"\(([^()]+)\)")


def parse_actions(text: str, max_actions: int) -> tuple[list[GroundAction], int]:
    blocks = _BLOCK.findall(text)
    actions = [tuple(body.lower().split()) for body in _ACTION.findall(blocks[-1])
               if body.strip()] if blocks else []
    return actions[:max_actions], max(0, len(actions) - max_actions)
