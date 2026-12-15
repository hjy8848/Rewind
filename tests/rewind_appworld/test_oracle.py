import json
from types import SimpleNamespace

import pytest

from autoenvscaling.rewind_appworld.oracle import OracleError, instrument_reference
from autoenvscaling.rewind_appworld.world import application_state


def test_instrument_preserves_scope_compound_statements_and_early_return():
    source = """\
def scale(value):
    return 2 * value

def solution(apis, requester):
    total = 0
    for item in [1, 2, 3]:
        if item % 2:
            total += scale(item)
    if total == 8:
        apis.append(total)
        return
    apis.append(-1)
"""
    names = {}
    exec(instrument_reference(source), names)
    values = []
    steps = names["solution"](values, None)
    assert list(steps) == [1, 2]
    assert values == [8]


def test_instrument_rejects_unexpected_solution_interface():
    with pytest.raises(OracleError, match="one compiled solution"):
        instrument_reference("def helper():\n    return 1\n")


def test_application_state_counts_persistent_app_changes(tmp_path):
    file = tmp_path / "model_hashes.json"
    world = SimpleNamespace(output_db_home_path_on_disk=tmp_path)

    def digest(data):
        file.write_text(json.dumps(data))
        return application_state(world)

    original = digest({"spotify": {"Playlist": "a", "Session": "a"}, "supervisor": {"Task": "a"}})
    assert digest({"spotify": {"Playlist": "a", "Session": "b"}, "supervisor": {"Task": "b"}}) == original
    assert digest({"spotify": {"Playlist": "b", "Session": "b"}, "supervisor": {"Task": "b"}}) != original
