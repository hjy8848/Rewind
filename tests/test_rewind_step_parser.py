import pytest

from autoenvscaling.rewind.oracle.step_parser import parse_steps, parse_task, strip_step_markers
from autoenvscaling.tasks import HarborTask


def test_side_effecting_header_command_moves_to_first_step():
    preamble, steps = parse_steps("set -e; mkdir data; cd /app; # STEP 1: build\ntouch result\n")
    assert preamble == ""
    assert steps[0].title == "build"
    assert steps[0].script == "set -e; mkdir data; cd /app; \ntouch result\n"


def test_header_preserves_session_directives_but_moves_effects():
    preamble, steps = parse_steps(
        "#!/bin/bash\n# bootstrap\n\nshopt -s nullglob\ntrap 'echo done; echo end' EXIT\n"
        "echo 'data; # STEP 99' > file\nexport MODE=test\n# STEP 1\ncp file result\n"
    )
    assert preamble == (
        "#!/bin/bash\n# bootstrap\n\nshopt -s nullglob\ntrap 'echo done; echo end' EXIT\n"
    )
    assert steps[0].script == "echo 'data; # STEP 99' > file\nexport MODE=test\ncp file result\n"


def test_reconstruction_matches_original_bytes_without_step_markers(tmp_path):
    header = b"#!/bin/bash\r\nset -e  # keep spacing\r\n\r\n"
    prologue = b"mkdir data; cd /app  \r\nexport MODE=test\r\n"
    body = b"echo '# STEP 90' > result\r\n"
    tail = b"\tcd /app\r\ncp result final"
    script = header + prologue + b"# STEP 1: build\r\n" + body + b"# STEP 2\r\n" + tail
    (tmp_path / "solution").mkdir()
    (tmp_path / "solution" / "solve.sh").write_bytes(script)
    parsed = parse_task(HarborTask(tmp_path))
    assert parsed.preamble.encode() == header
    assert parsed.steps[0].script.encode() == prologue + body
    reconstructed = (parsed.preamble + "".join(step.script for step in parsed.steps)).encode()
    assert reconstructed == header + prologue + body + tail
    assert reconstructed == strip_step_markers(script.decode()).encode()


def test_unmarked_script_is_returned_verbatim():
    script = "#!/bin/bash\r\nset -e; mkdir data\r\necho '# STEP 1' > data/result"
    assert parse_steps(script) == (script, [])


def test_merges_session_only_steps_and_preserves_program():
    preamble, steps = parse_steps(
        "#!/bin/bash\nset -eo pipefail\n"
        "# STEP 4: change directory\ncd /app\n"
        "# STEP 5 export mode\n# temporary setting\nexport MODE=test\n"
        "# STEP 7: create input\necho data > input\n"
        "# STEP 8: build output\ncp input output\n"
        "# STEP 9: report\necho done\n"
    )
    assert preamble == "#!/bin/bash\nset -eo pipefail\n"
    assert [step.index for step in steps] == [1, 2]
    assert [step.title for step in steps] == ["create input", "build output"]
    assert steps[0].script == "cd /app\n# temporary setting\nexport MODE=test\necho data > input\n"
    assert steps[1].script == "cp input output\necho done\n"


def test_only_plain_session_commands_are_merged():
    _, steps = parse_steps(
        "# STEP 1\ncd /app; export MODE=test\n"
        "# STEP 2\necho one#two > input\n"
        "# STEP 3\necho another && cp input output\n"
    )
    assert [step.script for step in steps] == [
        "cd /app; export MODE=test\necho one#two > input\n",
        "echo another && cp input output\n",
    ]


@pytest.mark.parametrize("solve, expected_count", [
    ("touch a\n", 0),
    ("# STEP 1\ncd /app\n# STEP 2\nexport X=y\n# STEP 3\ntouch a\n", 1),
    ("# STEP 1\ntouch a\n# STEP 2\ntouch b\n# STEP 3\ntouch c\n", 3),
])
def test_unvalidated_task_only_starts_at_zero(tmp_path, solve, expected_count):
    solution = tmp_path / "solution"
    solution.mkdir()
    (solution / "solve.sh").write_text(solve, encoding="utf-8")

    parsed = parse_task(HarborTask(tmp_path))
    assert parsed.n_steps == expected_count
    assert parsed.startable_k == [0]
    assert not parsed.sliceable
    assert not parsed.validated_3x
    assert any("touch a" in code for code in [parsed.preamble, *(s.script for s in parsed.steps)])


@pytest.mark.parametrize("body, starts_daemon", [
    ("service demo start", True),
    ("service demo restart", True),
    ("systemctl start demo", True),
    ("nohup demo", True),
    ("demo & # run in background", True),
    ("supervisord", True),
    ("daemon demo", True),
    ("# nohup demo\ntouch output", False),
    ("service demo status", False),
    ("echo $(touch output)", False),
])
def test_daemon_diagnostics(body, starts_daemon):
    _, steps = parse_steps(f"# STEP 1: run\n{body}\n# STEP 2: copy\ncp in out\n")
    assert len(steps) == 2
    assert steps[0].starts_daemon is starts_daemon


def test_over_limit_merges_adjacent_steps_in_order():
    lines = [f"touch file_{index}\n" for index in range(12)]
    script = "".join(f"# STEP {index}\n{line}" for index, line in enumerate(lines, start=1))
    _, steps = parse_steps(script)
    assert [step.index for step in steps] == list(range(1, 11))
    assert "".join(step.script for step in steps) == "".join(lines)
