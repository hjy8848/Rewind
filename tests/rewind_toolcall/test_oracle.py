import json
import time

import pytest

from autoenvscaling.rewind_toolcall.env import Session, ToolLibrary
from autoenvscaling.rewind_toolcall.holdout import Holdout
from autoenvscaling.rewind_toolcall.oracle import InvalidTask, build_task
from autoenvscaling.rewind_toolcall.verifier import calls_covered

from .helpers import library, spec


def test_tool_schemas_hide_scenario_tools_and_describe_arguments():
    tools = {t["function"]["name"]: t["function"] for t in library().schemas(["Library"])}
    assert set(tools) == {"Library-search_books", "Library-get_book", "Library-reserve_book", "Library-add_note"}
    search = tools["Library-search_books"]["parameters"]
    assert search["required"] == ["title"] and search["properties"]["limit"]["default"] == 5
    assert "Find books" in tools["Library-search_books"]["description"]


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="the zone of a process cannot be changed here")
def test_tools_always_see_utc_plus_8():
    library()
    assert time.timezone == -8 * 3600 and time.localtime(0).tm_hour == 8


def test_sessions_are_independent_and_restorable():
    lib, task = library(), spec()
    first = lib.session(["Library"], task["initial"])
    second = lib.session(["Library"], task["initial"])
    ok, text = first.call("Library-reserve_book", {"book_id": "B-077"})
    assert ok and json.loads(text)["loan_count"] == 1
    assert second.state()["Library"]["loans"] == []
    assert first.state()["Library"]["loans"] == ["B-077"]
    assert task["initial"]["Library"]["loans"] == []  # the task's own data is never mutated
    assert Session.restore(lib, first.save()).state() == first.state()


@pytest.mark.parametrize("name, arguments", [
    ("Library-reserve_book", {"book_id": "missing"}), ("Library-reserve_book", "B-077"),
    ("Library-load_scenario", {"scenario": {}}), ("Other-get_book", {}), ("Library-nothing", {}),
    ("Library-get_book", {"wrong": 1}),
])
def test_bad_calls_are_observations(name, arguments):
    ok, text = library().session(["Library"], spec()["initial"]).call(name, arguments)
    assert not ok and text.startswith("Error")


def test_every_start_replays_and_neither_noop_nor_extra_write_passes():
    task = build_task(library(), spec())
    assert task.startable_k == [0, 1, 2, 3]
    for k in task.startable_k:
        session, observations = task.session_at(k)
        assert observations == task.results[:k]
        assert task.score(k, [], session.state())["reward"] == 0
        made = [c for c in task.calls[k:] if session.call(c["name"], c["arguments"])[0]]
        assert task.score(k, made, session.state())["reward"] == 1
        session.call("Library-add_note", {"text": "extra"})
        verdict = task.score(k, made, session.state())
        assert verdict["calls_ok"] and not verdict["state_ok"] and verdict["reward"] == 0


def test_right_state_without_the_remaining_calls_fails():
    task = build_task(library(), spec())
    session, _ = task.session_at(0)
    for call in task.calls[2:]:  # the two writes give the final state without the two reads
        session.call(call["name"], call["arguments"])
    verdict = task.score(0, task.calls[2:], session.state())
    assert verdict["state_ok"] and not verdict["calls_ok"] and verdict["reward"] == 0


def test_masked_arguments_numbers_and_matching():
    reference = [{"name": "a", "arguments": {"q": "x", "n": 5}, "masked_arguments": ["n"]},
                 {"name": "a", "arguments": {"q": "x", "n": 1}}]
    assert calls_covered([{"name": "a", "arguments": {"q": "x", "n": 1.0}},
                          {"name": "a", "arguments": {"q": "x", "n": 9, "more": 1}}], reference)
    assert not calls_covered([{"name": "a", "arguments": {"q": "x", "n": 1}}], reference)
    assert not calls_covered([{"name": "a", "arguments": {"q": "y", "n": 5}}], reference[:1])


def meeting_task(text="Meeting at 14:00 tomorrow, please be on time. Room 305."):
    data = spec()
    data["instruction"] = [{"role": "user", "content": "Reserve 'Volume 0 of the Harbor Atlas', then leave a "
                                                       "note that the team meets tomorrow at 14:00 in room 305."}]
    data["calls"][3]["arguments"] = {"text": text}
    return build_task(library(), data, free_wording=True)


def play(task, calls):
    session, _ = task.session_at(0)
    made = [c for c in calls if session.call(c["name"], c["arguments"])[0]]
    return task.score(0, made, session.state())


def with_note(task, text):
    return task.calls[:3] + [{"name": "Library-add_note", "arguments": {"text": text}}]


def test_composed_wording_may_differ_but_keeps_its_facts():
    task = meeting_task()
    assert task.composed[3] == {"text": {"1400", "305"}} and not any(task.composed[:3])
    assert play(task, with_note(task, "Reminder: meeting tomorrow 14:00, room 305."))["reward"] == 1
    assert play(task, with_note(task, "Reminder: meeting tomorrow, room 305."))["reward"] == 0  # time lost
    assert play(task, with_note(task, "14:00 305"))["reward"] == 0  # nothing but the numbers
    assert play(task, with_note(task, ""))["reward"] == 0
    assert play(task, task.calls[:3])["reward"] == 0  # the note was never written


def test_chinese_wording_is_compared_by_character_pairs():
    task = meeting_task("明天下午开会，请准时参加。")
    assert play(task, with_note(task, "请记得参加明天下午的会议。"))["reward"] == 1
    assert play(task, with_note(task, "今晚一起吃饭吧"))["reward"] == 0


def test_tasks_that_need_composed_wording_are_rejected_by_default():
    data = spec()
    data["calls"][3]["arguments"] = {"text": "Shelf S-042"}  # "S-042" is in a result, the phrase is not
    with pytest.raises(InvalidTask, match="Free wording.*Library-add_note.text"):
        build_task(library(), data)


def test_wording_the_user_dictated_stays_exact():
    task = build_task(library(), spec())  # "S-042" comes from a result, the title from the user
    assert not any(task.composed)
    data = spec()
    data["instruction"][0]["content"] += " Write exactly: keep this dry"
    data["calls"][3]["arguments"] = {"text": "keep this dry"}
    task = build_task(library(), data)
    assert task.composed[3] == {}
    assert play(task, with_note(task, "please keep this dry"))["reward"] == 0


def test_extra_lookups_pass_even_when_a_tool_records_them_but_extra_writes_fail(tmp_path):
    source = (library().tools_dir / "Library.py").read_text(encoding="utf-8")
    source = source.replace("    return {\"ids\": found[:limit]}",
                            "    api.notes.append(\"searched \" + title)\n    return {\"ids\": found[:limit]}")
    (tmp_path / "Library.py").write_text(source, encoding="utf-8")
    task = build_task(ToolLibrary(tmp_path), spec())
    search = {"name": "Library-search_books", "arguments": {"title": "Unrelated"}}
    note = {"name": "Library-add_note", "arguments": {"text": "extra"}}
    for position in (0, 2, 4):
        calls = task.calls[:position] + [search] + task.calls[position:]
        assert play(task, calls)["reward"] == 1
    assert play(task, task.calls + [note])["reward"] == 0


def test_a_repeated_call_is_not_offered_as_a_start():
    data = spec()
    data["calls"] = data["calls"][:2] + [data["calls"][0]] + data["calls"][2:]
    task = build_task(library(), data)
    assert 0 in task.startable_k and not {1, 2} & set(task.startable_k)


@pytest.mark.parametrize("change, reason", [
    (lambda s: s.update(expected={"Library": s["initial"]["Library"]}), "stored final state"),
    (lambda s: s["calls"][1]["arguments"].update(book_id="nope"), "failed"),
    (lambda s: s["calls"][0].update(name="Library-save_scenario"), "unknown tools"),
    (lambda s: s.update(servers=["WikipediaServer"]), "network"),
    (lambda s: s.update(instruction=[{"role": "assistant", "content": "hi"}]), "user request"),
    (lambda s: s.update(calls=[]), "No reference"),
])
def test_unusable_tasks_are_rejected(change, reason):
    data = spec()
    change(data)
    with pytest.raises(InvalidTask, match=reason):
        build_task(library(), data)


def test_long_observations_are_rejected_instead_of_cut():
    with pytest.raises(InvalidTask, match="too long"):
        build_task(library(), spec(), observation_chars=10)


def test_state_that_depends_on_hidden_globals_is_rejected(tmp_path):
    source = (library().tools_dir / "Library.py").read_text(encoding="utf-8")
    source = source.replace('return {"reserved": book_id', 'api.notes.append(str(next(COUNTER)))\n'
                            '    return {"reserved": book_id')
    (tmp_path / "Library.py").write_text("import itertools\nCOUNTER = itertools.count()\n" + source,
                                         encoding="utf-8")
    with pytest.raises(InvalidTask, match="not deterministic"):
        build_task(ToolLibrary(tmp_path), spec())


def test_history_turns_are_allowed_before_the_request():
    data = spec()
    data["instruction"] = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi."},
                           *data["instruction"]]
    assert build_task(library(), data).startable_k


def test_holdout_rejects_overlapping_requests(tmp_path):
    question = "please reserve the harbor atlas volume zero and note which shelf it is on"
    (tmp_path / "BFCL_v4_multi_turn_base.json").write_text(
        json.dumps({"question": [[{"role": "user", "content": question}]]}) + "\n", encoding="utf-8")
    holdout = Holdout(tmp_path)
    assert holdout.overlaps([{"role": "user", "content": question.upper()}])
    assert holdout.overlaps([{"role": "user", "content": "Hi, " + question + " thank you"}])
    assert not holdout.overlaps([{"role": "user", "content": "book me a flight to lisbon next tuesday please"}])
    with pytest.raises(ValueError, match="inside the evaluation data"):
        holdout.assert_outside(tmp_path / "pool.jsonl")
    with pytest.raises(FileNotFoundError):
        Holdout(tmp_path / "none")
