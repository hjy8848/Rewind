import json
from datetime import date
from types import SimpleNamespace

import pytest

from autoenvscaling.rewind_toolcall import evaluate
from autoenvscaling.rewind_toolcall.data import build_pool, dependent_calls, load_specs, write_jsonl
from autoenvscaling.rewind_toolcall.env import ToolLibrary
from autoenvscaling.rewind_toolcall.holdout import Holdout
from autoenvscaling.rewind_toolcall.oracle import build_task
from autoenvscaling.rewind_toolcall.proposer import DEFAULTS, Rejected, parse_proposal, validate
from autoenvscaling.trajectories.schema import Assignment

from .helpers import library, spec
from .test_loop import proposal_text


def context(lib=None):
    lib = lib or library()
    parent = build_task(lib, spec(0))
    pool = SimpleNamespace(data=lib, _tasks={parent.task_id: parent})
    return parent, pool


def run_validate(data, tmp_path, *, assignment=None, lib=None, holdout=None, **config):
    parent, pool = context(lib)
    assignment = assignment or Assignment("a", parent.task_id, 0.5)
    return validate(parse_proposal(proposal_text(data)) if isinstance(data, dict) else parse_proposal(data),
                    task_id="toolcall/new", parent=parent, pool=pool, assignment=assignment,
                    config=DEFAULTS | config, out=tmp_path, holdout=holdout)


def test_a_valid_proposal_gets_its_oracle_and_verifier_from_replay(tmp_path):
    task = run_validate(spec(5), tmp_path)
    assert task.startable_k == [0, 1, 2, 3] and task.expected["Library"]["loans"] == ["B-577"]
    assert dependent_calls(task) == 2  # get_book needs the searched id, the note needs the shelf it read


@pytest.mark.parametrize("change, reason", [
    (lambda s: s["calls"].pop(), "calls"),
    (lambda s: s["calls"][2]["arguments"].update(book_id="ghost"), "failed"),
    (lambda s: s["instruction"][0].update(content="Call Library-get_book now."), "tool calls"),
    (lambda s: s["instruction"][0].update(content=spec(0)["instruction"][0]["content"]), "duplicates"),
    (lambda s: s["instruction"][0].update(
        content="Find 'Volume 5 of the Harbor Atlas', reserve B-577 and note S-542."), "earlier call"),
    (lambda s: s["calls"][3]["arguments"].update(text="A note of its own"), "Free wording"),
    (lambda s: (s["instruction"][0].update(content=s["instruction"][0]["content"]
                                           + f" Also note 'today {date.today().isoformat()}'."),
                s["calls"][3]["arguments"].update(text=f"today {date.today().isoformat()}")), None),
])
def test_bad_proposals_are_rejected(tmp_path, change, reason):
    data = spec(5)
    change(data)
    if reason is None:  # a date the proposer wrote into the arguments is not clock dependence
        assert run_validate(data, tmp_path).n_steps == 4
        return
    with pytest.raises(Rejected, match=reason):
        run_validate(data, tmp_path)


def test_unreadable_and_evaluation_overlapping_proposals(tmp_path):
    for text in ("no block", "<task>{not json}</task>", "<task>{}</task>"):
        with pytest.raises(Rejected):
            parse_proposal(text)
    (tmp_path / "BFCL_v4_multi_turn_base.json").write_text(json.dumps(
        {"question": [[{"role": "user", "content": spec(5)["instruction"][0]["content"]}]]}), encoding="utf-8")
    with pytest.raises(Rejected, match="evaluation"):
        run_validate(spec(5), tmp_path, holdout=Holdout(tmp_path))


def test_exercise_must_not_be_solved_by_the_parent_segment(tmp_path):
    assignment = Assignment("bn", "test/0", 0.0, extra={"bottleneck_id": "bn", "k_b": 0, "k_star": 4})
    copy_of_parent = spec(0, title=spec(0)["calls"][0]["arguments"]["title"])
    copy_of_parent["instruction"][0]["content"] = "Once more, reserve 'Volume 0 of the Harbor Atlas'."
    with pytest.raises(Rejected, match="parent's own segment"):
        run_validate(copy_of_parent, tmp_path, assignment=assignment)
    task = run_validate(spec(6), tmp_path, assignment=assignment)
    assert task.depth == 1 and task.parent_bottleneck_id == "bn"


def test_new_tool_server_needs_the_switch_and_a_passing_check(tmp_path):
    source = (library().tools_dir / "Library.py").read_text(encoding="utf-8").replace("Library", "Archive")
    data = spec(5)
    text = proposal_text(data).replace("Library", "Archive")
    body = json.loads(text[len("<task>"):-len("</task>")])
    body["new_servers"] = {"Archive": source}
    proposal = "<task>" + json.dumps(body) + "</task>"
    with pytest.raises(Rejected, match="not enabled"):
        run_validate(proposal, tmp_path)
    lib = ToolLibrary(library().tools_dir)
    task = run_validate(proposal, tmp_path, lib=lib, allow_new_tools=True)
    assert task.servers == ["Archive"] and lib.extra_paths["Archive"].endswith("Archive.py")
    body["new_servers"] = {"Broken": "while True:\n    pass\n"}
    with pytest.raises(Rejected, match="in time"):
        run_validate("<task>" + json.dumps(body) + "</task>", tmp_path, lib=ToolLibrary(library().tools_dir),
                     allow_new_tools=True, check_timeout_s=3)


def envfactory_row(data):
    final = library().session(data["servers"], data["initial"])
    for call in data["calls"]:
        final.call(call["name"], call["arguments"])
    return {"prompt": json.dumps(data["instruction"]),
            "reward_model": {"ground_truth": json.dumps(data["calls"])},
            "extra_info": {"mcp_factory_kwargs": {
                "mcp_servers": json.dumps(data["servers"]),
                "initial_config": json.dumps(data["initial"]),
                "final_config": json.dumps(final.state())}}}


def test_pool_building_filters_and_round_trips(tmp_path):
    short = spec(1)
    short["calls"] = short["calls"][:2]
    wrong_final = envfactory_row(spec(2))
    wrong_final["extra_info"]["mcp_factory_kwargs"]["final_config"] = json.dumps(spec(2)["initial"])
    rows = [envfactory_row(spec(0)), envfactory_row(short), wrong_final, envfactory_row(spec(0))]
    kept, rejected = build_pool(rows, library())
    assert [s["task_id"] for s in kept] == ["envfactory/0"] and kept[0]["changes_state"]
    assert rejected == {"too few calls": 1, "Reference replay does not reach the stored final state": 1,
                        "duplicate request": 1}
    write_jsonl(tmp_path / "pool.jsonl", kept)
    assert build_task(library(), load_specs(tmp_path / "pool.jsonl")[0]).startable_k == [0, 1, 2, 3]


def test_bfcl_commands_and_score_summary(tmp_path):
    ran = []
    args = SimpleNamespace(out=tmp_path / "eval", model="Qwen/Qwen3-8B-FC", category="multi_turn",
                           checkpoint="step0", host="h", port=1, generate_arg=["--num-threads", "4"])
    evaluate.run(args, execute=lambda command, **kwargs: ran.append((command, kwargs["env"])))
    assert [c[1] for c, _ in ran] == ["generate", "evaluate"] and "--skip-server-setup" in ran[0][0]
    assert ran[0][0][-2:] == ["--num-threads", "4"] and ran[0][1]["BFCL_PROJECT_ROOT"] == str(args.out.resolve())
    with pytest.raises(FileNotFoundError):
        evaluate.summarize(args.out)
    scores = args.out / "score" / "model"
    scores.mkdir(parents=True)
    for name, correct in (("base", 3), ("miss_func", 1)):
        (scores / f"BFCL_v4_multi_turn_{name}_score.json").write_text(
            json.dumps({"accuracy": correct / 4, "correct_count": correct, "total_count": 4}) + "\n{}\n")
    assert evaluate.summarize(args.out)["overall"] == {"correct_count": 4, "total_count": 8, "accuracy": 0.5}
    (args.out / "rollouts.jsonl").write_text("")
    with pytest.raises(SystemExit):
        evaluate.run(args, execute=lambda *a, **k: None)
