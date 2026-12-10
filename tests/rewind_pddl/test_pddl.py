"""P0 parser, transition semantics, planner status and split isolation tests."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

pytest.importorskip("pddl")

from autoenvscaling.rewind_pddl import planner
from autoenvscaling.rewind_pddl.data import manifest
from autoenvscaling.rewind_pddl.pddl.executor import Executor
from autoenvscaling.rewind_pddl.pddl.parser import parse_domain, parse_problem_text


@pytest.mark.parametrize(("domain_name", "action"), [
    ("sokoban", "push"), ("floortile", "paint"), ("childsnack", "serve"),
    ("spanner", "tighten"), ("blocksworld", "stack"),
])
def test_action_legality_and_goals(tmp_path, domain_name, action):
    raw = f"""
    (define (domain {domain_name})
      (:requirements :strips :typing :negative-preconditions :equality)
      (:types entity spot - object piece - entity)
      (:constants end - spot)
      (:predicates (at ?x - entity ?y - spot) (locked ?y - spot))
      (:action {action}
       :parameters (?item - entity ?from ?to - spot)
       :precondition (and (at ?item ?from) (not (locked ?to)) (not (= ?from ?to)))
       :effect (and (not (at ?item ?from)) (at ?item ?to))))
    """
    domain_file = tmp_path / "domain.pddl"
    domain_file.write_text(raw.upper())
    domain = parse_domain(domain_file)
    problem = parse_problem_text(f"""
    (define (problem sample) (:domain {domain_name})
      (:objects item - piece start - spot)
      (:init (at item start))
      (:goal (and (at item end) (not (at item start)))))
    """, domain)
    executor = Executor(domain, problem)
    legal = (action, "item", "start", "end")
    assert executor.check(problem.init, legal) is None
    assert "unknown action" in executor.check(problem.init, ("missing",))
    assert "expects 3" in executor.check(problem.init, (action,))
    assert "unknown object" in executor.check(problem.init, (action, "unknown", "start", "end"))
    assert "expected entity" in executor.check(problem.init, (action, "start", "start", "end"))
    assert "missing precondition" in executor.check(problem.init, (action, "item", "end", "start"))
    assert "negative precondition" in executor.check(problem.init, (action, "item", "start", "start"))
    assert executor.goal_fraction(problem.init) == 0.0
    end = executor.run(problem.init, [legal])
    assert end == frozenset({("at", "item", "end")})
    assert executor.goal_reached(end) and executor.goal_fraction(end) == 1.0
    assert parse_problem_text(planner.problem_source(problem, end), domain).init == end


def test_unsupported_requirement_fails(tmp_path):
    path = tmp_path / "domain.pddl"
    path.write_text("(define (domain d) (:requirements :disjunctive-preconditions) (:predicates (p)))")
    with pytest.raises(ValueError, match="Unsupported PDDL requirements: :disjunctive-preconditions"):
        parse_domain(path)


@pytest.mark.parametrize(("exit_code", "status"), [(11, "unsolvable"), (23, "timeout"), (12, "incomplete")])
def test_planner_distinguishes_unsolvable_timeout_and_incomplete(tmp_path, monkeypatch, exit_code, status):
    fake = tmp_path / "fast-downward"
    fake.write_text(f"#!/bin/sh\nexit {exit_code}\n")
    fake.chmod(0o700)
    monkeypatch.setenv("FAST_DOWNWARD", str(fake))
    from autoenvscaling.rewind_pddl.pddl.model import Domain, Problem

    domain = Domain("d", {}, {"object": None}, {}, {}, "(define (domain d))")
    problem = Problem("p", "d", {}, frozenset(), frozenset(), frozenset())
    result = planner.solve_from_state(domain, problem, problem.init)
    assert result == planner.PlanResult(status)


@pytest.mark.parametrize("mode", ["train", "scan", "generate"])
def test_official_test_isolation_and_cross_split_collision(tmp_path, mode):
    relative = Path("ferry/test/easy/p.pddl")
    fixture = b"data"
    file = tmp_path / relative
    file.parent.mkdir(parents=True)
    file.write_bytes(fixture)
    test = manifest.Entry("ferry", "test", "easy", relative.as_posix(), "official", {}, None,
                          sha256(fixture).hexdigest(), "canonical", 1, "commit")
    manifest.write(tmp_path / "manifest.jsonl", [test])
    with manifest.process_mode(mode), pytest.raises(AssertionError, match="eval mode"):
        manifest.load(tmp_path, split="test")
    with manifest.process_mode(mode), pytest.raises(AssertionError, match="eval mode"):
        manifest.read_problem(tmp_path, test)
    with manifest.process_mode("eval"):
        assert manifest.load(tmp_path, split="test") == [test]
        assert manifest.read_problem(tmp_path, test) == file
    with pytest.raises(ValueError, match="Cross-split duplicate"):
        manifest.assert_disjoint([test, replace(test, split="train", path="ferry/train/p.pddl")])
