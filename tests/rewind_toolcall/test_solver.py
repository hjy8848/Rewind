import json

import pytest

from autoenvscaling.rewind_toolcall.oracle import build_task
from autoenvscaling.rewind_toolcall.rollouts import TOKEN_KEY, make_group
from autoenvscaling.rewind_toolcall.solver import (EpisodeConfig, call_text, parse_calls, response_text,
                                                  run_episode, system_message)
from autoenvscaling.trajectories.export import rl_sample_rows
from autoenvscaling.training.verl.worker import training_batch

from .helpers import BrokenSolver, Solver, THOUGHT, Tokenizer, library, spec


def test_parse_calls_ignores_thinking_and_counts_bad_blocks():
    call = {"name": "Library-get_book", "arguments": {"book_id": "B"}}
    assert parse_calls(f"<think>{call_text(call)}</think>\n{call_text(call)}") == ([call], 0)
    assert parse_calls("<think>" + call_text(call)) == ([], 0)
    assert parse_calls("<tool_call>{oops}</tool_call>") == ([], 1)


@pytest.mark.parametrize("k", [0, 2, 3])
async def test_multi_turn_episode_from_each_start(k):
    task = build_task(library(), spec())
    solver = Solver(lambda: [task])
    result = await run_episode(task, k, solver, EpisodeConfig(), seed=1)
    assert result.reward == 1 and result.outcome == "success"
    assert result.n_calls == task.n_steps - k and len(result.turns) == task.n_steps - k + 1
    first = solver.seen[0]
    # The first prompt holds exactly the k executed calls and their results, nothing later.
    assert [m["role"] for m in first] == ["system", "user"] + ["assistant", "user"] * k
    assert first[3:2 + 2 * k:2] == [{"role": "user", "content": response_text([r])} for r in task.results[:k]]
    for call in task.calls[k:]:
        assert call_text(call) not in json.dumps([m for m in first[1:]])
    assert result.prompt_messages == len(first)


async def test_failures_and_infra_errors():
    task = build_task(library(), spec())
    lazy = await run_episode(task, 1, Solver(lambda: [task], fails=lambda *a: True), EpisodeConfig(), seed=1)
    assert lazy.reward == 0 and not lazy.calls_ok and lazy.outcome == "answered"
    broken = await run_episode(task, 0, BrokenSolver(), EpisodeConfig(), seed=1)
    assert broken.reward is None
    short = await run_episode(task, 0, Solver(lambda: [task]), EpisodeConfig(budget_factor=0.5, min_turns=1),
                              seed=1)
    assert short.outcome == "budget_exhausted" and short.reward == 0


async def test_huge_results_are_cut_and_a_broken_environment_scores_zero(monkeypatch):
    task = build_task(library(), spec())
    real = task.session_at

    def session_at(k):
        session, observations = real(k)
        session.call = lambda name, arguments: (True, "x" * 50000)

        def state():
            raise RuntimeError("cannot save")

        session.state = state
        return session, observations

    monkeypatch.setattr(task, "session_at", session_at)
    result = await run_episode(task, 3, Solver(lambda: [task]), EpisodeConfig(), seed=1)
    assert result.reward == 0 and result.calls_ok and not result.state_ok
    assert any("[result truncated]" in m["content"] and len(m["content"]) < 17000 for m in result.messages)


def test_tool_block_matches_the_qwen_template_text():
    text = system_message([{"type": "function", "function": {"name": "f"}}])
    assert text.startswith("# Tools\n\nYou may call one or more functions")
    assert '<tools>\n{"type": "function", "function": {"name": "f"}}\n</tools>' in text
    assert system_message([], base="Be brief.").startswith("Be brief.\n\n# Tools")


async def test_training_rows_put_loss_only_on_generated_replies():
    task = build_task(library(), spec())
    good = await run_episode(task, 2, Solver(lambda: [task]), EpisodeConfig(), seed=1)
    bad = await run_episode(task, 2, Solver(lambda: [task], fails=lambda *a: True), EpisodeConfig(), seed=2)
    group = make_group(task.task_id, 2, 1, [good, bad])
    assert group.rewards == [1.0, 0.0] and len(group.samples) == len(good.turns) + len(bad.turns)
    for sample in group.samples:
        assert sample.messages[-1]["content"].startswith(THOUGHT)  # never a reference-prefix turn
        assert sample.metadata[TOKEN_KEY]["prompt"] == Tokenizer().apply_chat_template(sample.messages[:-1])
    assert {s.advantage for s in group.samples} == {0.5, -0.5}
    fields, ids = training_batch(Tokenizer(), rl_sample_rows([group]), max_tokens=10**6, ranks=2)
    assert ids == [group.group_id]
    assert all(sum(mask) in (0, 3) for mask in fields["response_mask"])  # only the 3 sampled ids
    # Each episode carries the same total weight however many replies it has.
    weights = {}
    for sample, advantages in zip(group.samples, fields["advantages"]):
        weights[sample.trajectory_id] = weights.get(sample.trajectory_id, 0) + sum(advantages) / 3
    assert weights[good.trajectory_id] == pytest.approx(-weights[bad.trajectory_id])
    with pytest.raises(ValueError, match="differ"):
        rows = rl_sample_rows([group])
        rows[0]["messages"] = [{"role": "user", "content": "changed"}, rows[0]["messages"][-1]]
        training_batch(Tokenizer(), rows, max_tokens=10**6, ranks=2)


async def test_no_group_without_variance_and_missing_ids_are_an_error():
    task = build_task(library(), spec())
    good = await run_episode(task, 3, Solver(lambda: [task]), EpisodeConfig(), seed=1)
    assert make_group(task.task_id, 3, 1, [good, good]) is None
    bad = await run_episode(task, 3, Solver(lambda: [task], fails=lambda *a: True), EpisodeConfig(), seed=2)
    good.turns[0]["prompt_token_ids"] = None
    with pytest.raises(RuntimeError, match="token IDs"):
        make_group(task.task_id, 3, 1, [good, bad])


def test_dual_reward_shaping_and_failure_filter():
    from autoenvscaling.rewind_toolcall.proposer import _is_task_failure
    from autoenvscaling.rewind_toolcall.solver import compute_train_reward

    # Clean success
    assert compute_train_reward(calls_ok=True, state_ok=True, n_made=2, extra_calls=0,
                                failed_calls=0, format_errors=0, termination_reason="answered") == 1.0
    # Penalties without double-counting
    assert compute_train_reward(calls_ok=True, state_ok=True, n_made=4, extra_calls=2,
                                failed_calls=1, format_errors=1, termination_reason="answered") == 0.8
    # Read-only no-op guard (state_ok=True with 0 calls gets 0.0, not 0.5)
    assert compute_train_reward(calls_ok=False, state_ok=True, n_made=0, extra_calls=0,
                                failed_calls=0, format_errors=0, termination_reason="answered") == 0.0
    # Partial credit when calls were made and state matches
    assert compute_train_reward(calls_ok=False, state_ok=True, n_made=1, extra_calls=0,
                                failed_calls=0, format_errors=0, termination_reason="answered") == 0.5
    # Non-stopped episodes always get 0.0
    assert compute_train_reward(calls_ok=True, state_ok=True, n_made=2, extra_calls=0,
                                failed_calls=0, format_errors=0, termination_reason="budget_exhausted") == 0.0
    assert compute_train_reward(calls_ok=True, state_ok=True, n_made=2, extra_calls=0,
                                failed_calls=0, format_errors=0, termination_reason="truncated") == 0.0

    # Proposer failure filter drops stop-only failures and infra errors
    assert _is_task_failure({"reward": 0.0, "task_success": False, "termination_reason": "answered"}) is True
    assert _is_task_failure({"reward": 0.0, "task_success": True, "termination_reason": "budget_exhausted"}) is False
    assert _is_task_failure({"reward": 0.0, "task_success": False, "termination_reason": "infra_error"}) is False
    assert _is_task_failure({"reward": 1.0, "task_success": True, "termination_reason": "answered"}) is False


async def test_make_group_uses_train_reward_while_keeping_binary_curriculum_reward():
    task = build_task(library(), spec())
    clean = await run_episode(task, 3, Solver(lambda: [task]), EpisodeConfig(), seed=1)
    noisy = await run_episode(task, 3, Solver(lambda: [task]), EpisodeConfig(), seed=2)
    assert clean.reward == 1.0 and clean.train_reward == 1.0 and clean.episode_success is True
    # Simulate a noisy-but-solved rollout: binary curriculum reward stays 1.0, train_reward is penalized.
    noisy.train_reward = 0.85
    group = make_group(task.task_id, 3, 1, [clean, noisy])
    assert group is not None
    assert group.rewards == [1.0, 0.85]
    assert clean.reward == 1.0 and noisy.reward == 1.0
    assert group.samples[0].advantage == pytest.approx(0.075)
    assert group.samples[-1].advantage == pytest.approx(-0.075)
