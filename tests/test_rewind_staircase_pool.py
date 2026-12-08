from random import Random

import pytest

from autoenvscaling.rewind.schemas import StaircaseState
from autoenvscaling.rewind.training.staircase_pool import StaircaseConfig, StaircaseTaskPool


def make_state(k):
    return StaircaseState(task_id="task", n_steps=7, startable_k=[0, 2, 5, 6],
                          k_star=k, initial_k_star=k)


@pytest.mark.parametrize("reward", [0.0, 1.0])
def test_mixed_groups_have_history_but_do_not_change_counters_or_star(reward):
    pool = StaircaseTaskPool(StaircaseConfig(ablation_local_mix_75_25=True))
    state = make_state(5)
    pool.update_after_group(state, 0, 5, True, [1.0])
    for step in range(1, 4):
        pool.update_after_group(state, step, 2, False, [reward, reward])
        assert state.k_star == 5
        assert (state.consecutive_high, state.consecutive_low) == (1, 0)
    assert state.history[-1] == {
        "global_step": 3, "k_used": 2, "is_primary_k": False, "mean": reward, "var": 0.0,
    }
    pool.update_after_group(state, 4, 5, True, [1.0])
    assert state.k_star == 2


def test_mix_uses_75_percent_boundary_and_previous_legal_start(monkeypatch):
    pool = StaircaseTaskPool(StaircaseConfig(ablation_local_mix_75_25=True))
    state = make_state(5)
    rng = Random(0)
    draws = iter([0.749, 0.75, 0.999])
    monkeypatch.setattr(rng, "random", lambda: next(draws))
    assert pool.sample_rollout_k(state, rng) == (5, True)
    assert pool.sample_rollout_k(state, rng) == (2, False)
    assert pool.sample_rollout_k(state, rng) == (2, False)


def test_zero_has_no_mix_and_becomes_an_anchor_then_recovers():
    pool = StaircaseTaskPool()
    state = make_state(0)
    rng = Random(0)
    assert [pool.sample_rollout_k(state, rng) for _ in range(100)] == [(0, True)] * 100
    pool.update_after_group(state, 1, 0, True, [0.5, 1.0])
    assert not state.mastered_zero
    pool.update_after_group(state, 2, 0, True, [0.5, 1.0])
    assert state.mastered_zero and state.sampling_weight == 0.15
    pool.update_after_group(state, 3, 0, True, [0.0, 0.5])
    pool.update_after_group(state, 4, 0, True, [0.0, 0.5])
    assert state.k_star == 2
    assert not state.mastered_zero and state.sampling_weight == 1.0


def test_moves_only_through_valid_starts_and_stops_at_the_highest_start():
    pool = StaircaseTaskPool(StaircaseConfig(ablation_local_mix_75_25=True))
    state = make_state(0)
    transitions = [(0.25, 2), (0.25, 5), (0.25, 6), (0.25, 6),
                   (0.75, 5), (0.75, 2), (0.75, 0)]
    for index, (reward, expected_k) in enumerate(transitions):
        start = state.k_star
        pool.update_after_group(state, 2 * index + 1, start, True, [reward])
        assert state.k_star == start
        pool.update_after_group(state, 2 * index + 2, start, True, [reward])
        assert state.k_star == expected_k


def test_probe_rewind_commits_on_positive_variance_and_cools_down_on_failure():
    pool = StaircaseTaskPool()
    state = make_state(5)
    rng = Random(0)

    # Normally 100% from k*.
    assert [pool.sample_rollout_k(state, rng) for _ in range(20)] == [(5, True)] * 20

    # A single group at k* with mean >= 0.75 schedules a probe at prev_startable (2).
    pool.update_after_group(state, 1, 5, True, [0.75, 0.75])
    assert state.k_star == 5 and state.pending_probe_k == 2
    assert pool.sample_rollout_k(state, rng) == (2, False)

    # Probe fails (mean < 0.25) -> stays at k*=5 with 2-group cooldown.
    pool.update_after_group(state, 2, 2, False, [0.0, 0.2])
    assert state.k_star == 5 and state.pending_probe_k is None and state.rewind_cooldown == 2

    # During 2-group cooldown, high scores at k*=5 do NOT trigger another probe.
    assert pool.sample_rollout_k(state, rng) == (5, True)
    pool.update_after_group(state, 3, 5, True, [1.0, 1.0])
    assert state.pending_probe_k is None and state.rewind_cooldown == 1

    assert pool.sample_rollout_k(state, rng) == (5, True)
    pool.update_after_group(state, 4, 5, True, [1.0, 1.0])
    assert state.pending_probe_k is None and state.rewind_cooldown == 0

    # Cooldown expired -> next high group triggers a probe again.
    pool.update_after_group(state, 5, 5, True, [1.0, 1.0])
    assert state.pending_probe_k == 2 and pool.sample_rollout_k(state, rng) == (2, False)

    # Zero-variance probe (mean >= 0.25 but var == 0) does NOT commit rewind; cools down 2 groups.
    pool.update_after_group(state, 6, 2, False, [0.5, 0.5])
    assert state.k_star == 5 and state.pending_probe_k is None and state.rewind_cooldown == 2

    # Drain cooldown and trigger another probe.
    pool.update_after_group(state, 7, 5, True, [0.5, 0.5])
    pool.update_after_group(state, 8, 5, True, [0.5, 0.5])
    assert state.rewind_cooldown == 0
    pool.update_after_group(state, 9, 5, True, [0.8, 0.8])
    assert pool.sample_rollout_k(state, rng) == (2, False)

    # Probe succeeds (mean >= 0.25 and variance > 0) -> commits rewind to k*=2.
    pool.update_after_group(state, 10, 2, False, [0.0, 0.5])
    assert state.k_star == 2 and state.pending_probe_k is None and state.rewind_cooldown == 0


def test_probe_rewind_advances_after_two_consecutive_low_groups():
    pool = StaircaseTaskPool()
    state = make_state(2)
    pool.update_after_group(state, 1, 2, True, [0.25, 0.25])
    assert state.k_star == 2 and state.consecutive_low == 1
    pool.update_after_group(state, 2, 2, True, [0.2, 0.2])
    assert state.k_star == 5 and state.consecutive_low == 0


def test_in_band_group_clears_streaks_and_records_population_variance():
    pool = StaircaseTaskPool(StaircaseConfig(ablation_local_mix_75_25=True))
    state = make_state(2)
    pool.update_after_group(state, 1, 2, True, [1.0])
    pool.update_after_group(state, 2, 2, True, [0.0, 1.0])
    assert (state.consecutive_high, state.consecutive_low) == (0, 0)
    assert state.history[-1]["var"] == 0.25
    pool.update_after_group(state, 3, 2, True, [1.0])
    assert state.k_star == 2


@pytest.mark.parametrize("option", ["ablation_fixed_k", "ablation_random_k"])
def test_fixed_and_random_ablations_freeze_staircase(option):
    pool = StaircaseTaskPool(StaircaseConfig(**{option: True}))
    state = make_state(5)
    for step, reward in enumerate((0.0, 0.0, 1.0, 1.0)):
        pool.update_after_group(state, step, 5, True, [reward])
    assert state.k_star == 5
    assert (state.consecutive_high, state.consecutive_low) == (0, 0)
    assert len(state.history) == 4


def test_random_k_at_zero_can_use_every_legal_start():
    pool = StaircaseTaskPool(StaircaseConfig(ablation_random_k=True))
    state = make_state(0)
    rng = Random(0)
    assert {pool.sample_rollout_k(state, rng) for _ in range(100)} == {
        (0, True), (2, True), (5, True), (6, True),
    }


def test_single_step_and_no_mix_ablations():
    pool = StaircaseTaskPool(StaircaseConfig(ablation_local_mix_75_25=True,
                                            ablation_single_step_staircase=True,
                                            ablation_no_local_mix=True))
    state = make_state(5)
    assert pool.sample_rollout_k(state, Random(0)) == (5, True)
    pool.update_after_group(state, 1, 5, True, [1.0])
    assert state.k_star == 2
