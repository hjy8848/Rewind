"""Choose a start and update the staircase from the primary rollout groups."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from random import Random

from autoenvscaling.rewind.schemas import ProbeStat, StaircaseState


@dataclass(frozen=True)
class StaircaseConfig:
    mastered_anchor_weight: float = 0.15
    rewind_cooldown_groups: int = 2
    ablation_fixed_k: bool = False
    ablation_single_step_staircase: bool = False
    ablation_no_local_mix: bool = False
    ablation_local_mix_75_25: bool = False
    ablation_random_k: bool = False
    commit_perfect_probe: bool = False  # also move back after a probe that every attempt solved


class StaircaseTaskPool:
    def __init__(self, cfg: StaircaseConfig | None = None, *,
                 is_waiting: Callable[[StaircaseState], bool] | None = None):
        self.cfg = cfg if cfg is not None else StaircaseConfig()
        self.is_waiting = is_waiting

    @staticmethod
    def prev_startable(state: StaircaseState, k: int) -> int:
        return max((start for start in state.startable_k if start < k), default=0)

    @staticmethod
    def next_startable(state: StaircaseState, k: int) -> int | None:
        return min((start for start in state.startable_k if start > k), default=None)

    def sample_rollout_k(self, state: StaircaseState, rng: Random) -> tuple[int, bool]:
        if self.cfg.ablation_random_k:
            return rng.choice(state.startable_k), True
        if self.cfg.ablation_local_mix_75_25:
            if state.k_star == 0 or self.cfg.ablation_no_local_mix or rng.random() < 0.75:
                return state.k_star, True
            return self.prev_startable(state, state.k_star), False
        if self.is_waiting is not None and self.is_waiting(state):
            return state.k_star, True
        if state.pending_probe_k is not None:
            return state.pending_probe_k, False
        return state.k_star, True

    def update_after_group(self, state: StaircaseState, global_step: int, k_used: int,
                           is_primary_k: bool, group_rewards: list[float]) -> None:
        if not group_rewards:
            raise ValueError("a staircase group needs at least one scored rollout")
        mean = sum(group_rewards) / len(group_rewards)
        variance = sum((reward - mean) ** 2 for reward in group_rewards) / len(group_rewards)
        state.history.append({"global_step": global_step, "k_used": k_used,
                              "is_primary_k": is_primary_k, "mean": mean, "var": variance})
        if self.cfg.ablation_fixed_k or self.cfg.ablation_random_k:
            return

        threshold = 1 if self.cfg.ablation_single_step_staircase else 2
        if self.cfg.ablation_local_mix_75_25:
            if not is_primary_k:
                return
            if mean >= 0.75:
                state.consecutive_high += 1
                state.consecutive_low = 0
                if state.consecutive_high >= threshold:
                    if state.k_star > 0:
                        state.k_star = self.prev_startable(state, state.k_star)
                        state.consecutive_high = 0
                    else:
                        state.mastered_zero = True
                        state.sampling_weight = self.cfg.mastered_anchor_weight
            elif mean <= 0.25:
                state.consecutive_low += 1
                state.consecutive_high = 0
                if state.consecutive_low >= threshold:
                    next_k = self.next_startable(state, state.k_star)
                    if next_k is not None:
                        state.k_star = next_k
                        state.consecutive_low = 0
                        state.mastered_zero = False
                        state.sampling_weight = 1.0
            else:
                state.consecutive_high = 0
                state.consecutive_low = 0
            return

        # Default probe-rewind policy.
        if not is_primary_k:
            if state.pending_probe_k == k_used:
                if self.is_waiting is not None:
                    stat = state.probe_stats.setdefault(k_used, ProbeStat())
                    stat.groups += 1
                    stat.rollouts += len(group_rewards)
                    stat.full_successes += sum(reward >= 1.0 for reward in group_rewards)
                state.pending_probe_k = None
                if mean >= 0.25 and (variance > 0.0 or (self.cfg.commit_perfect_probe and mean >= 1.0)):
                    state.k_star = k_used
                    state.consecutive_high = 0
                    state.consecutive_low = 0
                    state.rewind_cooldown = 0
                else:
                    state.rewind_cooldown = self.cfg.rewind_cooldown_groups
                    state.consecutive_high = 0
            return

        waiting = self.is_waiting is not None and self.is_waiting(state)
        if self.is_waiting is not None and mean >= 0.75:
            state.history[-1]["full_success_rate"] = (
                sum(reward >= 1.0 for reward in group_rewards) / len(group_rewards)
            )
        in_cooldown = state.rewind_cooldown > 0
        if in_cooldown:
            state.rewind_cooldown -= 1

        if mean >= 0.75:
            state.consecutive_high += 1
            state.consecutive_low = 0
            if state.k_star > 0:
                if not in_cooldown and not waiting:
                    state.pending_probe_k = self.prev_startable(state, state.k_star)
                    state.consecutive_high = 0
            elif state.consecutive_high >= threshold:
                state.mastered_zero = True
                state.sampling_weight = self.cfg.mastered_anchor_weight
        elif mean <= 0.25:
            state.consecutive_low += 1
            state.consecutive_high = 0
            if state.consecutive_low >= threshold:
                next_k = self.next_startable(state, state.k_star)
                if next_k is not None:
                    state.k_star = next_k
                    state.consecutive_low = 0
                    state.rewind_cooldown = 0
                    state.pending_probe_k = None
                    state.mastered_zero = False
                    if not waiting:
                        state.sampling_weight = 1.0
        else:
            state.consecutive_high = 0
            state.consecutive_low = 0
