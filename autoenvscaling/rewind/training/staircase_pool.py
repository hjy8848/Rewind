"""Choose a start and update the staircase from the primary rollout groups."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random

from autoenvscaling.rewind.schemas import StaircaseState


@dataclass(frozen=True)
class StaircaseConfig:
    mastered_anchor_weight: float = 0.15
    ablation_fixed_k: bool = False
    ablation_single_step_staircase: bool = False
    ablation_no_local_mix: bool = False
    ablation_random_k: bool = False


class StaircaseTaskPool:
    def __init__(self, cfg: StaircaseConfig | None = None):
        self.cfg = cfg if cfg is not None else StaircaseConfig()

    @staticmethod
    def prev_startable(state: StaircaseState, k: int) -> int:
        return max((start for start in state.startable_k if start < k), default=0)

    @staticmethod
    def next_startable(state: StaircaseState, k: int) -> int | None:
        return min((start for start in state.startable_k if start > k), default=None)

    def sample_rollout_k(self, state: StaircaseState, rng: Random) -> tuple[int, bool]:
        if self.cfg.ablation_random_k:
            return rng.choice(state.startable_k), True
        if state.k_star == 0 or self.cfg.ablation_no_local_mix or rng.random() < 0.75:
            return state.k_star, True
        return self.prev_startable(state, state.k_star), False

    def update_after_group(self, state: StaircaseState, global_step: int, k_used: int,
                           is_primary_k: bool, group_rewards: list[float]) -> None:
        if not group_rewards:
            raise ValueError("a staircase group needs at least one scored rollout")
        mean = sum(group_rewards) / len(group_rewards)
        variance = sum((reward - mean) ** 2 for reward in group_rewards) / len(group_rewards)
        state.history.append({"global_step": global_step, "k_used": k_used,
                              "is_primary_k": is_primary_k, "mean": mean, "var": variance})
        if self.cfg.ablation_fixed_k or self.cfg.ablation_random_k or not is_primary_k:
            return

        threshold = 1 if self.cfg.ablation_single_step_staircase else 2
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
