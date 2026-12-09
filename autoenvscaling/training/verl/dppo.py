"""Rewind's unclipped binary-TV DPPO objective for veRL."""

import torch
from verl.trainer.ppo.core_algos import agg_loss, register_policy_loss


@register_policy_loss("rewind_dppo_tv")
def policy_loss(old_log_prob, log_prob, advantages, response_mask, loss_agg_mode="token-mean",
                config=None, rollout_is_weights=None):
    if rollout_is_weights is not None:
        raise ValueError("Rewind DPPO expects synchronous on-policy rollouts")
    delta = log_prob - old_log_prob
    ratio = torch.nan_to_num(delta.float(), nan=0.0, posinf=20.0, neginf=-20.0).clamp(-20, 20).exp()
    with torch.no_grad():
        divergence = (log_prob.clamp(-30, 0).exp() - old_log_prob.clamp(-30, 0).exp()).abs()
        moving_away = ((ratio > 1) & (advantages > 0)) | ((ratio < 1) & (advantages < 0))
        blocked = (divergence > config.clip_ratio) & moving_away
    loss = agg_loss(-ratio * advantages * (~blocked), response_mask, loss_agg_mode,
                    **config.global_batch_info)
    return loss, {"actor/pg_clipfrac": (blocked * response_mask).sum() / response_mask.sum().clamp_min(1)}
