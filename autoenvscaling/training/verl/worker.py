"""Drive veRL 0.9.1's FSDP2 actor from Rewind's scored, synchronous batches."""

import json
from math import isfinite
from pathlib import Path
from time import monotonic
from urllib.request import urlopen

from autoenvscaling.training.batch_bridge import (
    confirm_training_update,
    update_receipt_path,
    wait_for_batch,
    write_ready,
)
from autoenvscaling.training.verl.bridge import POLL_SECONDS
from autoenvscaling.training.verl.router import rollout_router
from autoenvscaling.trajectories.export import write_jsonl_atomic

_ASSISTANT = "<|im_start|>assistant\n"
_END = "<|im_end|>"


def encode_row(tokenizer, row, max_tokens, *, disable_thinking: bool = False):
    messages = row["messages"]
    if sampled := (row.get("metadata") or {}).get("appworld_rollout_tokens"):
        prompt = sampled["prompt"]
        response = sampled["response"]
        expected = tokenizer.apply_chat_template(
            messages[:-1], tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=True,
        )
        if disable_thinking or prompt != expected:
            raise ValueError("AppWorld rollout prompt token IDs differ from the Qwen training template")
        if not response or len(prompt) + len(response) > max_tokens:
            raise ValueError("AppWorld sampled reply does not fit the veRL context limit")
        return prompt, response, [1] * len(response)
    if disable_thinking:
        try:
            rendered = tokenizer.apply_chat_template(
                messages, tools=row.get("tools"), tokenize=False, enable_thinking=False
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(messages, tools=row.get("tools"), tokenize=False)
    else:
        rendered = tokenizer.apply_chat_template(messages, tools=row.get("tools"), tokenize=False)
    spans = []
    cursor = 0
    while (header := rendered.find(_ASSISTANT, cursor)) != -1:
        start = header + len(_ASSISTANT)
        end = rendered.index(_END, start) + len(_END)
        spans.append((start, end))
        cursor = end
    if not spans or len(spans) != sum(message["role"] == "assistant" for message in messages):
        raise ValueError("Rewind's veRL worker requires a Qwen ChatML template with one block per assistant turn")
    if row.get("loss_last_turn_only"):
        # One sample per turn: earlier turns are context as the model saw them (Qwen templates
        # drop their reasoning), and only the newest reply is a generated response.
        spans = spans[-1:]
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    if len(ids) > max_tokens:
        return None
    offsets = encoded["offset_mapping"]
    split = next(i for i, (_, end) in enumerate(offsets) if end > spans[0][0])
    response_mask = [
        int(any(end > left and start < right for left, right in spans))
        for start, end in offsets[split:]
    ]
    return ids[:split], ids[split:], response_mask


def training_batch(tokenizer, rows, *, max_tokens, ranks, disable_thinking: bool = False):
    """Return the veRL tensor fields, plus real groups with a policy gradient."""
    per_episode = {}
    for row in rows:
        if (row.get("metadata") or {}).get("appworld_rollout_tokens"):
            episode = row["trajectory_id"]
            per_episode[episode] = per_episode.get(episode, 0) + 1
    if per_episode and sum(per_episode.values()) != len(rows):
        raise ValueError("AppWorld's per-episode loss weighting requires sampled IDs on every row")
    samples = []
    group_ids = {}
    for row in rows:
        encoded = encode_row(tokenizer, row, max_tokens, disable_thinking=disable_thinking)
        if encoded is not None:
            prompt, response, mask = encoded
            advantage = row["advantage"]
            if per_episode:
                # veRL averages token means across rows. Give each episode the same total weight.
                advantage *= len(rows) / (len(per_episode) * per_episode[row["trajectory_id"]])
            samples.append((prompt, response, mask, advantage))
            if row["advantage"] != 0 and any(mask):
                group_ids[row["group_id"]] = None
    if not group_ids:
        raise ValueError("no trainable Rewind groups fit the veRL worker's context limit")
    pad = (-len(samples)) % ranks
    # Duplicate real input tokens for collective alignment and give those rows zero loss.
    prompt, response, mask, _ = samples[0]
    samples.extend([(prompt, response, [0] * len(mask), 0.0)] * pad)
    prompt_width = max(len(prompt) for prompt, _, _, _ in samples)
    response_width = max(len(response) for _, response, _, _ in samples)
    fields = {key: [] for key in ("prompts", "responses", "input_ids", "attention_mask",
                                  "position_ids", "response_mask", "advantages", "returns")}
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raise ValueError("veRL bridge requires a tokenizer pad token")
    for prompt, response, mask, advantage in samples:
        left, right = prompt_width - len(prompt), response_width - len(response)
        prompts = [pad_id] * left + prompt
        responses = response + [pad_id] * right
        attention = [0] * left + [1] * (len(prompt) + len(response)) + [0] * right
        mask = mask + [0] * right
        adv = [advantage * keep for keep in mask]
        for key, value in zip(fields, (prompts, responses, prompts + responses, attention,
                                      [0] * left + list(range(len(prompt) + len(response))) + [0] * right,
                                      mask, adv, adv), strict=True):
            fields[key].append(value)
    return fields, list(group_ids)


def run_updates(trainer, control_dir: Path, *, model, max_tokens, ranks, token_budget=None,
                router_host="127.0.0.1", router_port=None, save_freq: int = 1,
                disable_thinking: bool = False, max_turns: int | None = None):
    trainer.global_steps = 0
    trainer._load_checkpoint()
    trainer.checkpoint_manager.update_weights(trainer.global_steps)
    if trainer.global_steps:
        # Recover an update interrupted after its checkpoint and before weight publication.
        confirm_training_update(control_dir, trainer.global_steps - 1)
    addresses = [replica.server_address for replica in trainer.llm_server_manager.get_replicas()]
    if model is None:
        with urlopen(f"http://{addresses[0]}/v1/models", timeout=10) as response:
            [available] = json.load(response)["data"]
        model = available["id"]
    with rollout_router(addresses, model, router_host, router_port,
                        disable_thinking=disable_thinking, max_turns=max_turns) as router_url:
        print(f"Rewind rollout URL {router_url} serves {len(addresses)} veRL replicas", flush=True)
        _update_loop(trainer, control_dir, router_url, model, max_tokens, ranks, token_budget,
                     save_freq=save_freq, disable_thinking=disable_thinking)


def _update_loop(trainer, control_dir, router_url, model, max_tokens, ranks, token_budget, *,
                 save_freq: int = 1, disable_thinking: bool = False):
    import torch
    from verl import DataProto
    from verl.utils.metric import reduce_metrics

    for index in range(trainer.global_steps, trainer.total_training_steps):
        write_ready(control_dir, index, router_url, model=model)
        rows = wait_for_batch(control_dir, index, poll_s=POLL_SECONDS)
        if rows is None:
            return
        step = rows[0]["solver_step"]
        if step != index + 1 or any(row["role"] != "solver" for row in rows):
            raise ValueError(f"veRL expected solver step {index + 1}, got {step}")
        started = monotonic()
        fields, group_ids = training_batch(
            trainer.tokenizer, rows, max_tokens=max_tokens, ranks=ranks,
            disable_thinking=disable_thinking,
        )
        lengths = [sum(mask) for mask in fields["attention_mask"]]
        tokens = sum(lengths)
        if token_budget is not None and tokens > token_budget:
            raise ValueError(f"Rewind solver step {step} uses {tokens} tokens, exceeding "
                             f"--token-budget={token_budget}")
        temperature = float(getattr(getattr(getattr(getattr(trainer, "config", None), "actor_rollout_ref", None), "rollout", None), "temperature", 1.0))
        batch = DataProto.from_dict(tensors={
            key: torch.tensor(values, dtype=torch.float32 if key in {"advantages", "returns"} else torch.long)
            for key, values in fields.items()
        }, meta_info={"global_token_num": lengths, "temperature": temperature})
        trainer.checkpoint_manager.sleep_replicas()
        log_prob_started = monotonic()
        old_log_prob, _ = trainer._compute_old_log_prob(batch)
        batch = batch.union(old_log_prob)
        use_kl_loss = bool(getattr(getattr(getattr(getattr(trainer, "config", None), "actor_rollout_ref", None), "actor", None), "use_kl_loss", False))
        if use_kl_loss:
            ref_log_prob = trainer._compute_ref_log_prob(batch)
            batch = batch.union(ref_log_prob)
        trainer.config.actor_rollout_ref.actor.ppo_mini_batch_size = len(fields["prompts"])
        actor_started = monotonic()
        result = trainer._update_actor(batch)
        metrics = reduce_metrics(result.meta_info["metrics"])
        if not isfinite(metrics["actor/grad_norm"]):
            raise RuntimeError(f"veRL skipped Rewind update {step} with a non-finite gradient norm")
        trainer.global_steps = step
        pending = update_receipt_path(control_dir, index).with_suffix(".pending")
        write_jsonl_atomic(pending, [{"update_index": index, "step": step, "group_ids": group_ids}])
        save_started = monotonic()
        if save_freq > 0 and (step % save_freq == 0 or step == trainer.total_training_steps):
            trainer._save_checkpoint()
        publish_started = monotonic()
        trainer.checkpoint_manager.update_weights(step)
        confirm_training_update(control_dir, index)
        publish_s = monotonic() - publish_started
        log_prob_s = actor_started - log_prob_started
        actor_s = save_started - actor_started
        checkpoint_s = publish_started - save_started
        prepare_s = log_prob_started - started
        print(f"Rewind step {step}: rows={len(rows)} tokens={tokens} "
              f"prepare_s={prepare_s:.2f} "
              f"log_prob_s={log_prob_s:.2f} "
              f"actor_s={actor_s:.2f} "
              f"checkpoint_s={checkpoint_s:.2f} "
              f"publish_s={publish_s:.2f}", flush=True)
        _log_swanlab(step, rows=rows, tokens=tokens, metrics=metrics, timings={
            "time/prepare_s": prepare_s, "time/log_prob_s": log_prob_s,
            "time/actor_s": actor_s, "time/checkpoint_s": checkpoint_s, "time/publish_s": publish_s,
        })


_SWANLAB_READY = False


def _log_swanlab(step: int, *, rows: list[dict], tokens: int, metrics: dict, timings: dict) -> None:
    global _SWANLAB_READY
    import os
    project = os.environ.get("REWIND_SWANLAB_PROJECT")
    if not project:
        return
    try:
        import swanlab
        if not _SWANLAB_READY:
            swanlab.init(project=project, experiment_name=os.environ.get("REWIND_SWANLAB_EXP_NAME"))
            _SWANLAB_READY = True
        rewards = [float(r["reward"]) for r in rows if "reward" in r and r["reward"] is not None]
        payload = {
            "train/rows": len(rows),
            "train/tokens": tokens,
            "train/groups": len({r.get("group_id") for r in rows}),
            **timings,
        }
        if rewards:
            payload["train/reward_mean"] = sum(rewards) / len(rewards)
        for k, v in metrics.items():
            if isinstance(v, (int, float)) and isfinite(v):
                payload[k] = float(v)
        swanlab.log(payload, step=step)
    except Exception as exc:  # noqa: BLE001 - never crash training on telemetry error
        print(f"SwanLab log warning at step {step}: {exc}", flush=True)
