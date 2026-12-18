"""Resumable rollout collection and conversion of groups to veRL training samples."""

import asyncio
import json
from dataclasses import asdict
from statistics import fmean
from time import time

from autoenvscaling.rewind.runtime import append_jsonl
from autoenvscaling.rewind.schemas import BudgetEvent
from autoenvscaling.rewind.training.bottleneck import discard_partial_line
from autoenvscaling.rewind_pddl.runtime import Rollouts as ResumableRollouts
from autoenvscaling.trajectories.export import RLGroup, RLSample

from .oracle import InvalidTask
from .solver import ToolTrajectory, run_episode

# The veRL worker's metadata key for "use exactly these sampled token IDs, weight episodes equally".
# It was added for AppWorld but is not specific to it; reusing it leaves the worker untouched.
TOKEN_KEY = "appworld_rollout_tokens"


class Rollouts(ResumableRollouts):
    """`draw` comes from the PDDL runner; one episode and its resume cache are defined here.

    Rows hold every prompt's token IDs, so only their file offsets are kept in memory.
    """

    def __init__(self, path, ledger, *, concurrency: int = 256):
        self.path, self.ledger = path, ledger
        self._gate = asyncio.Semaphore(concurrency)
        discard_partial_line(path)
        self._offsets = {}
        if path.exists():
            with path.open("rb") as stream:
                offset = 0
                for line in stream:
                    self._offsets[json.loads(line)["key"]] = offset
                    offset += len(line)

    def _saved(self, key):
        with self.path.open("rb") as stream:
            stream.seek(self._offsets[key])
            return ToolTrajectory(**json.loads(stream.readline())["trajectory"])

    async def one(self, task, k, client, cfg, *, phase, seed, symbol_seed, scope):
        key = f"{scope}:{task.task_id}:{k}:{seed}:{cfg.max_tokens_per_turn}"
        if key in self._offsets:
            return self._saved(key)
        async with self._gate:
            with self.ledger.measure(phase):
                try:
                    result = await run_episode(task, k, client, cfg, seed)
                except InvalidTask as exc:
                    print(f"[rollout] {exc}", flush=True)
                    result = ToolTrajectory(f"{task.task_id}@k{k}@{seed}", task.task_id, client.model,
                                            None, k, outcome="environment_error")
        self.ledger.record(BudgetEvent(
            timestamp=time(), exp_name=self.ledger.exp_name, phase=phase, rollouts=1,
            api_prompt_tokens=sum(t["prompt_tokens"] for t in result.turns),
            api_completion_tokens=sum(t["completion_tokens"] for t in result.turns),
            api_cost_usd=sum(t["cost_usd"] for t in result.turns),
        ))
        if result.reward is not None:  # an endpoint failure is retried after a restart
            offset = self.path.stat().st_size if self.path.exists() else 0
            append_jsonl(self.path, {"key": key, "scope": scope, "trajectory": asdict(result)}, fsync=True)
            self._offsets[key] = offset
        return result


def sampled_replies(trial: ToolTrajectory):
    """(message index, turn) for every generated reply."""
    replies = [i for i in range(trial.prompt_messages, len(trial.messages))
               if trial.messages[i]["role"] == "assistant"]
    return zip(replies, trial.turns, strict=True)


def _rl_reward(trial: ToolTrajectory) -> float:
    return trial.train_reward if trial.train_reward is not None else trial.reward


def make_group(task_id, k, step, trials) -> RLGroup | None:
    """One row per generated reply with the episode's advantage; loss on that reply only.

    Uses `train_reward` (continuous, with stop & efficiency shaping) when present, while
    leaving `trial.reward` strictly binary for REWIND calibration/staircase/bottleneck.
    """
    scored = [trial for trial in trials if trial.reward is not None]
    if any(trial.task_id != task_id or trial.k != k for trial in scored):
        raise ValueError("One group must contain one task and one starting point")
    rewards = [_rl_reward(trial) for trial in scored]
    if len(set(rewards)) < 2:
        return None
    baseline = fmean(rewards)
    samples = []
    for trial, r in zip(scored, rewards, strict=True):
        for index, turn in sampled_replies(trial):
            prompt, response = turn["prompt_token_ids"], turn["response_token_ids"]
            if prompt is None or response is None:
                raise RuntimeError("The rollout endpoint did not return sampled token IDs; "
                                   "without them the reference prefix could not be masked")
            if not response:
                continue
            samples.append(RLSample(
                trial.trajectory_id, r, r - baseline, trial.messages[:index + 1],
                metadata={TOKEN_KEY: {"prompt": prompt, "response": response}, "k": k},
            ))
    return RLGroup(f"{task_id}@k{k}@s{step}", "solver", rewards, samples) if samples else None
