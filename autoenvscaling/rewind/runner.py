"""Adapt Harbor trials to a selected REWIND start state."""

import asyncio
from dataclasses import replace
from pathlib import Path

from autoenvscaling.rewind.agents.prefix_pi import encode_script
from autoenvscaling.rewind.schemas import ParsedTask
from autoenvscaling.validation.harbor_runner import AgentSpec, HarborRunner, TrialRunner


def split_scripts(task: ParsedTask, k: int) -> tuple[str, str]:
    if not 0 < k < task.n_steps:
        raise ValueError("a split must leave at least one step on each side")
    return tuple(encode_script(task.preamble, "".join(step.script for step in steps))
                 for steps in (task.steps[:k], task.steps[k:]))


def offline_harbor(jobs: Path, concurrency: int) -> HarborRunner:
    return HarborRunner(
        jobs, env_type="singularity", max_retries=0, max_concurrent=concurrency,
        environment_import_path="autoenvscaling.sandbox.offline_singularity:OfflineSingularity",
        environment_kwargs={"singularity_no_mount": "home,tmp,bind-paths,cwd,hostfs"},
    )


class RewindRunner:
    def __init__(self, runner: TrialRunner, *, offline=False, prefix_b64="", timeout=120,
                 strict=False):
        self.runner = runner
        self.offline = offline
        self.prefix = prefix_b64
        self.timeout = timeout
        self.strict = strict

    async def run(self, task_dir: Path, agent: AgentSpec, **kwargs):
        if self.offline or self.prefix or agent.kwargs.get("neutral_prompt"):
            variant = "PrefixPi" if self.offline else "NetworkPrefixPi"
            agent = replace(agent, import_path=f"autoenvscaling.rewind.agents.prefix_pi:{variant}",
                            kwargs={**agent.kwargs, "prefix_b64": self.prefix,
                                    "prefix_timeout_sec": self.timeout,
                                    "strict_anti_cheat_check": self.strict})
        return await self.runner.run(task_dir, agent, **kwargs)


class BoundedRunner:
    """Share a job limit across tasks and probes using single-worker Harbor jobs."""

    def __init__(self, runner: TrialRunner, concurrency: int):
        if concurrency < 1:
            raise ValueError("concurrency must be positive")
        self.runner = runner
        self.gate = asyncio.Semaphore(concurrency)

    async def run(self, task_dir, agent, **kwargs):
        async with self.gate:
            return await self.runner.run(task_dir, agent, **kwargs)


class DockerPublicNetworkRunner:
    """Force public_network=True for Harbor Docker, which rejects no-network/allowlist."""

    def __init__(self, runner: TrialRunner):
        self.runner = runner

    async def run(self, task_dir, agent, **kwargs):
        kwargs["public_network"] = True
        kwargs["allowed_hosts"] = ()
        return await self.runner.run(task_dir, agent, **kwargs)
