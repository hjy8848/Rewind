"""Isolated rollout workers: one fresh AppWorld per rollout, killed and replaced on timeout or crash."""

import asyncio
import multiprocessing
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from time import monotonic
from uuid import uuid4

from .solver import EpisodeConfig, run_episode


@dataclass
class RolloutSpec:
    task_id: str
    statement: int
    source_sha256: str
    state_sha256: str
    k: int
    root: str
    url: str
    model: str
    sample: int = 0
    seed: int = 0
    api_timeout: int = 30
    return_token_ids: bool = False
    experiment: str = field(default_factory=lambda: f"rewind-rollout/{uuid4().hex}")
    episode: EpisodeConfig = field(default_factory=EpisodeConfig)


def execute_spec(spec: RolloutSpec, *, episode_runner=run_episode) -> dict:
    """Run one rollout in this process. The official executor and verifier decide success."""
    os.environ["APPWORLD_ROOT"] = spec.root
    from autoenvscaling.rewind_pddl.solver.client import Client

    from .oracle import replay_for_solver
    from .world import evaluation, open_world

    async def go():
        async with Client(spec.url, spec.model, concurrency=1, return_token_ids=spec.return_token_ids) as client:
            with open_world(spec.task_id, experiment=f"{spec.experiment}/{spec.task_id}-k{spec.k}-s{spec.sample}",
                            seed=spec.seed, timeout=spec.api_timeout) as world:
                replay_for_solver(world, statement=spec.statement, source_hash=spec.source_sha256,
                                  state_hash=spec.state_sha256)
                return await episode_runner(client, world, spec.episode, evaluate=evaluation)

    return asyncio.run(go())


def _child(spec, conn):
    try:
        conn.send({"status": "ok", "result": execute_spec(spec)})
    except BaseException as exc:  # noqa: BLE001 - classify everything, the parent decides
        name = type(exc).__name__
        kind = {"InferenceError": "infra_inference", "OracleError": "infra_replay"}.get(name, "infra_worker")
        conn.send({"status": kind, "error": f"{name}: {str(exc)[:500]}"})
    finally:
        conn.close()


def run_one(spec: RolloutSpec, *, wall_timeout: float, target=_child) -> dict:
    """Run a rollout in a spawned process and always return a record, replacing the worker on failure."""
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=target, args=(spec, sender), daemon=True)
    started = monotonic()
    process.start()
    sender.close()
    try:
        if receiver.poll(wall_timeout):
            message = receiver.recv()
        else:
            message = {"status": "timeout", "error": f"no result within {wall_timeout:.0f}s"}
    except EOFError:
        process.join(5)
        message = {"status": "infra_worker", "error": f"worker exited with code {process.exitcode}"}
    finally:
        receiver.close()
        if process.is_alive():
            process.kill()
        process.join(10)
    head = {key: value for key, value in asdict(spec).items() if key != "episode"}
    return {**head, "status": message["status"], "error": message.get("error"),
            "elapsed_s": round(monotonic() - started, 3), **(message.get("result") or {})}


def run_many(specs: list[RolloutSpec], *, workers: int, wall_timeout: float, target=_child):
    """Yield records as rollouts finish, with at most `workers` live AppWorld processes."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_one, spec, wall_timeout=wall_timeout, target=target) for spec in specs]
        for future in as_completed(futures):
            yield future.result()
