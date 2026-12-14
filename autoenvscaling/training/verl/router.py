"""Expose the worker's veRL rollout replicas through one OpenAI-compatible URL."""

import asyncio
from contextlib import contextmanager
from threading import Thread

from autoenvscaling.sandbox.model_proxy import ModelProxy


@contextmanager
def rollout_router(addresses: list[str], model: str, host: str, port: int | None, *,
                   disable_thinking: bool = False, max_turns: int | None = None):
    if len(addresses) == 1 and port is None and not disable_thinking and max_turns is None:
        yield f"http://{addresses[0]}"
        return

    # Chat completions carry their full conversation, so any replica at this policy can serve them.
    upstream, *replicas = (f"http://{address}/v1" for address in addresses)
    extra_body = {"chat_template_kwargs": {"enable_thinking": False}} if disable_thinking else None
    proxy = ModelProxy(upstream, None, model=model, replicas=tuple(replicas),
                       request_timeout=1200, trust_env=False,
                       extra_body=extra_body, max_assistant_turns=max_turns)
    loop = asyncio.new_event_loop()
    thread = Thread(target=loop.run_forever, name="rewind-rollout-router")
    thread.start()
    try:
        bound_port = asyncio.run_coroutine_threadsafe(proxy.start_tcp(host, port or 0), loop).result()
        yield f"http://{host}:{bound_port}"
    finally:
        try:
            asyncio.run_coroutine_threadsafe(proxy.close(), loop).result()
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join()
            loop.close()
