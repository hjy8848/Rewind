"""Stream OpenAI-compatible chat completions to one configured upstream."""

from __future__ import annotations

import json
import ssl
from itertools import cycle
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from aiohttp import web


class ModelProxy:
    def __init__(self, upstream: str, key: str | None, *,
                 task_service=None, solver: tuple[str, str | None] | None = None,
                 model: str | None = None, solver_model: str | None = None,
                 replicas: tuple[str, ...] = (), request_timeout: float = 180,
                 trust_env: bool = True, extra_body: dict[str, object] | None = None,
                 max_assistant_turns: int | None = None):
        self._proposers = cycle([self._target(url, key) for url in (upstream, *replicas)])
        self._solver = self._target(*solver) if solver else None
        self._model = model
        self._solver_model = solver_model.removeprefix("openai/") if solver_model else None
        self._extra_body = dict(extra_body) if extra_body else None
        self._max_assistant_turns = max_assistant_turns
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(request_timeout, connect=15), verify=ssl.create_default_context(),
            trust_env=trust_env)
        app = web.Application(client_max_size=32 * 1024**2)
        app.router.add_post("/v1/chat/completions", self._chat)
        if task_service is not None:
            app.router.add_post("/tools/validate", task_service.validate)
            if self._solver is not None:
                app.router.add_post("/solver/v1/chat/completions", self._chat)
                app.router.add_post("/tools/solve", task_service.solve)
        self._runner = web.AppRunner(app, access_log=None, shutdown_timeout=3)

    @staticmethod
    def _target(upstream: str, key: str | None) -> tuple[str, dict[str, str]]:
        endpoint = urlsplit(upstream)
        if (endpoint.scheme not in ("http", "https") or not endpoint.hostname
                or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment):
            raise ValueError("the model upstream must be an HTTP(S) base URL")
        return upstream.rstrip("/") + "/chat/completions", (
            {"Authorization": f"Bearer {key}"} if key else {})

    async def start(self, path: Path) -> None:
        await self._runner.setup()
        await web.UnixSite(self._runner, str(path)).start()

    async def start_tcp(self, host: str, port: int) -> int:
        async def models(request):
            return web.json_response({"object": "list", "data": [{"id": self._model, "object": "model"}]})

        self._runner.app.router.add_get("/v1/models", models)
        await self._runner.setup()
        await web.TCPSite(self._runner, host, port).start()
        return self._runner.addresses[0][1]

    async def close(self) -> None:
        try:
            await self._runner.cleanup()
        finally:
            await self._client.aclose()

    async def _chat(self, request: web.Request) -> web.StreamResponse:
        solver_route = request.path.startswith("/solver/")
        target = self._solver if solver_route else next(self._proposers)
        assert target is not None
        url, headers = target
        body = await request.read()
        model = self._solver_model if solver_route else self._model
        payload = None
        if model or self._extra_body or self._max_assistant_turns is not None:
            try:
                payload = json.loads(body)
                if not isinstance(payload, dict):
                    raise ValueError("payload must be a JSON object")
                if model and payload.get("model") != model:
                    raise web.HTTPBadRequest(text="Only the configured model is available.")
            except ValueError as exc:
                raise web.HTTPBadRequest(text="Invalid completion request.") from exc
        if payload is not None and self._max_assistant_turns is not None:
            msgs = payload.get("messages")
            if isinstance(msgs, list) and sum(
                1 for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"
            ) >= self._max_assistant_turns:
                return web.json_response({
                    "id": "chatcmpl-max-turns",
                    "object": "chat.completion",
                    "model": payload.get("model") or model or "",
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "Reached maximum turn limit."},
                        "finish_reason": "stop",
                    }],
                })
        if payload is not None and self._extra_body:
            for k, v in self._extra_body.items():
                if isinstance(v, dict) and isinstance(payload.get(k), dict):
                    payload[k] = {**payload[k], **v}
                else:
                    payload[k] = v
            body = json.dumps(payload).encode("utf-8")
        try:
            response = await self._client.send(self._client.build_request(
                "POST", url, content=body,
                headers={**headers, "Content-Type": "application/json"}), stream=True)
        except httpx.RequestError as exc:
            raise web.HTTPBadGateway(text="The model upstream could not be reached.") from exc
        try:
            result = web.StreamResponse(
                status=response.status_code,
                headers={"Content-Type": response.headers.get("Content-Type", "application/json")})
            await result.prepare(request)
            async for chunk in response.aiter_bytes():
                await result.write(chunk)
            await result.write_eof()
            return result
        finally:
            await response.aclose()


LOOPBACK_RELAY = """\
import asyncio
import sys


async def pipe(reader, writer):
    while chunk := await reader.read(65536):
        writer.write(chunk)
        await writer.drain()


async def relay(reader, writer):
    upstream = None
    try:
        upstream_reader, upstream = await asyncio.open_unix_connection(sys.argv[1])
        tasks = [asyncio.create_task(pipe(reader, upstream)),
                 asyncio.create_task(pipe(upstream_reader, writer))]
        _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        writer.close()
        if upstream is not None:
            upstream.close()


async def main():
    server = await asyncio.start_server(relay, "127.0.0.1", 0)
    print(server.sockets[0].getsockname()[1], flush=True)
    async with server:
        await server.serve_forever()


asyncio.run(main())
"""
