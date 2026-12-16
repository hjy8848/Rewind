"""OpenAI-compatible client shared by Solver and Proposer."""

import asyncio
from dataclasses import dataclass
from os import environ

import httpx


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    reasoning: str = ""
    finish_reason: str = ""
    prompt_token_ids: list[int] | None = None
    response_token_ids: list[int] | None = None


class InferenceError(RuntimeError):
    """The endpoint failed to produce a completion."""


class Client:
    def __init__(self, url: str, model: str, *, key_env: str = "AES_SOLVER_API_KEY",
                 concurrency: int = 256, timeout: float = 1200, return_token_ids: bool = False):
        self.model = model
        self._url = url.rstrip("/") + "/chat/completions"
        self._gate = asyncio.Semaphore(concurrency)
        self._return_token_ids = return_token_ids
        self._http = httpx.AsyncClient(timeout=timeout, limits=httpx.Limits(max_connections=concurrency),
                                       headers={"Authorization": f"Bearer {environ.get(key_env, 'EMPTY')}"})

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self._http.aclose()

    async def complete(self, messages: list[dict], *, max_tokens: int, temperature: float,
                       seed: int, thinking: bool | None = None,
                       stop: tuple[str, ...] | list[str] | None = None) -> Completion:
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                "temperature": temperature, "seed": seed}
        if thinking is not None:
            body["chat_template_kwargs"] = {"enable_thinking": thinking}
        if self._return_token_ids:
            body["return_token_ids"] = True
        if stop:
            body["stop"] = list(stop)
        for attempt in range(3):
            try:
                async with self._gate:
                    response = await self._http.post(self._url, json=body)
                response.raise_for_status()
                payload = response.json()
                break
            except httpx.HTTPStatusError as error:
                if error.response.status_code < 500 or attempt == 2:
                    raise InferenceError(str(error)) from error
            except httpx.TransportError as error:
                if attempt == 2:
                    raise InferenceError(str(error)) from error
            await asyncio.sleep(2**attempt)
        choice = payload["choices"][0]
        message = choice["message"]
        text = message.get("content") or ""
        finish_reason = choice.get("finish_reason") or ""
        stop_reason = choice.get("stop_reason")
        if stop:
            if isinstance(stop_reason, str) and stop_reason in stop and not text.endswith(stop_reason):
                text = text + stop_reason
            elif "</actions>" in stop and finish_reason == "stop":
                low = text.lower()
                if "<actions>" in low and "</actions>" not in low:
                    text = text + "</actions>"
        usage = payload.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        return Completion(text, usage.get("prompt_tokens") or 0,
                          usage.get("completion_tokens") or 0, details.get("reasoning_tokens") or 0,
                          float(usage.get("cost") or payload.get("cost") or 0),
                          message.get("reasoning_content") or message.get("reasoning") or "",
                          finish_reason, payload.get("prompt_token_ids"), choice.get("token_ids"))
