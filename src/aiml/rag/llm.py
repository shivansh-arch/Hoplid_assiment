"""LLM clients behind one Protocol.

OpenAICompatibleClient talks to any /v1/chat/completions server: local Ollama by default (free, offline,
reproducible), or a hosted model by changing base_url + API key via environment variables.
FakeLLM makes tests deterministic, including timeouts and malicious outputs.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from typing import Protocol

import httpx


class LLMError(RuntimeError):
    pass


class LLMTimeout(LLMError):
    pass


class LLMClient(Protocol):
    name: str

    def complete(self, system: str, user: str, timeout_s: float) -> str: ...


class OpenAICompatibleClient:
    def __init__(self, base_url: str, model: str, api_key: str | None = None, max_tokens: int = 400):
        self.name = model
        self.model = model
        self.max_tokens = max_tokens
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        # One pooled client per process: keep-alive connections instead of a TLS handshake per request.
        self._client = httpx.Client(base_url=base_url.rstrip("/"), headers=headers,
                                    limits=httpx.Limits(max_connections=32, max_keepalive_connections=8))

    def complete(self, system: str, user: str, timeout_s: float) -> str:
        body = {"model": self.model, "temperature": 0, "max_tokens": self.max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        try:
            r = self._client.post("/chat/completions", json=body, timeout=timeout_s)
        except httpx.TimeoutException as e:
            raise LLMTimeout(str(e)) from e
        except httpx.HTTPError as e:
            raise LLMError(str(e)) from e
        if r.status_code >= 400:
            raise LLMError(f"LLM HTTP {r.status_code}")
        try:
            return r.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, ValueError) as e:
            raise LLMError("malformed LLM response") from e


class FakeLLM:
    """Test double. `reply` may be a string or a function(system, user) -> str."""

    name = "fake"

    def __init__(self, reply: str | Callable[[str, str], str] = "INSUFFICIENT_EVIDENCE", delay_s: float = 0.0,
                 fail: bool = False):
        self.reply, self.delay_s, self.fail = reply, delay_s, fail
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str, timeout_s: float) -> str:
        self.calls.append((system, user))
        if self.fail:
            raise LLMError("fake failure")
        if self.delay_s > timeout_s:
            time.sleep(timeout_s)
            raise LLMTimeout("fake timeout")
        time.sleep(self.delay_s)
        return self.reply(system, user) if callable(self.reply) else self.reply
