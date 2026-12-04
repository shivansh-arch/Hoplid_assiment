"""Back-pressure + deadlines for CPU-bound work called from async code.

Why this exists (Q21): `async def` only helps while waiting on I/O. Embedding, reranking and model
inference are CPU work; run inside the event loop they freeze EVERY request in the process. So we:
  1. run the work in a worker thread (asyncio.to_thread) - the event loop keeps serving;
  2. cap in-flight work with a semaphore - beyond capacity, requests wait briefly then get 503 (load
     shedding) instead of piling up until everything times out;
  3. enforce a deadline - the CLIENT gets 504 on time. A Python thread can't be killed, so the slot is
     released only when the thread really finishes; otherwise timed-out work would keep running while
     new work is admitted, and the process would overload exactly when it is already slow.
"""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any, TypeVar

from aiml.api.errors import AppError

T = TypeVar("T")


class BoundedExecutor:
    def __init__(self, max_concurrency: int, queue_wait_s: float):
        self._sem = asyncio.Semaphore(max_concurrency)
        self.max_concurrency, self.queue_wait_s = max_concurrency, queue_wait_s
        self._in_flight = 0  # tracked here rather than read from the semaphore's private state

    @property
    def in_flight(self) -> int:
        return self._in_flight

    def _done(self, _task: asyncio.Future) -> None:
        self._in_flight -= 1
        self._sem.release()

    async def run(self, fn: Callable[..., T], *args: Any, timeout_s: float) -> T:
        try:
            await asyncio.wait_for(self._sem.acquire(), timeout=self.queue_wait_s)
        except TimeoutError:
            raise AppError("OVERLOADED", 503, "Server busy, retry shortly", retryable=True,
                           headers={"Retry-After": "1"}) from None
        self._in_flight += 1
        task = asyncio.ensure_future(asyncio.to_thread(fn, *args))
        task.add_done_callback(self._done)  # release when the work REALLY ends
        try:
            return await asyncio.wait_for(asyncio.shield(task), timeout=timeout_s)
        except TimeoutError:
            raise AppError("TIMEOUT", 504, "Request exceeded its deadline", retryable=True) from None
