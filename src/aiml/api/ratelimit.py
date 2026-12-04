"""Per-key token bucket.

Each key has a bucket of `burst` tokens refilled at `rate` tokens/second; a request spends one token.
It allows short bursts but caps the sustained rate.

* TokenBucket: in-process. Memory is bounded (LRU of keys) so a flood of random keys can't exhaust RAM.
  With N replicas the effective limit is N x rate, so it's right for one process or as a fallback.
* RedisTokenBucket: one bucket per key shared by every replica. The refill-and-spend step is a single Lua
  script, so it is atomic across replicas, and it uses the Redis server's clock, so replica clock skew
  doesn't matter. Idle buckets expire on their own. If Redis is unreachable it falls back to the
  in-process bucket: limits get looser (per replica) but are never dropped, and requests never fail
  just because the limiter's store is down.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any, Protocol

log = logging.getLogger(__name__)


class RateLimiter(Protocol):
    def allow(self, key: str) -> tuple[bool, float]: ...


class TokenBucket:
    def __init__(self, rate_per_s: float, burst: int, clock: Callable[[], float] = time.monotonic,
                 max_keys: int = 10_000):
        if rate_per_s <= 0 or burst < 1:
            raise ValueError("rate must be > 0 and burst >= 1")
        self.rate, self.burst, self.clock, self.max_keys = rate_per_s, float(burst), clock, max_keys
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()  # key -> (tokens, last_ts)
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, float]:
        """Return (allowed, retry_after_seconds)."""
        now = self.clock()
        with self._lock:
            tokens, last = self._buckets.pop(key, (self.burst, now))
            tokens = min(self.burst, tokens + (now - last) * self.rate)
            if tokens >= 1.0:
                self._buckets[key] = (tokens - 1.0, now)
                allowed, retry_after = True, 0.0
            else:
                self._buckets[key] = (tokens, now)
                allowed, retry_after = False, (1.0 - tokens) / self.rate
            while len(self._buckets) > self.max_keys:
                self._buckets.popitem(last=False)  # evict least recently used key
            return allowed, retry_after


_REDIS_BUCKET_LUA = """
local rate = tonumber(ARGV[1])
local burst = tonumber(ARGV[2])
local now
if ARGV[3] ~= '' then
  now = tonumber(ARGV[3])
else
  local t = redis.call('TIME')
  now = tonumber(t[1]) + tonumber(t[2]) / 1000000
end
local state = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local tokens = tonumber(state[1])
local ts = tonumber(state[2])
if tokens == nil or ts == nil then
  tokens = burst
  ts = now
end
tokens = math.min(burst, tokens + math.max(0, now - ts) * rate)
local allowed = 0
local retry = 0
if tokens >= 1 then
  tokens = tokens - 1
  allowed = 1
else
  retry = (1 - tokens) / rate
end
redis.call('HSET', KEYS[1], 'tokens', string.format('%.17g', tokens), 'ts', string.format('%.17g', now))
redis.call('EXPIRE', KEYS[1], math.ceil(burst / rate) + 1)
return {allowed, string.format('%.17g', retry)}
"""


class RedisTokenBucket:
    """Token bucket shared across replicas through Redis (see the module docstring)."""

    def __init__(self, client: Any, name: str, rate_per_s: float, burst: int,
                 clock: Callable[[], float] | None = None, fallback: RateLimiter | None = None,
                 prefix: str = "aiml:rl", warn_every_s: float = 30.0):
        if rate_per_s <= 0 or burst < 1:
            raise ValueError("rate must be > 0 and burst >= 1")
        from redis.exceptions import RedisError

        self._errors: tuple[type[BaseException], ...] = (RedisError, OSError)
        self.rate, self.burst, self.clock = rate_per_s, burst, clock  # clock=None: use the Redis server clock
        self.prefix = f"{prefix}:{name}"
        self.fallback = fallback or TokenBucket(rate_per_s, burst)
        self._script = client.register_script(_REDIS_BUCKET_LUA)
        self._warn_every_s, self._last_warn = warn_every_s, float("-inf")

    def allow(self, key: str) -> tuple[bool, float]:
        now = "" if self.clock is None else repr(float(self.clock()))
        try:
            allowed, retry = self._script(keys=[f"{self.prefix}:{key}"], args=[self.rate, self.burst, now])
            return bool(int(allowed)), float(retry)
        except self._errors as e:
            t = time.monotonic()
            if t - self._last_warn >= self._warn_every_s:  # don't flood the logs while Redis is down
                self._last_warn = t
                log.warning("rate limiter store unavailable; using per-process limits",
                            extra={"error_type": type(e).__name__})
            return self.fallback.allow(key)
