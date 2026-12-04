"""Online velocity features, computed by the server from each account's own history.

Why: velocity features (transactions in the last hour / day, amount vs the account's usual amount, time
since the previous transaction) are the strongest fraud signals in this model. If the CLIENT sends them,
a fraudster's client sends "0 transactions in the last hour" and walks past the model. So the server keeps
each account's recent history and computes them itself, with exactly the training definitions in
`features.add_point_in_time_features` (tested against it):

    prior     = this account's transactions with timestamp STRICTLY earlier than this one
    count_w   = prior transactions in [t - w, t)             for w = 1 h, 24 h
    ratio     = amount / mean(prior amounts), or 1.0 with no history
    since     = t - latest prior timestamp, or None with no history

Memory stays bounded per account: transactions inside a retention window (25 h > the 24 h feature window)
are kept individually; older ones are folded into a running (count, sum, latest timestamp) aggregate,
which is all the "all-history mean" needs. Exact for transactions that arrive in time order; one that
arrives more than the retention window late is scored against the aggregate as if it came last.

Recording is idempotent on transaction_id within the window, so a client retry doesn't count twice.
Account ids are hashed before they are used as keys, so raw identifiers never sit in the store.

* InMemoryFeatureStore: one process (tests, single-replica demo). LRU-bounded number of accounts.
* RedisFeatureStore: shared by every replica; each compute-and-record is one atomic Lua script.
"""
from __future__ import annotations

import bisect
import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

HOUR_S, DAY_S = 3600.0, 86400.0
RETENTION_S = 25 * HOUR_S


@dataclass(frozen=True)
class Velocity:
    txn_count_1h: int
    txn_count_24h: int
    amt_ratio_to_prior_mean: float
    secs_since_prev: float | None
    n_prior_txn: int


@dataclass(frozen=True)
class TxnEvent:
    account_id: str
    transaction_id: str
    ts: datetime
    amt: float


def to_epoch(ts: datetime) -> float:
    """Naive timestamps are read as UTC, matching how training treats the dataset's naive times."""
    return (ts if ts.tzinfo else ts.replace(tzinfo=UTC)).timestamp()


def account_key(account_id: str) -> str:
    return hashlib.sha256(account_id.encode("utf-8")).hexdigest()[:32]


def _velocity(n_prior: int, c1h: int, c24h: int, prior_sum: float, prev_ts: float | None, ts: float,
              amt: float) -> Velocity:
    ratio = amt / (prior_sum / n_prior) if n_prior > 0 and prior_sum > 0 else 1.0
    since = ts - prev_ts if prev_ts is not None else None
    return Velocity(c1h, c24h, float(ratio), since, n_prior)


class FeatureStoreUnavailable(RuntimeError):
    """The shared store can't be reached. Callers must not score without history: an empty history makes
    a busy account look quiet, which is exactly the signal a fraudster wants to hide."""


class FeatureStore(Protocol):
    def compute_and_record(self, event: TxnEvent) -> Velocity: ...
    def ping(self) -> bool: ...


def compute_batch(store: FeatureStore, events: list[TxnEvent]) -> list[Velocity]:
    """Process a batch in timestamp order (so each transaction sees the earlier ones in the same batch,
    as in training) and return the results in the caller's order."""
    order = sorted(range(len(events)), key=lambda i: (to_epoch(events[i].ts), i))
    out: list[Velocity | None] = [None] * len(events)
    for i in order:
        out[i] = store.compute_and_record(events[i])
    return out  # type: ignore[return-value]


@dataclass
class _Account:
    ts: list[float] = field(default_factory=list)      # recent events, sorted by timestamp
    amt: list[float] = field(default_factory=list)
    ids: list[str] = field(default_factory=list)
    old_count: int = 0                                 # events folded out of the window
    old_sum: float = 0.0
    old_last: float | None = None


class InMemoryFeatureStore:
    def __init__(self, retention_s: float = RETENTION_S, max_accounts: int = 100_000):
        self.retention_s, self.max_accounts = retention_s, max_accounts
        self._accounts: OrderedDict[str, _Account] = OrderedDict()
        self._lock = threading.Lock()

    def compute_and_record(self, event: TxnEvent) -> Velocity:
        ts, amt = to_epoch(event.ts), float(event.amt)
        key = account_key(event.account_id)
        with self._lock:
            acc = self._accounts.pop(key, None) or _Account()
            self._accounts[key] = acc  # most recently used goes last
            while len(self._accounts) > self.max_accounts:
                self._accounts.popitem(last=False)
            self._compact(acc, max(ts, acc.ts[-1] if acc.ts else ts))
            n_prev = bisect.bisect_left(acc.ts, ts)  # strictly earlier
            c1h = n_prev - bisect.bisect_left(acc.ts, ts - HOUR_S)
            c24h = n_prev - bisect.bisect_left(acc.ts, ts - DAY_S)
            prior_sum = acc.old_sum + sum(acc.amt[:n_prev])
            prev_ts = acc.ts[n_prev - 1] if n_prev else acc.old_last
            v = _velocity(acc.old_count + n_prev, c1h, c24h, prior_sum, prev_ts, ts, amt)
            if event.transaction_id not in acc.ids:  # idempotent on retries
                pos = bisect.bisect_right(acc.ts, ts)
                acc.ts.insert(pos, ts)
                acc.amt.insert(pos, amt)
                acc.ids.insert(pos, event.transaction_id)
            return v

    def ping(self) -> bool:
        return True

    def _compact(self, acc: _Account, newest: float) -> None:
        cut = bisect.bisect_left(acc.ts, newest - self.retention_s)
        if cut:
            acc.old_count += cut
            acc.old_sum += sum(acc.amt[:cut])
            acc.old_last = max(acc.old_last or float("-inf"), acc.ts[cut - 1])
            del acc.ts[:cut], acc.amt[:cut], acc.ids[:cut]


_REDIS_FEATURES_LUA = """
local ev, amts, agg = KEYS[1], KEYS[2], KEYS[3]
local ts = tonumber(ARGV[1])
local amt = ARGV[2]
local id = ARGV[3]
local retention = tonumber(ARGV[4])
local ttl = tonumber(ARGV[5])

-- 1. fold events that left the retention window into the aggregate
local newest = redis.call('ZREVRANGE', ev, 0, 0, 'WITHSCORES')
local max_ts = ts
if #newest > 0 and tonumber(newest[2]) > max_ts then max_ts = tonumber(newest[2]) end
local old = redis.call('ZRANGEBYSCORE', ev, '-inf', '(' .. string.format('%.17g', max_ts - retention), 'WITHSCORES')
local cnt = tonumber(redis.call('HGET', agg, 'cnt') or '0')
local sum = tonumber(redis.call('HGET', agg, 'sum') or '0')
local last = tonumber(redis.call('HGET', agg, 'last') or '')
if #old > 0 then
  for i = 1, #old, 2 do
    local ots = tonumber(old[i + 1])
    sum = sum + tonumber(redis.call('HGET', amts, old[i]))
    cnt = cnt + 1
    if last == nil or ots > last then last = ots end
    redis.call('HDEL', amts, old[i])
    redis.call('ZREM', ev, old[i])
  end
  redis.call('HSET', agg, 'cnt', cnt, 'sum', string.format('%.17g', sum), 'last', string.format('%.17g', last))
end

-- 2. features from strictly earlier events
local prev = redis.call('ZRANGEBYSCORE', ev, '-inf', '(' .. ARGV[1], 'WITHSCORES')
local c1h, c24h = 0, 0
local prev_ts = last
for i = 1, #prev, 2 do
  local pts = tonumber(prev[i + 1])
  sum = sum + tonumber(redis.call('HGET', amts, prev[i]))
  if pts >= ts - 3600 then c1h = c1h + 1 end
  if pts >= ts - 86400 then c24h = c24h + 1 end
  prev_ts = pts
end
local n_prior = cnt + #prev / 2

-- 3. record this transaction (idempotent on its id)
if redis.call('HEXISTS', amts, id) == 0 then
  redis.call('ZADD', ev, ARGV[1], id)
  redis.call('HSET', amts, id, amt)
end
for _, k in ipairs(KEYS) do redis.call('EXPIRE', k, ttl) end
local prev_str = ''
if prev_ts ~= nil then prev_str = string.format('%.17g', prev_ts) end
return {n_prior, c1h, c24h, string.format('%.17g', sum), prev_str}
"""


class RedisFeatureStore:
    """Shared across replicas. Keys use a {hash tag} per account so all three live on one cluster slot."""

    def __init__(self, client: Any, prefix: str = "aiml:fx", retention_s: float = RETENTION_S,
                 ttl_s: int = 400 * 86400):
        from redis.exceptions import RedisError

        self._errors: tuple[type[BaseException], ...] = (RedisError, OSError)
        self.client = client
        self.prefix, self.retention_s, self.ttl_s = prefix, retention_s, ttl_s
        self._script = client.register_script(_REDIS_FEATURES_LUA)

    def compute_and_record(self, event: TxnEvent) -> Velocity:
        ts = to_epoch(event.ts)
        k = f"{self.prefix}:{{{account_key(event.account_id)}}}"
        try:
            n_prior, c1h, c24h, prior_sum, prev = self._script(
                keys=[f"{k}:ev", f"{k}:amt", f"{k}:agg"],
                args=[repr(ts), repr(float(event.amt)), event.transaction_id, self.retention_s, self.ttl_s])
        except self._errors as e:
            raise FeatureStoreUnavailable(type(e).__name__) from e
        prev_ts = float(prev) if prev not in (b"", "") else None
        return _velocity(int(n_prior), int(c1h), int(c24h), float(prior_sum), prev_ts, ts, float(event.amt))

    def ping(self) -> bool:
        try:
            return bool(self.client.ping())
        except self._errors:
            return False
