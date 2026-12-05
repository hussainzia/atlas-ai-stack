"""Token-bucket rate limiting and monthly budgets, backed by Redis or memory."""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

TOKEN_BUCKET_LUA = """
local key   = KEYS[1]
local rate  = tonumber(ARGV[1])
local burst = tonumber(ARGV[2])
local now   = tonumber(ARGV[3])
local cost  = tonumber(ARGV[4])
local state = redis.call('HMGET', key, 'tokens', 'ts')
local tokens = tonumber(state[1]) or burst
local ts     = tonumber(state[2]) or now
tokens = math.min(burst, tokens + math.max(0, now - ts) * rate)
local allowed, retry = 0, 0
if tokens >= cost then
  tokens = tokens - cost
  allowed = 1
else
  retry = (cost - tokens) / rate
end
redis.call('HSET', key, 'tokens', tokens, 'ts', now)
redis.call('EXPIRE', key, math.ceil(burst / rate) * 2 + 60)
return {allowed, tostring(tokens), tostring(retry)}
"""


@dataclass
class LimitDecision:
    allowed: bool
    remaining: float
    retry_after: float


def month_key(now: datetime | None = None) -> str:
    return (now or datetime.now(timezone.utc)).strftime("%Y-%m")


class MemoryStore:
    """Single-process store. Fine for dev and tests; use Redis with >1 replica."""

    def __init__(self, clock: Callable[[], float] = time.time):
        self.clock = clock
        self._buckets: dict[str, tuple[float, float]] = {}
        self._spend: dict[str, float] = {}
        self._lock = asyncio.Lock()

    async def take(self, key: str, rate_per_sec: float, burst: int, cost: float = 1.0) -> LimitDecision:
        async with self._lock:
            now = self.clock()
            tokens, ts = self._buckets.get(key, (float(burst), now))
            tokens = min(burst, tokens + max(0.0, now - ts) * rate_per_sec)
            if tokens >= cost:
                tokens -= cost
                self._buckets[key] = (tokens, now)
                return LimitDecision(True, tokens, 0.0)
            self._buckets[key] = (tokens, now)
            return LimitDecision(False, tokens, (cost - tokens) / rate_per_sec)

    async def add_spend(self, key: str, amount: float) -> float:
        async with self._lock:
            self._spend[key] = self._spend.get(key, 0.0) + amount
            return self._spend[key]

    async def get_spend(self, key: str) -> float:
        return self._spend.get(key, 0.0)

    async def ping(self) -> bool:
        return True


class RedisStore:
    def __init__(self, client, clock: Callable[[], float] = time.time):
        self.redis = client
        self.clock = clock
        self._script = client.register_script(TOKEN_BUCKET_LUA)

    @classmethod
    def from_url(cls, url: str) -> "RedisStore":
        import redis.asyncio as aioredis

        return cls(aioredis.from_url(url, decode_responses=True))

    async def take(self, key: str, rate_per_sec: float, burst: int, cost: float = 1.0) -> LimitDecision:
        allowed, remaining, retry = await self._script(keys=[key], args=[rate_per_sec, burst, self.clock(), cost])
        return LimitDecision(bool(int(allowed)), float(remaining), float(retry))

    async def add_spend(self, key: str, amount: float) -> float:
        value = float(await self.redis.incrbyfloat(key, amount))
        await self.redis.expire(key, 60 * 60 * 24 * 40)
        return value

    async def get_spend(self, key: str) -> float:
        value = await self.redis.get(key)
        return float(value) if value else 0.0

    async def ping(self) -> bool:
        try:
            return bool(await self.redis.ping())
        except Exception:
            return False


class Limits:
    def __init__(self, store: MemoryStore | RedisStore):
        self.store = store

    async def check_rate(self, team: str, requests_per_minute: float, burst: int) -> LimitDecision:
        return await self.store.take(f"atlas:rl:{team}", requests_per_minute / 60.0, burst)

    async def spent(self, team: str) -> float:
        return await self.store.get_spend(f"atlas:spend:{team}:{month_key()}")

    async def record_spend(self, team: str, usd: float) -> float:
        if usd <= 0:
            return await self.spent(team)
        return await self.store.add_spend(f"atlas:spend:{team}:{month_key()}", usd)


def retry_after_header(seconds: float) -> str:
    return str(max(1, math.ceil(seconds)))
