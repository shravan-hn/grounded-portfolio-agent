"""Who may use how much. Every visitor gets the same share, so one cannot drain it for the rest.

Two kinds of limit:
- take():    counts requests, for example 8 chat questions a minute.
- reserve(): counts model tokens, because one long question can cost as much as ten short ones. An estimate is
             held before the model is called and corrected afterwards with what the model reports.

Counts live in Redis when it is configured, so all server instances share them. Without Redis, or while it is
down, each instance counts for itself: weaker, but the site keeps working.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import logging
import os
import threading
import time
from contextvars import ContextVar
from typing import Any

import httpx
from dotenv import load_dotenv
from fastapi import Request

load_dotenv()
logger = logging.getLogger("ask_shravan")

VISITOR_TOKENS_PER_MINUTE = int(os.getenv("VISITOR_TOKENS_PER_MINUTE", "20000"))
VISITOR_TOKENS_PER_DAY = int(os.getenv("VISITOR_TOKENS_PER_DAY", "200000"))
ALL_TOKENS_PER_DAY = int(os.getenv("ALL_TOKENS_PER_DAY", "1500000"))
CHAT_ESTIMATE = 2_500
BUDGET_MODE = "Token budget reached"
BUDGET_MESSAGE = (
    "You have used your share of live answers for now, so other visitors get theirs. "
    "Please try again in a minute, or email Shravan your question."
)
INVESTIGATION_ESTIMATE = 8_000

REDIS_TIMEOUT_SECONDS = 1.0
REDIS_REST_SECONDS = 30  # after a failure, count in memory for this long before trying Redis again

Rule = tuple[str, int, int]  # key, limit, seconds

# All or nothing: if any limit would be passed, nothing is counted. A window starts at its first use.
_TAKE = """
for i, key in ipairs(KEYS) do
  local used = tonumber(redis.call('GET', key) or '0')
  if used + tonumber(ARGV[1]) > tonumber(ARGV[i * 2]) then return i end
end
for i, key in ipairs(KEYS) do
  if redis.call('INCRBY', key, ARGV[1]) == tonumber(ARGV[1]) then redis.call('EXPIRE', key, ARGV[i * 2 + 1]) end
  if redis.call('TTL', key) < 0 then redis.call('EXPIRE', key, ARGV[i * 2 + 1]) end
end
return 0
"""
# A window that already ended is left alone, and a count never goes below zero. Returns the new counts.
_ADJUST = """
for _, key in ipairs(KEYS) do
  if redis.call('EXISTS', key) == 1 then
    if redis.call('INCRBY', key, ARGV[1]) < 0 then redis.call('SET', key, '0', 'KEEPTTL') end
  end
end
local used = {}
for i, key in ipairs(KEYS) do used[i] = tonumber(redis.call('GET', key) or '0') end
return used
"""


class OverBudget(Exception):
    """This visitor, or everyone together, has used the live tokens for now."""


class Memory:
    def __init__(self) -> None:
        self._counts: dict[str, tuple[int, float]] = {}  # key: (used, ends at)
        self._lock = threading.Lock()

    def _used(self, key: str, now: float) -> int:
        used, ends = self._counts.get(key, (0, 0.0))
        return used if now < ends else 0

    def take(self, rules: list[Rule], amount: int) -> int:
        now = time.monotonic()
        with self._lock:
            if len(self._counts) > 5000:
                self._counts = {key: value for key, value in self._counts.items() if now < value[1]}
            for number, (key, limit, _) in enumerate(rules, 1):
                if self._used(key, now) + amount > limit:
                    return number
            for key, _, seconds in rules:
                used = self._used(key, now)
                self._counts[key] = (used + amount, self._counts[key][1] if used else now + seconds)
        return 0

    def adjust(self, keys: list[str], change: int) -> list[int]:
        now = time.monotonic()
        with self._lock:
            for key in keys:
                used, ends = self._counts.get(key, (0, 0.0))
                if now < ends:
                    self._counts[key] = (max(0, used + change), ends)
            return [self._used(key, now) for key in keys]

    def clear(self) -> None:
        with self._lock:
            self._counts.clear()


class Redis:
    """Upstash's REST interface: one HTTPS request per check, so there are no connections to keep open."""

    def __init__(self, url: str, token: str, transport: httpx.BaseTransport | None = None) -> None:
        self._url = url
        self._http = httpx.Client(headers={"Authorization": f"Bearer {token}"}, timeout=REDIS_TIMEOUT_SECONDS, transport=transport)

    def run(self, *command: str | int) -> Any:
        response = self._http.post(self._url, json=[str(part) for part in command])
        response.raise_for_status()
        return response.json()["result"]

    def _eval(self, script: str, keys: list[str], args: list[int]) -> Any:
        return self.run("EVAL", script, len(keys), *(f"ask:{key}" for key in keys), *args)

    def take(self, rules: list[Rule], amount: int) -> int:
        numbers = [amount]
        for _, limit, seconds in rules:
            numbers += [limit, seconds]
        return int(self._eval(_TAKE, [key for key, _, _ in rules], numbers))

    def adjust(self, keys: list[str], change: int) -> list[int]:
        return [int(count) for count in self._eval(_ADJUST, keys, [change])]


_memory = Memory()
_redis: Redis | None = None
_redis_lock = threading.Lock()
_redis_rests_until = float("-inf")


def shared_store() -> Redis | None:
    """Redis when it is configured and working. After a fault, call store_failed() so everyone rests from it."""
    global _redis
    # The Vercel integration sets the KV_ names; Upstash's own console gives the UPSTASH_ ones.
    url = os.getenv("UPSTASH_REDIS_REST_URL") or os.getenv("KV_REST_API_URL")
    token = os.getenv("UPSTASH_REDIS_REST_TOKEN") or os.getenv("KV_REST_API_TOKEN")
    if not (url and token) or time.monotonic() < _redis_rests_until:
        return None
    with _redis_lock:
        if _redis is None:
            _redis = Redis(url.strip(), token.strip())
        return _redis


def store_failed(error: Exception) -> None:
    global _redis_rests_until
    _redis_rests_until = time.monotonic() + REDIS_REST_SECONDS
    logger.warning("Redis unavailable, using memory: %s", type(error).__name__)


def _take(rules: list[Rule], amount: int) -> tuple[bool, Memory | Redis]:
    store = shared_store()
    if store:
        try:
            return store.take(rules, amount) == 0, store
        except Exception as error:  # network, wrong token, service limit
            store_failed(error)
    return _memory.take(rules, amount) == 0, _memory


def take(*rules: Rule) -> bool:
    """Counts one request against every rule, or against none of them if any is used up."""
    return _take(list(rules), 1)[0]


class Reservation:
    """Tokens held for one question. Call used() after each model call, and settle() once at the end."""

    def __init__(self, keys: list[str], held: int, store: Memory | Redis) -> None:
        self._keys, self._held, self._store = keys, held, store
        self.spent = 0
        self._settled = False
        self._share: dict[str, int | str] = {}

    def used(self, tokens: int | None) -> None:
        self.spent += tokens or 0

    def settle(self) -> dict[str, int | str]:
        """Corrects the count, and says how much of this visitor's share is left: {"left": 82, "window": "minute"}."""
        if self._settled:
            return self._share
        self._settled = True
        try:
            counts = self._store.adjust(self._keys, self.spent - self._held)
            self._share = _share(*counts[:2])
        except Exception as error:
            store_failed(error)
        return self._share


def _share(minute: int = 0, day: int = 0) -> dict[str, int | str]:
    """Whichever runs out first is the one worth showing."""
    left = {"minute": 1 - minute / VISITOR_TOKENS_PER_MINUTE, "day": 1 - day / VISITOR_TOKENS_PER_DAY}
    window = min(left, key=left.get)
    return {"left": max(0, min(100, int(100 * left[window]))), "window": window}


def reserve(visitor: str, estimate: int) -> Reservation:
    rules = [
        (f"tokens:minute:{visitor}", VISITOR_TOKENS_PER_MINUTE, 60),
        (f"tokens:day:{visitor}", VISITOR_TOKENS_PER_DAY, 86_400),
        ("tokens:day:all", ALL_TOKENS_PER_DAY, 86_400),
    ]
    allowed, store = _take(rules, estimate)
    if not allowed:
        raise OverBudget
    return Reservation([key for key, _, _ in rules], estimate, store)


_salt = (os.getenv("OPS_SIGNING_KEY") or os.getenv("GOOGLE_API_KEY") or "local").encode()
current_visitor: ContextVar[str] = ContextVar("current_visitor", default="unknown")
# Filled in by the model call and read by the route: {"left", "window", "used"}.
current_share: ContextVar[dict | None] = ContextVar("current_share", default=None)


def visitor_id(request: Request) -> str:
    """The same id for one visitor on every route. It is a keyed hash, so no IP address is stored."""
    address = request.client.host if request.client else "unknown"
    # Vercel sets x-real-ip itself. Anywhere else the header could be forged, so ignore it.
    if os.getenv("VERCEL") and (real := request.headers.get("x-real-ip")):
        address = real.strip()
    try:
        parsed = ipaddress.ip_address(address)
        if parsed.version == 6:  # one home or phone gets a whole /64 and can change address inside it at will
            address = str(ipaddress.ip_network(f"{address}/64", strict=False))
    except ValueError:
        pass
    return hmac.new(_salt, address.encode(), hashlib.sha256).hexdigest()[:20]


def shared() -> bool:
    return shared_store() is not None


def reset() -> None:
    """For tests."""
    _memory.clear()
