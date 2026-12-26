"""Is Gemini really answering right now? The site shows "live" only when this says so.

Real answers and failures are the best evidence, so both are recorded. With nothing recent to go on,
a free token-count request checks that the key and service work. That does not use the answer quota.
Kept in memory per server instance; the browser also reacts to what each of its own answers reports.
"""

from __future__ import annotations

import os
import time

BUSY_SECONDS = 60
DAILY_LIMIT_SECONDS = 60 * 60
FRESH_SECONDS = 300
_state = {"ok_at": float("-inf"), "busy_until": float("-inf")}


def enabled() -> bool:
    return os.getenv("ENABLE_LIVE_MODEL", "false").lower() == "true"


def worked() -> None:
    _state.update(ok_at=time.monotonic(), busy_until=float("-inf"))


def failed(error: Exception) -> None:
    hold = DAILY_LIMIT_SECONDS if "perday" in str(error).lower() else BUSY_SECONDS
    _state.update(ok_at=float("-inf"), busy_until=time.monotonic() + hold)


def _probe() -> None:
    from google import genai
    from google.genai import types

    client = genai.Client(http_options=types.HttpOptions(timeout=10_000))
    client.models.count_tokens(model=os.getenv("MODEL_NAME", "gemini-3.5-flash-lite"), contents="ping")


def is_live(probe=_probe) -> bool:
    now = time.monotonic()
    if not enabled() or now < _state["busy_until"]:
        return False
    if now - _state["ok_at"] < FRESH_SECONDS:
        return True
    try:
        probe()
    except Exception as error:
        failed(error)
        return False
    worked()
    return True
