"""Totals for the public "How I check it" panel, read from Langfuse.

Only counts and averages leave this module, never what anyone asked. Langfuse's free plan allows 100 metric
reads a day, so results are kept here and at Vercel's edge.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timedelta, timezone

from . import observe

logger = logging.getLogger("ask_shravan")
DAYS = 30  # how long the free plan keeps data
KEEP_SECONDS = 60 * 60
RETRY_SECONDS = 5 * 60
ENOUGH_ANSWERS = 20  # below this, totals and a median say little, so the panel leaves them out
ENOUGH_RATINGS = 10
_saved: tuple[float, dict] | None = None
_lock = threading.Lock()


def _query(view: str, metrics: list[tuple[str, str]], filters: list[tuple[str, object, str]]) -> dict:
    now = datetime.now(timezone.utc)
    stamp = "%Y-%m-%dT%H:%M:%SZ"
    query = {
        "view": view, "metrics": [{"measure": measure, "aggregation": how} for measure, how in metrics],
        "filters": [{"column": column, "operator": "any of" if isinstance(value, list) else "=", "value": value, "type": kind} for column, value, kind in filters],
        "fromTimestamp": (now - timedelta(days=DAYS)).strftime(stamp), "toTimestamp": now.strftime(stamp),
    }
    response = observe.client().get("/api/public/v2/metrics", params={"query": json.dumps(query)}, timeout=6)
    response.raise_for_status()
    rows = response.json()["data"]
    return rows[0] if rows else {}


def _number(row: dict, measure: str, how: str) -> float:
    return float(row.get(f"{how}_{measure}") or 0)


def _read() -> dict:
    public = ("environment", "production", "string")
    answers = _query("observations", [("count", "count"), ("latency", "p50")], [public, ("isRootObservation", True, "boolean"), ("name", list(observe.ANSWERS), "stringOptions")])
    checks = _query("observations", [("count", "count")], [public, ("type", "TOOL", "string")])
    ratings = _query("scores-boolean", [("count", "count"), ("value", "avg")], [public, ("name", observe.FEEDBACK, "string")])
    count, rated = int(_number(answers, "count", "count")), int(_number(ratings, "count", "count"))
    return {
        "available": count >= ENOUGH_ANSWERS, "days": DAYS, "answers": count, "queries": int(_number(checks, "count", "count")), "ratings": rated,
        "medianMs": round(_number(answers, "latency", "p50")),
        "ratedRight": round(100 * _number(ratings, "value", "avg")) if rated >= ENOUGH_RATINGS else None,
    }


def totals() -> dict:
    global _saved
    if not observe.enabled():
        return {"available": False}
    with _lock:
        if _saved and time.monotonic() < _saved[0]:
            return _saved[1]
        try:
            _saved = (time.monotonic() + KEEP_SECONDS, _read())
        except Exception as error:  # the panel then shows only the test results
            logger.warning("Langfuse metrics unavailable: %s", type(error).__name__)
            _saved = (time.monotonic() + RETRY_SECONDS, _saved[1] if _saved else {"available": False})
        return _saved[1]
