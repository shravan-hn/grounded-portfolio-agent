"""Logs each question and answer to Langfuse (open source), so wrong answers can be found and fixed.

Off unless LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set. No IP address, name or audio is sent, and
contact details and keys are removed from the text first. A logging fault never affects the visitor's answer.

Plain OTLP over HTTP is used instead of the Langfuse SDK: the SDK would also pick up Google ADK's own
OpenTelemetry spans, which hold full prompts.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
import uuid
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger("ask_shravan")
ANSWERS = ("chat", "call")  # traces that answer a question; the others are voice, attack, approval and refused
# Changes when the facts or the instructions do, so an old answer can be told from a new one.
CONTENT_VERSION = hashlib.sha256(b"".join(
    (Path(__file__).parent / name).read_bytes().replace(b"\r", b"") for name in ("agent.py", "knowledge.py", "ops/agent.py")
)).hexdigest()[:10]
TIMEOUT_SECONDS = 1.5
PAUSE_SECONDS = 60  # after a failure, so an outage does not slow every answer
FEEDBACK = "user-feedback"

_PRIVATE: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[email]"),
    (re.compile(r"\b(?:sk|pk|gsk|xai|ghp|AIza)[-_]?[A-Za-z0-9_-]{16,}"), "[key]"),
    (re.compile(r"(?<![\w.,-])\+?\d(?:[ ()-]?\d){8,14}(?![\w,]|\.\d)"), "[phone]"),
)
_client: httpx.Client | None = None
_client_lock = threading.Lock()
_paused_until = 0.0


def enabled() -> bool:
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def new_trace() -> str:
    """An id for one question, or "" when logging is off."""
    return uuid.uuid4().hex if enabled() else ""


# What happened while answering, in order. A route sets a fresh list; the code it calls adds to it.
_steps: ContextVar[list[dict[str, Any]] | None] = ContextVar("steps", default=None)


def start_steps() -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    _steps.set(steps)
    return steps


def step(name: str, started: float, *, input: Any = "", output: Any = "", ok: bool = True, kind: str = "span",
         model: str = "", usage: dict[str, int] | None = None) -> dict[str, Any]:
    """kind: span, tool, retriever or generation. `started` is time.time()."""
    made = {"name": name, "input": input, "output": output, "started": started, "ended": time.time(), "ok": ok,
            "kind": kind, "model": model, "usage": usage}
    steps = _steps.get()
    if steps is not None:
        steps.append(made)
    return made


def usage_of(metadata: Any) -> dict[str, int]:
    """Gemini's own token counts. Thinking is billed as output."""
    read = lambda name: getattr(metadata, name, 0) or 0
    return {"input": read("prompt_token_count"), "output": read("candidates_token_count") + read("thoughts_token_count")}


def redact(value: Any) -> Any:
    if isinstance(value, str):
        for pattern, label in _PRIVATE:
            value = pattern.sub(label, value)
        return value
    if isinstance(value, dict):
        return {key: redact(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(item) for item in value]
    return value


def client() -> httpx.Client:
    global _client
    with _client_lock:
        if _client is None:
            _client = httpx.Client(
                base_url=os.getenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com").rstrip("/"),
                auth=(os.environ["LANGFUSE_PUBLIC_KEY"], os.environ["LANGFUSE_SECRET_KEY"]),
                headers={"x-langfuse-ingestion-version": "4"}, timeout=TIMEOUT_SECONDS,
            )
        return _client


def _send(path: str, body: Any) -> bool:
    global _paused_until
    if not enabled() or time.monotonic() < _paused_until:
        return False
    try:
        client().post(path, json=body).raise_for_status()
        return True
    except Exception as error:  # never let logging break an answer
        _paused_until = time.monotonic() + PAUSE_SECONDS
        logger.warning("Langfuse unavailable: %s", type(error).__name__)
        return False


def _attribute(key: str, value: Any) -> dict:
    if isinstance(value, list):
        return {"key": key, "value": {"arrayValue": {"values": [{"stringValue": str(item)} for item in value]}}}
    return {"key": key, "value": {"stringValue": value if isinstance(value, str) else json.dumps(value, default=str)}}


def _span(trace_id: str, span_id: str, parent: str, name: str, started: float, ended: float, attributes: dict) -> dict:
    return {
        "traceId": trace_id, "spanId": span_id, **({"parentSpanId": parent} if parent else {}), "name": name, "kind": 1,
        "startTimeUnixNano": str(int(started * 1e9)), "endTimeUnixNano": str(int(ended * 1e9)),
        "attributes": [_attribute(key, value) for key, value in attributes.items() if value not in (None, "", [], {})],
    }


def log(trace_id: str, name: str, question: str, answer: str, started: float, *, visit: str = "",
        flags: list[str] | None = None, ended: float | None = None, details: dict[str, Any] | None = None,
        steps: list[dict[str, Any]] | None = None) -> bool:
    """One question and answer. `started` is time.time(). steps come from step(). Model names and
    token counts sit on the steps, one per model call, so nothing is counted twice."""
    if not trace_id:
        return False
    shared = {
        "langfuse.trace.name": name, "session.id": visit, "langfuse.trace.tags": [name, *(flags or [])],
        "langfuse.environment": os.getenv("VERCEL_ENV", "development"),
        "langfuse.release": os.getenv("VERCEL_DEPLOYMENT_ID", ""), "langfuse.version": CONTENT_VERSION,
    }
    root = uuid.uuid4().hex[:16]
    attributes = {
        **shared, "langfuse.observation.type": "span",
        "langfuse.observation.input": redact(question), "langfuse.observation.output": redact(answer),
        "langfuse.observation.metadata.flags": ", ".join(flags or []),
        **{f"langfuse.observation.metadata.{key}": redact(value) for key, value in (details or {}).items()},
    }
    spans = [_span(trace_id, root, "", name, started, ended or time.time(), attributes)]
    for step in steps or []:
        spans.append(_span(trace_id, uuid.uuid4().hex[:16], root, str(step["name"]), step["started"], step["ended"], {
            **shared, "langfuse.observation.type": step.get("kind", "tool"),
            "langfuse.observation.model.name": step.get("model"), "langfuse.observation.usage_details": step.get("usage"),
            "langfuse.observation.level": "DEFAULT" if step["ok"] else "WARNING",
            "langfuse.observation.input": redact(step["input"]), "langfuse.observation.output": redact(step["output"]),
        }))
    return _send("/api/public/otel/v1/traces", {"resourceSpans": [{
        "resource": {"attributes": [_attribute("service.name", "ask-shravan")]},
        "scopeSpans": [{"scope": {"name": "ask-shravan"}, "spans": spans}],
    }]})


def note(name: str, question: str, answer: str, started: float, ended: float, **more: Any) -> None:
    """One trace with no visitor rating: a voice request, an attack, an approval or a refusal."""
    log(new_trace(), name, question, answer, started, ended=ended, **more)


def rate(trace_id: str, helpful: bool, comment: str = "") -> bool:
    """A visitor's rating. The fixed id means that changing a rating replaces it."""
    return _send("/api/public/scores", [{
        "id": f"{trace_id}-{FEEDBACK}", "traceId": trace_id, "name": FEEDBACK, "value": int(helpful), "dataType": "BOOLEAN",
        "environment": os.getenv("VERCEL_ENV", "development"),
        **({"comment": redact(comment)} if comment else {}),
    }])
