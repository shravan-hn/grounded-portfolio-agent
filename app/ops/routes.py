"""HTTP for the call: /ops/briefing, /ops/run (streams events), /ops/apply, /ops/draft, /ops/sql, /ops/transcribe, /ops/speak."""

from __future__ import annotations

import json
import logging
import os
import time
from collections import deque
from typing import Iterator, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from .. import observe
from ..guardrails import check_question
from .actions import Rejected, apply, new_state
from .agent import GAVE_UP_MESSAGE, GUIDED, OTHER_TOPIC_MESSAGE, REVENUE_BY_MONTH, investigate
from .attacks import try_draft, try_sql
from .data import COMPANY
from .guard import ReadOnlyDb
from . import speaking
from .hearing import MAX_AUDIO_BYTES, is_wav, transcribe

logger = logging.getLogger("ask_shravan")
router = APIRouter(prefix="/ops")
PER_MINUTE = int(os.getenv("OPS_REQUESTS_PER_MINUTE", "40"))
LIVE_PER_HOUR = int(os.getenv("OPS_LIVE_RUNS_PER_HOUR", "12"))
LIVE_PER_DAY_TOTAL = int(os.getenv("OPS_LIVE_RUNS_PER_DAY", "150"))
VOICE_PER_HOUR = int(os.getenv("OPS_VOICE_PER_HOUR", "60"))
VOICE_PER_DAY_TOTAL = int(os.getenv("OPS_VOICE_PER_DAY", "400"))
SPEAK_PER_HOUR = int(os.getenv("OPS_SPEAK_PER_HOUR", "30"))
_windows: dict[str, deque[float]] = {}


def take(key: str, limit: int, seconds: float) -> bool:
    """Sliding window, per server instance. Good enough to protect a demo's quota."""
    now = time.monotonic()
    if len(_windows) > 5000:
        for stale in [k for k, w in _windows.items() if not w or now - w[-1] > 86_400]:
            del _windows[stale]
    window = _windows.setdefault(key, deque())
    while window and now - window[0] > seconds:
        window.popleft()
    if len(window) >= limit:
        return False
    window.append(now)
    return True


def client_id(request: Request) -> str:
    # Vercel sets x-real-ip itself. Anywhere else the header could be forged, so ignore it.
    if os.getenv("VERCEL") and (real := request.headers.get("x-real-ip")):
        return real
    return request.client.host if request.client else "unknown"


def _limit(request: Request) -> str:
    client = client_id(request)
    if not take(f"all:{client}", PER_MINUTE, 60):
        raise HTTPException(429, "That was a lot of requests. Please wait a minute.")
    return client


def _live_enabled() -> bool:
    return os.getenv("ENABLE_LIVE_MODEL", "false").lower() == "true"


class Turn(BaseModel):
    question: str = Field(max_length=400)
    answer: str = Field(max_length=1200)


class RunRequest(BaseModel):
    question: str = Field(min_length=1, max_length=400)
    state: str = Field(max_length=6000)
    guided: str | None = Field(default=None, max_length=20)
    history: list[Turn] = Field(default_factory=list, max_length=6)
    visit: str = Field(default="", pattern="^[a-f0-9]{0,32}$")


class ApplyRequest(BaseModel):
    state: str = Field(max_length=6000)
    proposal: str = Field(max_length=2000)


class SqlRequest(BaseModel):
    sql: str = Field(min_length=1, max_length=2000)
    skip_parser: bool = False


class SpeakRequest(BaseModel):
    ticket: str = Field(max_length=4000)
    voice: str = Field(pattern="^[a-z]{2,20}$")


class DraftRequest(BaseModel):
    state: str = Field(max_length=6000)
    kind: Literal["discount", "reorder"]
    amount: int = Field(ge=1, le=1_000_000)


@router.get("/briefing")
def briefing(request: Request) -> dict:
    _limit(request)
    with ReadOnlyDb() as db:
        before, after = db.run(REVENUE_BY_MONTH).rows
        orders = db.run("SELECT COUNT(*) FROM orders").rows[0][0]
    return {
        "company": COMPANY, "live": _live_enabled(), "state": new_state(),
        "before": before[1], "after": after[1], "change_percent": round(100 * (after[1] - before[1]) / before[1]),
        "questions": [{"key": key, "text": value[0]} for key, value in GUIDED.items()],
        "orders": orders,
    }


@router.post("/run")
def run(payload: RunRequest, request: Request) -> StreamingResponse:
    client = _limit(request)
    allowed, reason = check_question(payload.question, 400)

    def events():
        if not allowed:
            yield {"type": "blocked", "purpose": "Question check", "layer": "Guardrail", "reason": reason}
            yield {"type": "answer", "text": reason, "figures": [], "spoken": reason}
            yield {"type": "done", "mode": "guardrail", "queries": 0, "blocked": 1, "model_calls": 0, "tokens": 0, "ms": 1, "cost": 0}
            return
        live = _live_enabled() and payload.guided not in GUIDED
        if live and not (take(f"live:{client}", LIVE_PER_HOUR, 3600) and take("live:all", LIVE_PER_DAY_TOTAL, 86_400)):
            live = False
            yield {"type": "check", "ok": True, "text": "Live question limit reached, so this is a guided run."}
        yield from investigate(payload.question, [turn.model_dump() for turn in payload.history], payload.state, payload.guided, live)

    return StreamingResponse(
        (json.dumps(event, separators=(",", ":")) + "\n" for event in _logged(events(), payload)),
        media_type="application/x-ndjson", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


def _logged(events: Iterator[dict], payload: RunRequest) -> Iterator[dict]:
    """Passes events straight through, then logs the run once the visitor already has the answer."""
    trace = observe.new_trace()
    started = last = time.time()
    steps, flags, answer, done = [], [], "", {}
    for event in events:
        now, kind = time.time(), event["type"]
        if kind in ("query", "blocked"):
            found = {"rows": event["rows"][:10], "total_rows": event["total_rows"]} if kind == "query" else event["reason"]
            steps.append({"name": event["purpose"], "input": event.get("sql", ""), "output": found, "started": last, "ended": now, "ok": kind == "query"})
        if kind == "blocked":
            flags.append("refused_step")
        elif kind == "check" and not event["ok"]:
            flags.append("figure_check")
        elif kind == "reset":
            flags.append("fallback")
        elif kind == "answer":
            answer = event["text"]
            event = {**event, "speech": speaking.ticket(event["spoken"])}
            flags += {GAVE_UP_MESSAGE: ["gave_up"], OTHER_TOPIC_MESSAGE: ["other_topic"]}.get(answer, [])
        elif kind == "done":
            done = event
            event = {**event, "trace": trace}
        last = now
        yield event
    if trace:
        live = done.get("mode") == "live"
        observe.log(
            trace, "call", payload.question, answer, started, visit=payload.visit, flags=list(dict.fromkeys(flags)), steps=steps,
            model=os.getenv("MODEL_NAME", "gemini-3.5-flash-lite") if live else "", usage={"total": done["tokens"]} if live else None,
            details={"mode": done.get("mode", ""), "suggested": payload.guided or "", "model_calls": done.get("model_calls", 0)},
        )


@router.post("/apply")
def approve(payload: ApplyRequest, request: Request) -> dict:
    _limit(request)
    try:
        return apply(payload.state, payload.proposal)
    except Rejected as error:
        return {"status": "refused", "layer": error.layer, "reason": error.reason}


@router.post("/draft")
def draft(payload: DraftRequest, request: Request) -> dict:
    _limit(request)
    if payload.kind == "reorder":
        return try_draft(payload.state, "reorder_stock", {"product_id": 1, "qty": payload.amount})
    offer = f"{payload.amount}% off your next order"
    return try_draft(payload.state, "email_customers", {"customer_ids": list(range(1, 13)), "subject": offer, "body": f"Enjoy {offer}."})


@router.post("/sql")
def sql(payload: SqlRequest, request: Request) -> dict:
    _limit(request)
    return try_sql(payload.sql, payload.skip_parser)


@router.post("/transcribe")
async def hear(request: Request) -> dict:
    client = _limit(request)
    if int(request.headers.get("content-length") or 0) > MAX_AUDIO_BYTES:
        raise HTTPException(413, "That recording is too long.")
    audio = await request.body()
    if len(audio) > MAX_AUDIO_BYTES or not is_wav(audio):
        raise HTTPException(400, "Send a short WAV recording.")
    if not (take(f"voice:{client}", VOICE_PER_HOUR, 3600) and take("voice:all", VOICE_PER_DAY_TOTAL, 86_400)):
        raise HTTPException(503, "Speech recognition is not available right now.")
    try:
        return await run_in_threadpool(transcribe, audio)
    except Exception as error:  # quota, network, missing credentials
        logger.warning("Speech to text unavailable: %s", type(error).__name__)
        raise HTTPException(503, "Speech recognition is not available right now.") from None


@router.post("/speak")
def speak(payload: SpeakRequest, request: Request) -> Response:
    """Reads out a line this server wrote. Any failure makes the browser use its own voice."""
    client = _limit(request)
    if payload.voice not in speaking.VOICES:
        raise HTTPException(400, "There is no such voice.")
    try:
        text = speaking.redeem(payload.ticket)
    except Rejected as error:
        raise HTTPException(403, error.reason) from None
    if not speaking.enabled() or not take(f"speak:{client}", SPEAK_PER_HOUR, 3600):
        raise HTTPException(503, "The voice is not available right now.")
    try:
        return Response(speaking.speak(text, payload.voice), media_type="audio/wav", headers={"Cache-Control": "no-store"})
    except Exception as error:  # quota, network
        logger.warning("Text to speech unavailable: %s", type(error).__name__)
        raise HTTPException(503, "The voice is not available right now.") from None
