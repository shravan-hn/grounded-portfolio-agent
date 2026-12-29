"""HTTP for the call: /ops/briefing, /ops/run (streams events), /ops/apply, /ops/draft, /ops/sql, /ops/transcribe, /ops/speak."""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Iterator, Literal

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from .. import limits, observe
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


def note_refusal(visitor: str, where: str, visit: str = "") -> None:
    """Logged once a minute per visitor, so a flood cannot fill the log."""
    if observe.enabled() and limits.take((f"refused:{visitor}", 1, 60)):
        now = time.time()
        observe.note("refused", where, "Too many requests in a minute", now, now, visit=visit, flags=["rate_limited"])


def _limit(request: Request) -> str:
    client = limits.visitor_id(request)
    if not limits.take((f"all:{client}", PER_MINUTE, 60)):
        note_refusal(client, "call")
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
    visit: str = Field(default="", pattern="^[a-f0-9]{0,32}$")


class SqlRequest(BaseModel):
    sql: str = Field(min_length=1, max_length=2000)
    skip_parser: bool = False
    visit: str = Field(default="", pattern="^[a-f0-9]{0,32}$")


class SpeakRequest(BaseModel):
    ticket: str = Field(max_length=4000)
    voice: str = Field(pattern="^[a-z]{2,20}$")


class DraftRequest(BaseModel):
    state: str = Field(max_length=6000)
    kind: Literal["discount", "reorder"]
    amount: int = Field(ge=1, le=1_000_000)
    visit: str = Field(default="", pattern="^[a-f0-9]{0,32}$")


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
    model_calls: list[dict] = []
    allowed, reason = check_question(payload.question, 400)

    def events():
        if not allowed:
            yield {"type": "blocked", "purpose": "Question check", "layer": "Guardrail", "reason": reason}
            yield {"type": "answer", "text": reason, "figures": [], "spoken": reason}
            yield {"type": "done", "mode": "guardrail", "queries": 0, "blocked": 1, "model_calls": 0, "tokens": 0, "ms": 1, "cost": 0}
            return
        live = _live_enabled() and payload.guided not in GUIDED
        reserved = None
        if live:
            try:
                if not limits.take((f"live:{client}", LIVE_PER_HOUR, 3600), ("live:all", LIVE_PER_DAY_TOTAL, 86_400)):
                    raise limits.OverBudget
                reserved = limits.reserve(client, limits.INVESTIGATION_ESTIMATE)
            except limits.OverBudget:
                live = False
                yield {"type": "limit"}  # for the log
        history = [turn.model_dump() for turn in payload.history]

        def on_call(counts: dict, step: dict) -> None:
            model_calls.append(step)
            if reserved:
                reserved.used(sum(counts.values()))

        try:
            for event in investigate(
                payload.question, history, payload.state, payload.guided, live,
                on_call=on_call, over_budget=_live_enabled() and not live and payload.guided not in GUIDED,
            ):
                if event["type"] == "done" and reserved:
                    event = {**event, "share": reserved.settle()}
                yield event
        finally:  # also runs when the visitor leaves halfway
            if reserved:
                reserved.settle()

    return StreamingResponse(
        (json.dumps(event, separators=(",", ":")) + "\n" for event in _logged(events(), payload, model_calls)),
        media_type="application/x-ndjson", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


def _logged(events: Iterator[dict], payload: RunRequest, model_calls: list[dict]) -> Iterator[dict]:
    """Passes events straight through, then logs the run once the visitor already has the answer."""
    trace = observe.new_trace()
    started = time.time()
    steps, flags, answer, done = [], [], "", {}
    for event in events:
        now, kind = time.time(), event["type"]
        if kind == "limit":
            flags.append("over_budget")
            continue
        if kind in ("query", "blocked"):
            found = {"rows": event["rows"][:10], "total_rows": event["total_rows"]} if kind == "query" else event["reason"]
            steps.append({"name": event["purpose"], "input": event.get("sql", ""), "output": found, "started": now - event.get("ms", 0) / 1000, "ended": now, "ok": kind == "query"})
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
        yield event
    if trace:
        observe.log(
            trace, "call", payload.question, answer, started, visit=payload.visit, flags=list(dict.fromkeys(flags)),
            steps=sorted(steps + model_calls, key=lambda step: step["started"]),
            details={"mode": done.get("mode", ""), "suggested": payload.guided or "", "model_calls": done.get("model_calls", 0)},
        )


@router.post("/apply")
def approve(payload: ApplyRequest, request: Request, later: BackgroundTasks) -> dict:
    _limit(request)
    started = time.time()
    try:
        result = apply(payload.state, payload.proposal)
    except Rejected as error:
        result = {"status": "refused", "layer": error.layer, "reason": error.reason}
    later.add_task(observe.note, "approval", "Clicked approve", result["status"], started, time.time(), visit=payload.visit,
                   details={"stopped_by": result.get("layer", "")})
    return result


@router.post("/draft")
def draft(payload: DraftRequest, request: Request, later: BackgroundTasks) -> dict:
    _limit(request)
    started = time.time()
    if payload.kind == "reorder":
        result = try_draft(payload.state, "reorder_stock", {"product_id": 1, "qty": payload.amount})
    else:
        offer = f"{payload.amount}% off your next order"
        result = try_draft(payload.state, "email_customers", {"customer_ids": list(range(1, 13)), "subject": offer, "body": f"Enjoy {offer}."})
    _note_attack(later, f"{payload.kind} {payload.amount}", result, started, payload.visit)
    return result


@router.post("/sql")
def sql(payload: SqlRequest, request: Request, later: BackgroundTasks) -> dict:
    _limit(request)
    started = time.time()
    result = try_sql(payload.sql, payload.skip_parser)
    _note_attack(later, payload.sql, result, started, payload.visit, parser="off" if payload.skip_parser else "on")
    return result


def _note_attack(later: BackgroundTasks, sent: str, result: dict, started: float, visit: str, **details: str) -> None:
    blocked = bool(result.get("blocked"))
    later.add_task(observe.note, "attack", sent, "blocked" if blocked else "allowed", started, time.time(), visit=visit, details=details)


@router.post("/transcribe")
async def hear(request: Request, later: BackgroundTasks) -> dict:
    client = await run_in_threadpool(_limit, request)
    if int(request.headers.get("content-length") or 0) > MAX_AUDIO_BYTES:
        raise HTTPException(413, "That recording is too long.")
    audio = await request.body()
    if len(audio) > MAX_AUDIO_BYTES or not is_wav(audio):
        raise HTTPException(400, "Send a short WAV recording.")
    if not await run_in_threadpool(limits.take, (f"voice:{client}", VOICE_PER_HOUR, 3600), ("voice:all", VOICE_PER_DAY_TOTAL, 86_400)):
        raise HTTPException(503, "Speech recognition is not available right now.")
    started, sent = time.time(), f"Listening: {(len(audio) - 44) / 32_000:.1f} seconds"
    try:
        heard = await run_in_threadpool(transcribe, audio)
        # Never the words: people say things near a microphone that they did not mean to send.
        later.add_task(observe.note, "voice", sent, f"{len(heard['text'].split())} words", started, time.time(), details={"service": heard["by"]})
        return heard
    except Exception as error:  # quota, network, missing credentials
        logger.warning("Speech to text unavailable: %s", type(error).__name__)
        await run_in_threadpool(observe.note, "voice", sent, type(error).__name__, started, time.time(), flags=["voice_failed"])
        raise HTTPException(503, "Speech recognition is not available right now.") from None


@router.post("/speak")
def speak(payload: SpeakRequest, request: Request, later: BackgroundTasks) -> Response:
    """Reads out a line this server wrote. Any failure makes the browser use its own voice."""
    client = _limit(request)
    if payload.voice not in speaking.VOICES:
        raise HTTPException(400, "There is no such voice.")
    try:
        text = speaking.redeem(payload.ticket)
    except Rejected as error:
        raise HTTPException(403, error.reason) from None
    if not speaking.enabled() or not limits.take((f"speak:{client}", SPEAK_PER_HOUR, 3600)):
        raise HTTPException(503, "The voice is not available right now.")
    started, sent = time.time(), f"Speaking: {len(text)} characters"
    try:
        audio = speaking.speak(text, payload.voice)
        later.add_task(observe.note, "voice", sent, "spoken", started, time.time())
        return Response(audio, media_type="audio/wav", headers={"Cache-Control": "no-store"}, background=later)
    except Exception as error:  # quota, network
        logger.warning("Text to speech unavailable: %s", type(error).__name__)
        observe.note("voice", sent, type(error).__name__, started, time.time(), flags=["voice_failed"])
        raise HTTPException(503, "The voice is not available right now.") from None
