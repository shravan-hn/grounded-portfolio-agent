"""Public API for the portfolio agent with a zero-cost deterministic fallback."""

from __future__ import annotations

import asyncio
import os
import logging
import time
import uuid

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from . import limits, live_status, metrics, observe
from .act import Decision, decide
from .graph import build_graph, estimate_tokens
from .ops import speaking
from .ops.hearing import provider
from .ops.routes import note_refusal, router as ops_router
from .semantic_cache import SemanticCache


load_dotenv()
logger = logging.getLogger("ask_shravan")

APP_NAME = "ask_shravan"
LIVE_MODEL_ENABLED = os.getenv("ENABLE_LIVE_MODEL", "false").lower() == "true"
MAX_QUESTION_LENGTH = int(os.getenv("MAX_QUESTION_LENGTH", "500"))
MAX_REQUESTS_PER_MINUTE = int(os.getenv("MAX_REQUESTS_PER_MINUTE", "8"))
MODEL_TIMEOUT_SECONDS = float(os.getenv("MODEL_TIMEOUT_SECONDS", "12"))  # Gemini sometimes stalls; the host stops us at 30
INPUT_RATE = float(os.getenv("MODEL_INPUT_USD_PER_MILLION", "0"))
OUTPUT_RATE = float(os.getenv("MODEL_OUTPUT_USD_PER_MILLION", "0"))
SEMANTIC_CACHE_ENABLED = os.getenv("SEMANTIC_CACHE_ENABLED", "true").lower() == "true"
SEMANTIC_CACHE_TTL_SECONDS = int(os.getenv("SEMANTIC_CACHE_TTL_SECONDS", "3600"))
SEMANTIC_CACHE_MAX_ENTRIES = int(os.getenv("SEMANTIC_CACHE_MAX_ENTRIES", "256"))
SEMANTIC_CACHE_THRESHOLD = float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.62"))

semantic_cache = SemanticCache(
    max_entries=SEMANTIC_CACHE_MAX_ENTRIES,
    ttl_seconds=SEMANTIC_CACHE_TTL_SECONDS,
    threshold=SEMANTIC_CACHE_THRESHOLD,
)

app = FastAPI(title="Ask Shravan Agent API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(",")],
    allow_credentials=False,
    allow_methods=["POST", "GET"],
    allow_headers=["Content-Type"],
)
app.include_router(ops_router)


class ChatTurn(BaseModel):
    question: str = Field(max_length=MAX_QUESTION_LENGTH)
    answer: str = Field(max_length=1200)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)
    audience: str = Field(default="recruiter", pattern="^(recruiter|engineer|project)$")
    history: list[ChatTurn] = Field(default_factory=list, max_length=6)
    visit: str = Field(default="", pattern="^[a-f0-9]{0,32}$")  # random per page load; groups one visitor's questions in the log


class FeedbackRequest(BaseModel):
    trace: str = Field(pattern="^[a-f0-9]{32}$")
    helpful: bool
    comment: str = Field(default="", max_length=300)


class Citation(BaseModel):
    title: str
    href: str


class Telemetry(BaseModel):
    mode: str
    guardrail: str
    inputTokens: int
    contextTokens: int
    outputTokens: int
    latencyMs: int
    cost: str
    cacheStatus: str
    cacheSimilarity: float | None = None
    tokensSaved: int = 0
    trace: list[str]


class ChatResponse(BaseModel):
    answer: str
    # answered | chat (small talk) | action (opened something) | not_covered (app offers to email Shravan) | off_topic | blocked
    outcome: str = "answered"
    actions: list[dict[str, str]] = Field(default_factory=list)
    citations: list[Citation]
    telemetry: Telemetry
    spoken: str = ""  # the first sentences, for the call to read out
    speech: str = ""  # swap this at /ops/speak for audio of `spoken`
    share: dict[str, int | str] = Field(default_factory=dict)  # after a live answer: left (percent), window, used (tokens)
    trace: str = ""  # set when the answer was logged, so the visitor can rate it


async def live_adk_answer(question: str, audience: str, evidence: list[dict[str, object]], history: list[dict[str, str]]) -> str | Decision:
    """One Gemini call through ADK, with the facts the graph already retrieved in the message."""
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types

    from .agent import build_prompt, root_agent

    session_service = InMemorySessionService()
    runner = Runner(agent=root_agent, app_name=APP_NAME, session_service=session_service)
    user_id = f"public-{audience}"
    session_id = str(uuid.uuid4())
    await session_service.create_session(app_name=APP_NAME, user_id=user_id, session_id=session_id)
    message = types.Content(role="user", parts=[types.Part(text=build_prompt(question, evidence, history))])

    reserved = await run_in_threadpool(limits.reserve, limits.current_visitor.get(), limits.CHAT_ESTIMATE)
    final_text = error_name = ""
    asked, usage = time.time(), None
    calls: list[tuple[str, dict]] = []
    try:
        async with asyncio.timeout(MODEL_TIMEOUT_SECONDS):
            async for event in runner.run_async(user_id=user_id, session_id=session_id, new_message=message):
                if event.usage_metadata:
                    reserved.used(event.usage_metadata.total_token_count)
                    usage = observe.usage_of(event.usage_metadata)
                calls += [(call.name, dict(call.args or {})) for call in event.get_function_calls()]
                if event.is_final_response() and event.content and event.content.parts:
                    final_text = "".join(part.text or "" for part in event.content.parts)
    except Exception as error:
        error_name = type(error).__name__
        raise
    finally:
        observe.step(
            "Gemini", asked, kind="generation", model=root_agent.model, usage=usage, ok=not error_name,
            input={"question": question, "facts": [item["item_id"] for item in evidence], "earlier_turns": len(history)},
            output=error_name or final_text or {"tools": calls},
        )
        share = await run_in_threadpool(reserved.settle)
        if (current := limits.current_share.get()) is not None:
            current.update(share, used=reserved.spent)
    decision = decide(calls, final_text)
    if decision:
        return decision
    if not final_text:
        raise RuntimeError("ADK agent returned no final response")
    return final_text


@app.get("/live-status")
def live_state() -> dict[str, bool | str]:
    return {"live": live_status.is_live(), "speech": provider(), "logging": observe.enabled(), "sharedLimits": limits.shared()}


@app.get("/metrics")
def public_metrics(response: Response) -> dict:
    found = metrics.totals()
    keep = metrics.KEEP_SECONDS if found["available"] else metrics.RETRY_SECONDS
    response.headers["Cache-Control"] = f"public, max-age=60, s-maxage={keep}, stale-while-revalidate=86400"
    return found


@app.get("/health")
async def health() -> dict[str, object]:
    return {
        "status": "ok",
        "live_model_enabled": LIVE_MODEL_ENABLED,
        "semantic_cache_enabled": SEMANTIC_CACHE_ENABLED,
        "semantic_cache": semantic_cache.stats(),
    }


agent_graph = build_graph(
    cache=semantic_cache,
    cache_enabled=SEMANTIC_CACHE_ENABLED,
    live_enabled=LIVE_MODEL_ENABLED,
    live_answer=live_adk_answer,
)


@app.post("/v1/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request, later: BackgroundTasks) -> ChatResponse:
    visitor = limits.visitor_id(request)
    if not await run_in_threadpool(limits.take, (f"chat:{visitor}", MAX_REQUESTS_PER_MINUTE, 60)):
        await run_in_threadpool(note_refusal, visitor, "chat", payload.visit)
        raise HTTPException(429, "Portfolio agent rate limit reached. Please try again in a minute.")
    limits.current_visitor.set(visitor)
    share: dict = {}
    limits.current_share.set(share)
    steps = observe.start_steps()
    started = time.time()
    response, state = await answer_chat(payload)
    response.spoken = speaking.brief(response.answer)
    response.speech = speaking.ticket(response.spoken)
    trace = observe.new_trace()
    if trace:
        later.add_task(log_chat, trace, payload, response, state, started, time.time(), steps)
        response.trace = trace
    if share:
        response.share = share
    return response


def log_chat(trace: str, payload: ChatRequest, response: ChatResponse, state: dict, started: float, ended: float, steps: list[dict]) -> None:
    telemetry = response.telemetry
    flags = [] if response.outcome in ("answered", "chat", "action") else [response.outcome]
    if telemetry.mode == "Quota-safe fallback":
        timed_out = any(step["output"] == "TimeoutError" for step in steps)
        flags.append("timed_out" if timed_out else "fallback")
    if telemetry.mode == limits.BUDGET_MODE:
        flags.append("over_budget")
    observe.log(
        trace, "chat", payload.question, response.answer, started, ended=ended, visit=payload.visit, flags=flags, steps=steps,
        details={
            "outcome": response.outcome, "mode": telemetry.mode, "cache": telemetry.cacheStatus,
            "facts": state.get("evidence_ids", []),
            "actions": [action["type"] for action in response.actions], "path": telemetry.trace,
        },
    )


@app.post("/v1/feedback")
def feedback(payload: FeedbackRequest, request: Request) -> dict[str, bool]:
    if not limits.take((f"feedback:{limits.visitor_id(request)}", 20, 60)):
        raise HTTPException(429, "That was a lot of ratings. Please wait a minute.")
    return {"saved": observe.rate(payload.trace, payload.helpful, payload.comment.strip())}


async def answer_chat(payload: ChatRequest) -> tuple[ChatResponse, dict]:
    started = time.perf_counter()
    state = await agent_graph.ainvoke(
        {
            "question": payload.question,
            "audience": payload.audience,
            "max_length": MAX_QUESTION_LENGTH,
            "history": [turn.model_dump() for turn in payload.history],
            "trace": [],
        }
    )
    latency_ms = max(1, round((time.perf_counter() - started) * 1000))
    input_tokens = estimate_tokens(payload.question)

    if not state["allowed"]:
        answer = state["block_reason"]
        reply = ChatResponse(
            answer=answer,
            outcome="blocked",
            citations=[Citation(title="Portfolio agent security policy", href="#systems-section")],
            telemetry=Telemetry(
                mode=state["mode"],
                guardrail="Blocked",
                inputTokens=input_tokens,
                contextTokens=0,
                outputTokens=estimate_tokens(answer),
                latencyMs=latency_ms,
                cost="$0.0000",
                cacheStatus="bypass",
                tokensSaved=0,
                trace=state["trace"],
            ),
        )
        return reply, state

    answer = state["answer"]
    citations = [Citation(**citation) for citation in state["citations"]]
    hit = state.get("cache_hit")
    if hit:
        reply = ChatResponse(
            answer=answer,
            outcome="answered",
            citations=citations,
            telemetry=Telemetry(
                mode=state["mode"],
                guardrail="Passed",
                inputTokens=input_tokens,
                contextTokens=0,
                outputTokens=estimate_tokens(answer),
                latencyMs=latency_ms,
                cost="$0.0000",
                cacheStatus="hit",
                cacheSimilarity=round(hit.similarity, 3),
                tokensSaved=hit.token_estimate,
                trace=state["trace"],
            ),
        )
        return reply, state

    context = " ".join(str(item["content"]) for item in state["evidence"])
    context_tokens = estimate_tokens(context) if context else 0
    output_tokens = estimate_tokens(answer)
    estimated_cost = ((input_tokens + context_tokens) * INPUT_RATE + output_tokens * OUTPUT_RATE) / 1_000_000
    reply = ChatResponse(
        answer=answer,
        outcome=state.get("outcome", "answered"),
        actions=state.get("actions", []),
        citations=citations,
        telemetry=Telemetry(
            mode=state["mode"],
            guardrail="Passed",
            inputTokens=input_tokens,
            contextTokens=context_tokens,
            outputTokens=output_tokens,
            latencyMs=latency_ms,
            cost=f"${estimated_cost:.4f}",
            cacheStatus="miss" if SEMANTIC_CACHE_ENABLED and state["evidence_ids"] else "bypass",
            tokensSaved=0,
            trace=state["trace"],
        ),
    )
    return reply, state
