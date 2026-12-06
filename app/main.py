"""Public API for the portfolio agent with a zero-cost deterministic fallback."""

from __future__ import annotations

import os
import logging
import time
import uuid
from collections import defaultdict, deque

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from .graph import build_graph, estimate_tokens
from .semantic_cache import SemanticCache


load_dotenv()
logger = logging.getLogger("ask_shravan")

APP_NAME = "ask_shravan"
LIVE_MODEL_ENABLED = os.getenv("ENABLE_LIVE_MODEL", "false").lower() == "true"
MAX_QUESTION_LENGTH = int(os.getenv("MAX_QUESTION_LENGTH", "500"))
MAX_REQUESTS_PER_MINUTE = int(os.getenv("MAX_REQUESTS_PER_MINUTE", "8"))
INPUT_RATE = float(os.getenv("MODEL_INPUT_USD_PER_MILLION", "0"))
OUTPUT_RATE = float(os.getenv("MODEL_OUTPUT_USD_PER_MILLION", "0"))
SEMANTIC_CACHE_ENABLED = os.getenv("SEMANTIC_CACHE_ENABLED", "true").lower() == "true"
SEMANTIC_CACHE_TTL_SECONDS = int(os.getenv("SEMANTIC_CACHE_TTL_SECONDS", "3600"))
SEMANTIC_CACHE_MAX_ENTRIES = int(os.getenv("SEMANTIC_CACHE_MAX_ENTRIES", "256"))
SEMANTIC_CACHE_THRESHOLD = float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.62"))

request_windows: dict[str, deque[float]] = defaultdict(deque)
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


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)
    audience: str = Field(default="recruiter", pattern="^(recruiter|engineer|project)$")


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
    # answered | not_covered (app offers to email Shravan) | off_topic | blocked
    outcome: str = "answered"
    citations: list[Citation]
    telemetry: Telemetry


def enforce_rate_limit(client_id: str) -> None:
    now = time.monotonic()
    window = request_windows[client_id]
    while window and now - window[0] > 60:
        window.popleft()
    if len(window) >= MAX_REQUESTS_PER_MINUTE:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Portfolio agent rate limit reached. Please try again in a minute.",
        )
    window.append(now)


async def live_adk_answer(question: str, audience: str, evidence: list[dict[str, object]]) -> str:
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
    message = types.Content(role="user", parts=[types.Part(text=build_prompt(question, evidence))])

    final_text = ""
    async for event in runner.run_async(user_id=user_id, session_id=session_id, new_message=message):
        if event.is_final_response() and event.content and event.content.parts:
            final_text = "".join(part.text or "" for part in event.content.parts)
    if not final_text:
        raise RuntimeError("ADK agent returned no final response")
    return final_text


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
async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    started = time.perf_counter()
    client_id = request.client.host if request.client else "unknown"
    enforce_rate_limit(client_id)

    state = await agent_graph.ainvoke(
        {
            "question": payload.question,
            "audience": payload.audience,
            "max_length": MAX_QUESTION_LENGTH,
            "trace": [],
        }
    )
    latency_ms = max(1, round((time.perf_counter() - started) * 1000))
    input_tokens = estimate_tokens(payload.question)

    if not state["allowed"]:
        answer = state["block_reason"]
        return ChatResponse(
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

    answer = state["answer"]
    citations = [Citation(**citation) for citation in state["citations"]]
    hit = state.get("cache_hit")
    if hit:
        return ChatResponse(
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

    context = " ".join(str(item["content"]) for item in state["evidence"])
    context_tokens = estimate_tokens(context) if context else 0
    output_tokens = estimate_tokens(answer)
    estimated_cost = ((input_tokens + context_tokens) * INPUT_RATE + output_tokens * OUTPUT_RATE) / 1_000_000
    return ChatResponse(
        answer=answer,
        outcome=state.get("outcome", "answered"),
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
