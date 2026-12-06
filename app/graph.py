"""The Ask Shravan request pipeline as a LangGraph state graph.

    START -> guardrail --blocked--> END
                 |
              retrieve --no facts--> out_of_scope -> END
                 |
              cache_lookup --hit--> END
                 |
              generate -> verify_grounding -> cite_and_cache -> END

`outcome` tells the app what kind of reply it got (see scope.py): answered, not_covered
(offer to email Shravan), off_topic or blocked.

Each node reads the shared state and returns only the keys it changes. `trace` is
an append-only list (operator.add reducer), so every node adds a step and the API
returns the whole path the request took.
"""

from __future__ import annotations

import logging
import operator
import re
from typing import Annotated, Any, Awaitable, Callable, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from .guardrails import check_question
from .knowledge import retrieve
from .scope import ANSWERED, BLOCKED, NOT_COVERED_MESSAGE, OFF_TOPIC_MESSAGE, admits_gap, is_no_answer, no_answer
from .semantic_cache import CacheHit, SemanticCache


logger = logging.getLogger("ask_shravan")

# (question, audience, evidence) -> answer. One model call; the facts arrive with the question.
LiveAnswer = Callable[[str, str, list[dict[str, Any]]], Awaitable[str]]

_NUMBER = re.compile(r"\d+(?:\.\d+)?")


class AgentState(TypedDict, total=False):
    question: str
    audience: str
    max_length: int
    allowed: bool
    block_reason: str | None
    evidence: list[dict[str, Any]]
    evidence_ids: list[str]
    cache_hit: CacheHit | None
    answer: str
    citations: list[dict[str, str]]
    mode: str
    outcome: str
    trace: Annotated[list[str], operator.add]


def estimate_tokens(value: str) -> int:
    return max(1, (len(value) + 3) // 4)


def deterministic_answer(evidence: list[dict[str, Any]]) -> str:
    if not evidence:
        return (
            "The published portfolio does not establish that information, so I won't guess. "
            "I can answer questions about Shravan's experience, projects, technical stack or engineering impact."
        )
    # The two most relevant facts read as an answer; more turns into a wall of text.
    return " ".join(str(item["content"]) for item in evidence[:2])


_WORDS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty"
).split()
_NUMBER_WORD = re.compile(r"\b(" + "|".join(_WORDS) + r")\b", re.IGNORECASE)


_LIST_MARKER = re.compile(r"(?m)^\s*\d+[.)]\s+")
_SOURCES_BLOCK = re.compile(r"(?is)\n+\s*\**sources?\**\s*:.*$")


def clean_answer(answer: str) -> str:
    """Drop a trailing "Sources:" block; the app shows citations next to the answer."""
    return _SOURCES_BLOCK.sub("", answer).strip()


def _numbers(text: str) -> list[str]:
    """Digits in the text, with number words ("six seconds") read as digits ("6").

    List numbering ("1. Spec extraction ...") is formatting, not a claim, so it is ignored.
    """
    text = _LIST_MARKER.sub("", text)
    as_digits = _NUMBER_WORD.sub(lambda match: str(_WORDS.index(match.group(1).lower())), text)
    return _NUMBER.findall(as_digits)


def ungrounded_numbers(answer: str, evidence: list[dict[str, Any]], question: str) -> list[str]:
    """Numbers in the answer that appear in neither the evidence nor the question."""
    allowed = set(_numbers(question))
    for item in evidence:
        allowed.update(_numbers(str(item["content"])))
    return [number for number in _numbers(answer) if number not in allowed]


def build_graph(
    *,
    cache: SemanticCache,
    cache_enabled: bool,
    live_enabled: bool,
    live_answer: LiveAnswer,
):
    """Compile the graph. Dependencies are injected so tests and main.py share one cache."""

    def guardrail(state: AgentState) -> AgentState:
        allowed, reason = check_question(state["question"], state.get("max_length", 500))
        if allowed:
            return {"allowed": True, "trace": ["Guardrail passed"]}
        return {
            "allowed": False,
            "block_reason": reason or "This request is outside the portfolio agent policy.",
            "mode": "Server guardrail",
            "outcome": BLOCKED,
            "trace": ["Classified request", "Matched request policy", "Returned safe response"],
        }

    def retrieve_evidence(state: AgentState) -> AgentState:
        evidence = retrieve(state["question"])
        return {
            "evidence": evidence,
            "evidence_ids": [str(item["item_id"]) for item in evidence],
            "trace": [f"Retrieved {len(evidence)} verified sources"],
        }

    def cache_lookup(state: AgentState) -> AgentState:
        if not (cache_enabled and state["evidence_ids"]):
            return {"cache_hit": None}
        hit = cache.get(state["question"], state["audience"], state["evidence_ids"])
        if hit:
            return {
                "cache_hit": hit,
                "answer": hit.answer,
                "citations": hit.citations,
                "mode": "Semantic cache hit",
                "trace": [f"Semantic cache hit ({hit.similarity:.0%} similarity)", "Skipped the model call"],
            }
        return {"cache_hit": None, "trace": ["Semantic cache miss"]}

    def out_of_scope(state: AgentState) -> AgentState:
        # No verified facts match, so don't spend a model call: say so plainly.
        outcome, message = no_answer(state["question"])
        return {
            "answer": message,
            "outcome": outcome,
            "citations": [],
            "mode": "Scope check",
            "trace": ["Found no verified facts", "Skipped the model call", "Said so instead of guessing"],
        }

    async def generate(state: AgentState) -> AgentState:
        evidence = state["evidence"]
        if not live_enabled:
            return {
                "answer": deterministic_answer(evidence),
                "outcome": ANSWERED,
                "mode": "Server grounded fallback",
                "trace": ["Composed deterministic cited response"],
            }
        try:
            answer = clean_answer(await live_answer(state["question"], state["audience"], evidence))
            if is_no_answer(answer):
                outcome, message = no_answer(state["question"])
                return {
                    "answer": message,
                    "outcome": outcome,
                    "mode": "Google ADK + Gemini",
                    "trace": ["Called Gemini once with the facts", "Model found no answer in the facts"],
                }
            if admits_gap(answer):
                return {
                    "answer": answer,
                    "outcome": no_answer(state["question"])[0],
                    "mode": "Google ADK + Gemini",
                    "trace": ["Called Gemini once with the facts", "Answer notes a gap in the facts"],
                }
            return {"answer": answer, "outcome": ANSWERED, "mode": "Google ADK + Gemini", "trace": ["Called Gemini once with the facts"]}
        except Exception as error:  # quota, network, missing credentials
            logger.warning("Live agent unavailable; using grounded fallback: %s", type(error).__name__)
            return {
                "answer": deterministic_answer(evidence),
                "outcome": ANSWERED,
                "mode": "Quota-safe fallback",
                "trace": ["Live model unavailable", "Returned deterministic response"],
            }

    def verify_grounding(state: AgentState) -> AgentState:
        bad = ungrounded_numbers(state["answer"], state["evidence"], state["question"])
        if not bad:
            return {"trace": ["Grounding check passed"]}
        return {
            "answer": deterministic_answer(state["evidence"]),
            "outcome": ANSWERED,
            "mode": "Grounding fallback",
            "trace": [f"Grounding check failed ({', '.join(bad[:3])} not in evidence)", "Returned evidence-only answer"],
        }

    def cite_and_cache(state: AgentState) -> AgentState:
        evidence = state["evidence"]
        # A scope message isn't drawn from the facts, so it cites nothing.
        if state["answer"] in (NOT_COVERED_MESSAGE, OFF_TOPIC_MESSAGE):
            return {"citations": []}
        citations = [{"title": str(item["source"]), "href": str(item["href"])} for item in evidence]
        # Only full answers are cached, so a cache hit is always a real answer.
        if cache_enabled and state["evidence_ids"] and state.get("outcome") == ANSWERED:
            context = " ".join(str(item["content"]) for item in evidence)
            cache.put(
                question=state["question"],
                audience=state["audience"],
                evidence_ids=state["evidence_ids"],
                answer=state["answer"],
                citations=citations,
                token_estimate=estimate_tokens(state["question"]) + estimate_tokens(context) + estimate_tokens(state["answer"]),
            )
        return {"citations": citations}

    def after_guardrail(state: AgentState) -> Literal["retrieve", "__end__"]:
        return "retrieve" if state["allowed"] else END

    def after_retrieve(state: AgentState) -> Literal["cache_lookup", "out_of_scope"]:
        return "cache_lookup" if state["evidence"] else "out_of_scope"

    def after_cache(state: AgentState) -> Literal["generate", "__end__"]:
        return END if state.get("cache_hit") else "generate"

    graph = StateGraph(AgentState)
    graph.add_node("guardrail", guardrail)
    graph.add_node("retrieve", retrieve_evidence)
    graph.add_node("out_of_scope", out_of_scope)
    graph.add_node("cache_lookup", cache_lookup)
    graph.add_node("generate", generate)
    graph.add_node("verify_grounding", verify_grounding)
    graph.add_node("cite_and_cache", cite_and_cache)

    graph.add_edge(START, "guardrail")
    graph.add_conditional_edges("guardrail", after_guardrail)
    graph.add_conditional_edges("retrieve", after_retrieve)
    graph.add_edge("out_of_scope", END)
    graph.add_conditional_edges("cache_lookup", after_cache)
    graph.add_edge("generate", "verify_grounding")
    graph.add_edge("verify_grounding", "cite_and_cache")
    graph.add_edge("cite_and_cache", END)
    return graph.compile()
