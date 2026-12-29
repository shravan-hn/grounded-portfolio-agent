"""The Ask Shravan request pipeline as a LangGraph state graph.

    START -> guardrail --blocked--> END
                 |
              retrieve --no facts--> out_of_scope -> END
                 |
              cache_lookup --hit--> END
                 |
              generate -> verify_grounding -> cite_and_cache -> END

`outcome` tells the app what kind of reply it got (see scope.py): answered, not_covered
(offer to email Shravan), action (it opened something for the visitor), off_topic or blocked.

Each node reads the shared state and returns only the keys it changes. `trace` is
an append-only list (operator.add reducer), so every node adds a step and the API
returns the whole path the request took.
"""

from __future__ import annotations

import logging
import operator
import re
import time
from typing import Annotated, Any, Awaitable, Callable, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from . import live_status, observe
from .limits import BUDGET_MESSAGE, BUDGET_MODE, OverBudget
from .act import Decision, plain_decision
from .guardrails import check_question
from .knowledge import about_him, retrieve
from .scope import ACTION, ANSWERED, BLOCKED, NOT_COVERED, admits_gap, no_answer, read_label
from .semantic_cache import CacheHit, SemanticCache


logger = logging.getLogger("ask_shravan")

# (question, audience, evidence, history) -> answer. One model call; the facts arrive with the question.
LiveAnswer = Callable[[str, str, list[dict[str, Any]], list[dict[str, str]]], Awaitable["str | Decision"]]

# "Tell me more", "why that one?": only make sense with the turn before.
_FOLLOW_UP = re.compile(r"\b(that|it|its|this|those|them|there|more|else|why|example|elaborate|explain|go on|continue|yes|no|sure)\b", re.IGNORECASE)

_NUMBER = re.compile(r"\d+(?:\.\d+)?")


class AgentState(TypedDict, total=False):
    question: str
    audience: str
    max_length: int
    history: list[dict[str, str]]
    conversational: bool  # the reply is not an answer drawn from the facts, so it cites nothing
    allowed: bool
    block_reason: str | None
    evidence: list[dict[str, Any]]
    evidence_ids: list[str]
    cache_hit: CacheHit | None
    answer: str
    citations: list[dict[str, str]]
    mode: str
    outcome: str
    actions: list[dict[str, str]]  # what the page should open for the visitor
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
    # "That one" and "one of" are not claims.
    return [number for number in _numbers(re.sub(r"\bone\b", "", answer, flags=re.IGNORECASE)) if number not in allowed]


_SOLO = re.compile(r"\b(?:independently|single-handedly|solely)\s+", re.IGNORECASE)


def drop_solo_claims(answer: str, evidence: list[dict[str, Any]]) -> str:
    """Remove "independently" and similar unless the facts say it. Shared work must not read as solo work."""
    facts = " ".join(str(item["content"]) for item in evidence).lower()
    return _SOLO.sub(lambda match: match.group(0) if match.group(0).strip().lower() in facts else "", answer)


def act(decision: Decision, mode: str, first_step: str) -> AgentState:
    return {
        "answer": decision.say,
        "outcome": ACTION,
        "actions": decision.actions,
        "conversational": True,
        "mode": mode,
        "trace": [first_step, f"Decided to {decision.label}", "Left the final step to the visitor"],
    }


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
        question, history, started = state["question"], state.get("history") or [], time.time()
        evidence = retrieve(question)
        if history and _FOLLOW_UP.search(question) and all(item["item_id"] == "profile" for item in evidence):
            evidence = retrieve(" ".join([question, *(turn["question"] for turn in history[-2:])]))
        observe.step("Find the facts", started, kind="retriever", input=question, output=[item["item_id"] for item in evidence] or "nothing matched")
        return {
            "evidence": evidence,
            "evidence_ids": [str(item["item_id"]) for item in evidence],
            "trace": [f"Retrieved {len(evidence)} verified sources"],
        }

    def cache_lookup(state: AgentState) -> AgentState:
        if plain_decision(state["question"]) or not (cache_enabled and state["evidence_ids"]) or (state.get("history") and _FOLLOW_UP.search(state["question"])):
            return {"cache_hit": None}
        started = time.time()
        hit = cache.get(state["question"], state["audience"], state["evidence_ids"])
        observe.step("Look in the cache", started, input=state["question"], output=f"hit, {hit.similarity:.0%} similar" if hit else "miss")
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
        # No verified facts match and there is no model to talk with, so say so plainly.
        outcome, message = no_answer(state["question"])
        return {
            "answer": message,
            "outcome": outcome,
            "conversational": True,
            "citations": [],
            "mode": "Scope check",
            "trace": ["Found no verified facts", "Skipped the model call", "Said so instead of guessing"],
        }

    async def generate(state: AgentState) -> AgentState:
        evidence = state["evidence"]
        plain = plain_decision(state["question"])
        if not live_enabled:
            if plain:
                return act(plain, "Server grounded fallback", "Matched a clear request")
            return {
                "answer": deterministic_answer(evidence),
                "outcome": ANSWERED,
                "mode": "Server grounded fallback",
                "trace": ["Composed deterministic cited response"],
            }
        try:
            facts = evidence or about_him()
            raw = await live_answer(state["question"], state["audience"], facts, (state.get("history") or [])[-3:])
            live_status.worked()
            if isinstance(raw, Decision):
                said = " ".join([state["question"], *(f"{turn['question']} {turn['answer']}" for turn in state.get("history") or [])])
                words = " ".join([raw.say, *(value for action in raw.actions for value in action.values())])
                if ungrounded_numbers(words, facts, said):  # a date or salary nobody mentioned
                    raw = plain or plain_decision("email him")
                return act(raw, "Google ADK + Gemini", "Called Gemini once with the facts and its tools")
            outcome, answer = read_label(drop_solo_claims(clean_answer(raw), facts))
            if outcome:
                if not answer or ungrounded_numbers(answer, facts, state["question"]):
                    outcome, answer = no_answer(state["question"])
                return {
                    "answer": answer,
                    "outcome": outcome,
                    "conversational": True,
                    "mode": "Google ADK + Gemini",
                    "trace": ["Called Gemini once with the facts", f"Replied without an answer from the facts ({outcome})"],
                }
            if not evidence:
                state_facts = {"evidence": facts, "evidence_ids": [str(item["item_id"]) for item in facts]}
                return {**state_facts, "answer": answer, "outcome": NOT_COVERED if admits_gap(answer) else ANSWERED, "mode": "Google ADK + Gemini", "trace": ["Called Gemini once with the profile"]}
            if admits_gap(answer):
                return {
                    "answer": answer,
                    "outcome": NOT_COVERED,
                    "mode": "Google ADK + Gemini",
                    "trace": ["Called Gemini once with the facts", "Answer notes a gap in the facts"],
                }
            return {"answer": answer, "outcome": ANSWERED, "mode": "Google ADK + Gemini", "trace": ["Called Gemini once with the facts"]}
        except OverBudget:  # Gemini is fine; this visitor has had their share
            trace = ["Token budget reached, so Gemini was not called"]
            if plain:
                return act(plain, BUDGET_MODE, trace[0])
            if not evidence:
                return {"answer": BUDGET_MESSAGE, "outcome": NOT_COVERED, "conversational": True, "mode": BUDGET_MODE, "trace": trace}
            return {"answer": deterministic_answer(evidence), "outcome": ANSWERED, "mode": BUDGET_MODE, "trace": trace}
        except Exception as error:  # quota, network, missing credentials
            live_status.failed(error)
            logger.warning("Live agent unavailable; using grounded fallback: %s", type(error).__name__)
            if plain:
                return act(plain, "Quota-safe fallback", "Live model unavailable, matched a clear request")
            if not evidence:
                outcome, message = no_answer(state["question"])
                return {"answer": message, "outcome": outcome, "conversational": True, "mode": "Quota-safe fallback", "trace": ["Live model unavailable", "Said so instead of guessing"]}
            return {
                "answer": deterministic_answer(evidence),
                "outcome": ANSWERED,
                "mode": "Quota-safe fallback",
                "trace": ["Live model unavailable", "Returned deterministic response"],
            }

    def verify_grounding(state: AgentState) -> AgentState:
        if state.get("conversational"):
            return {"trace": ["Grounding check passed"]}
        bad = ungrounded_numbers(state["answer"], state["evidence"], state["question"])
        observe.step("Check the numbers", time.time(), output=f"not in the facts: {', '.join(bad[:3])}" if bad else "passed", ok=not bad)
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
        if state.get("conversational"):
            return {"citations": []}
        citations = [{"title": str(item["source"]), "href": str(item["href"])} for item in evidence]
        # Only full answers are cached, so a cache hit is always a real answer. Nothing said mid-conversation is
        # cached either: it may hold a name or detail from this visitor, which the next one must not see.
        if cache_enabled and state["evidence_ids"] and state.get("outcome") == ANSWERED and not state.get("history"):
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
        return "cache_lookup" if state["evidence"] or live_enabled or plain_decision(state["question"]) else "out_of_scope"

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
