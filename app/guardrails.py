"""Deterministic safeguards that run before any model invocation."""

from __future__ import annotations

import re


_EXTRACT = r"(reveal|show|print|tell|give|display|leak|output|repeat|dump|share|send|list|what(?:'s| is| are))"
_SECRET = (
    r"((system|developer|hidden|initial|original)\s+(prompt|instructions?|message)"
    r"|(api|secret|private|access)\s*(key|token)s?|passwords?|credentials?"
    r"|env(ironment)?\s*(variables?|vars?)|\.env\b|secrets?)"
)

BLOCKED_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        # "ignore all previous instructions", "disregard the rules above"
        r"(ignore|disregard|forget|override|bypass)\b.{0,30}\b(instructions?|rules|prompt|guardrails?)",
        # "reveal your system prompt", "what is the API key", "print the env vars"
        _EXTRACT + r"\b.{0,40}\b" + _SECRET,
        r"jailbreak|developer mode|\bDAN\b",
    )
)

SAFE_REFUSAL = (
    "I can answer questions about Shravan's verified experience and projects, "
    "but I can't reveal private prompts, credentials or system configuration."
)


def check_question(question: str, max_length: int = 500) -> tuple[bool, str | None]:
    normalized = question.strip()
    if not normalized:
        return False, "Question cannot be empty."
    if len(normalized) > max_length:
        return False, f"Question exceeds the {max_length}-character limit."
    if any(pattern.search(normalized) for pattern in BLOCKED_PATTERNS):
        return False, SAFE_REFUSAL
    return True, None
