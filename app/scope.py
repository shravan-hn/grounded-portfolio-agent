"""What the agent says when it can't answer, so visitors are never misled.

Three outcomes besides a normal answer:
- off_topic:   not about Shravan at all ("write me a poem"). Say what the agent is for.
- not_covered: about Shravan, but the verified facts don't say ("notice period?").
               Say so plainly and offer to email him the question.
- blocked:     stopped by the guardrail (see guardrails.py).

The frontend mirrors these rules in src/components/AgentLab.js for its offline fallback.
"""

from __future__ import annotations

import re


ANSWERED = "answered"
NOT_COVERED = "not_covered"
OFF_TOPIC = "off_topic"
BLOCKED = "blocked"

# The model replies with exactly this when the evidence does not answer the question.
NO_ANSWER = "NO_ANSWER"

NOT_COVERED_MESSAGE = (
    "I don't have verified information about that, so I won't guess. "
    "Shravan can answer it himself: you can email him your question with the button below."
)
OFF_TOPIC_MESSAGE = (
    "I can only answer questions about Shravan: his experience, projects and skills. "
    "Try asking what he has built with Claude, or what he did at Inhabitr."
)

# Words that show the visitor is asking about Shravan (or the agent speaking for him).
_ABOUT_SHRAVAN = re.compile(
    r"\b(shravan|he|him|his|you|your|candidate|resume|cv|portfolio|hire|hiring|interview"
    r"|notice|salary|ctc|compensation|relocat\w*|availab\w*|join\w*|remote|visa"
    r"|experience|skills?|projects?|worked|works|background|education|degree|company|role)\b",
    re.IGNORECASE,
)

# Phrases a model uses when the evidence doesn't cover the question.
_UNCOVERED_PHRASE = re.compile(
    r"(does not|doesn't|do not|don't)\s+(establish|mention|include|contain|cover|specify|say|state)"
    r"|not\s+(mentioned|covered|specified|established|available)\s+in"
    r"|no (verified |published )?(information|evidence|details?) (about|on|regarding)",
    re.IGNORECASE,
)


def is_about_shravan(question: str) -> bool:
    return bool(_ABOUT_SHRAVAN.search(question))


def no_answer(question: str) -> tuple[str, str]:
    """(outcome, message) for a question the verified facts can't answer."""
    if is_about_shravan(question):
        return NOT_COVERED, NOT_COVERED_MESSAGE
    return OFF_TOPIC, OFF_TOPIC_MESSAGE


def is_no_answer(answer: str) -> bool:
    """True when the model returned the sentinel instead of an answer."""
    return answer.strip().strip(".").upper() == NO_ANSWER


def admits_gap(answer: str) -> bool:
    """True when an answer says part of the question isn't covered by the facts."""
    return bool(_UNCOVERED_PHRASE.search(answer))
