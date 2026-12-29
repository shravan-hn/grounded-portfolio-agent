"""What the agent says when it can't answer, so visitors are never misled.

Outcomes besides a normal answer:
- action:      the assistant opened something for the visitor (see act.py).
- chat:        small talk or an introduction. Reply naturally.
- off_topic:   not about Shravan at all ("write me a poem"). Say what the agent is for.
- not_covered: about Shravan, but the verified facts don't say ("salary?").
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
CHAT = "chat"
ACTION = "action"

# The model starts its reply with one of these when it is not a plain answer from the facts.
NO_ANSWER = "NO_ANSWER"
_LABEL = re.compile(r"^\W*(CHAT|NO_ANSWER|OFF_TOPIC)\b[\s:.*]*")
_LABELS = {"CHAT": CHAT, NO_ANSWER: NOT_COVERED, "OFF_TOPIC": OFF_TOPIC}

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


_CONDITIONAL = re.compile(r"\s*(when|if|whenever)\b", re.IGNORECASE)


def is_about_shravan(question: str) -> bool:
    return bool(_ABOUT_SHRAVAN.search(question))


_GREETING = re.compile(r"\s*(hi|hello|hey|good (morning|afternoon|evening)|thanks|thank you)\b[^?]{0,40}[^\w?]*$", re.IGNORECASE)
GREETING_MESSAGE = "Hello! I'm Shravan's AI assistant. Ask me about his projects, his experience or what he is looking for next."


def no_answer(question: str) -> tuple[str, str]:
    """(outcome, message) for a question the verified facts can't answer."""
    if _GREETING.match(question):  # only seen when the model is busy; it greets people itself
        return CHAT, GREETING_MESSAGE
    if is_about_shravan(question):
        return NOT_COVERED, NOT_COVERED_MESSAGE
    return OFF_TOPIC, OFF_TOPIC_MESSAGE


def read_label(answer: str) -> tuple[str | None, str]:
    """(outcome, text without the label). The outcome is None for a plain answer."""
    answer = re.sub(r"^\s*(?:A|Answer)\s*[.:]\s+", "", answer)  # the model sometimes opens with "A."
    match = _LABEL.match(answer)
    if not match:
        return None, answer
    return _LABELS[match.group(1)], answer[match.end():].strip()


def admits_gap(answer: str) -> bool:
    """True when an answer says part of the question isn't covered by the facts.

    "When the facts do not cover a question, it says so" describes how the agent works;
    it is not a gap in this answer, so sentences opening with a condition are skipped.
    """
    sentences = re.split(r"(?<=[.!?])\s+", answer)
    return any(_UNCOVERED_PHRASE.search(s) for s in sentences if not _CONDITIONAL.match(s))
