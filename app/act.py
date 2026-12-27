"""What the assistant can do, besides answer. The model decides; the visitor stays in charge.

Gemini gets these as tools and picks one, or none, in the same call that would have written the answer. A tool
does nothing by itself: it returns an action for the page to show. An email opens as a draft the visitor can edit,
always addressed to Shravan (the page holds the address, not the model), and only the visitor can send it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from google.adk.tools import ToolContext

MAX_ACTIONS = 2
MAX_SUBJECT = 120
MAX_MESSAGE = 900
_FRAME = re.compile(r"^\s*(?:hi|hello|dear)\b[^\n,]*,?|\b(?:thanks|regards|best)\b[^\n]*\s*$|\s", re.IGNORECASE)
LINKS = ("resume", "linkedin", "github", "agent_code")
SCREENS = ("projects", "experience", "revenue_mystery", "try_to_break_it")


@dataclass
class Decision:
    """The model chose to act."""

    actions: list[dict[str, str]]
    say: str
    label: str = field(default="")


def _done(tool_context: ToolContext) -> dict[str, str]:
    tool_context.actions.skip_summarization = True  # the page takes over, so no second model call
    return {"status": "shown to the visitor"}


def draft_email(subject: str, message: str, say: str, tool_context: ToolContext) -> dict[str, str]:
    """Open an email draft from the visitor to Shravan. Use it when the visitor wants to email, message, contact,
    invite or ask Shravan something directly, or wants a draft you already opened changed. It does not send.

    Args:
        subject: A short, specific subject line.
        message: The email in the visitor's voice, first person, starting "Hi Shravan,". Use only what the visitor
            told you, in this message or earlier. Never invent their name, company, role, dates or pay. Leave out what
            you don't know and end with "Thanks,". If they gave no topic, say they saw the portfolio and would like to talk.
        say: One short sentence to the visitor saying the draft is open and they can edit and send it.
    """
    return _done(tool_context)


def share_referral(say: str, tool_context: ToolContext) -> dict[str, str]:
    """Open a ready-made message for referring or recommending Shravan to someone else, such as a manager or colleague.

    Args:
        say: One short sentence to the visitor saying the message is ready to copy.
    """
    return _done(tool_context)


def open_link(target: Literal["resume", "linkedin", "github", "agent_code"], say: str, tool_context: ToolContext) -> dict[str, str]:
    """Open one of Shravan's links when the visitor asks to see, open, get or download it.

    Args:
        target: resume, linkedin, github, or agent_code (this assistant's source code).
        say: One short sentence to the visitor saying what you are opening.
    """
    return _done(tool_context)


def show_screen(
    target: Literal["projects", "experience", "revenue_mystery", "try_to_break_it"], say: str, tool_context: ToolContext,
) -> dict[str, str]:
    """Take the visitor to a part of this site when they ask to go there or see it. For a question about his work, answer instead.

    Args:
        target: projects, experience, revenue_mystery (the coffee company demo) or try_to_break_it (the safety challenge).
        say: One short sentence to the visitor saying where you are taking them.
    """
    return _done(tool_context)


TOOLS = [draft_email, share_referral, open_link, show_screen]
LABELS = {"email": "open an email draft", "refer": "open a referral message", "link": "open a link", "show": "change the screen"}
SAY = {
    "email": "I've opened a draft to Shravan. Edit anything you like, then send it from your own email.",
    "refer": "Here is a referral message you can copy and send.",
    "link": "Here you go.",
    "show": "Here it is.",
}


def _clean(value: Any, limit: int) -> str:
    return re.sub(r"[ \t]+", " ", str(value or "")).strip()[:limit].strip()


def read_call(name: str, args: dict[str, Any]) -> dict[str, str] | None:
    """A tool call as an action the page knows, or None if it is not one we allow."""
    if name == "draft_email":
        message = _clean(args.get("message"), MAX_MESSAGE).replace("\\n", "\n")
        subject = _clean(args.get("subject"), MAX_SUBJECT).replace("\n", " ")
        if len(_FRAME.sub("", message)) < 6:  # a greeting and nothing else
            return dict(GENERIC)
        return {"type": "email", "subject": subject or GENERIC["subject"], "message": message}
    if name == "share_referral":
        return {"type": "refer"}
    if name == "open_link" and args.get("target") in LINKS:
        return {"type": "link", "target": args["target"]}
    if name == "show_screen" and args.get("target") in SCREENS:
        return {"type": "show", "target": args["target"]}
    return None


def decide(calls: list[tuple[str, dict[str, Any]]], text: str = "") -> Decision | None:
    actions: list[dict[str, str]] = []
    say = ""
    for name, args in calls:
        action = read_call(name, args)
        if action and action not in actions and len(actions) < MAX_ACTIONS:
            actions.append(action)
            say = say or _clean(args.get("say"), 300)
    if not actions:
        return None
    return Decision(actions, say or text.strip() or SAY[actions[0]["type"]], describe(actions))


def describe(actions: list[dict[str, str]]) -> str:
    return " and ".join(LABELS[action["type"]] for action in actions)


# Without the model (busy or switched off), requests this clear still work.
GENERIC = {
    "type": "email",
    "subject": "Saw your portfolio and would like to talk",
    "message": "Hi Shravan,\n\nI saw your portfolio and would like to talk to you.\n\nThanks,",
}
_ASK = r"(?:^|\b(?:can|could|would|will) (?:you|i|we)\b|\bplease\b|\bi(?:'d| would)? (?:want|like|need) to\b|\blet(?:'|’)?s\b|\bhelp me\b|\band\b)[\s,]*(?:please |just )?"
_PLAIN = [
    (re.compile(_ASK + r"(?:(?:send|write|draft|compose|open|shoot|drop|start) (?:me |him |shravan |out )?(?:an? |the |my )?(?:new |quick |short )?(?:e-?mail|mail|message)\b|(?:e-?mail|mail|contact|message|write to) (?:him|shravan)\b)", re.I), GENERIC),
    (re.compile(_ASK + r"(?:refer|recommend) (?:him|shravan)\b", re.I), {"type": "refer"}),
    (re.compile(_ASK + r"(?:open|show|see|view|download|get|send|share)(?: me)? (?:his |the |your |shravan(?:'|’)s )?(?:resume|cv)\b", re.I), {"type": "link", "target": "resume"}),
    (re.compile(_ASK + r"(?:open|show|see|view|visit)(?: me)? (?:his |the |your |shravan(?:'|’)s )?linked ?in\b", re.I), {"type": "link", "target": "linkedin"}),
    (re.compile(_ASK + r"(?:open|show|see|view|visit)(?: me)? (?:his |the |your |shravan(?:'|’)s )?git ?hub\b", re.I), {"type": "link", "target": "github"}),
]


def plain_decision(question: str) -> Decision | None:
    """The action a clearly worded request asks for, found without a model."""
    for pattern, action in _PLAIN:
        if pattern.search(question.strip()):
            return Decision([dict(action)], SAY[action["type"]], describe([action]))
    return None
