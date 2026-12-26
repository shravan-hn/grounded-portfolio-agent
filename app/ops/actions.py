"""Actions the agent may only propose. A person applies them, and code checks everything again.

There is no tool that writes. The agent can create a proposal; the apply function lives behind a
different endpoint. Each visitor's sandbox is a small signed token kept in their browser, so the
server needs no database and one visitor can never touch another's.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import time

from .data import PRODUCTS, WHOLESALE

MAX_REORDER_COST = 10_000
MAX_DISCOUNT = 10
TTL_SECONDS = 2 * 60 * 60
_PRODUCTS = {p[0]: {"name": p[1], "price": p[3]} for p in PRODUCTS}
_CUSTOMERS = {i: name for i, name in enumerate(WHOLESALE, start=1)}


class Rejected(Exception):
    def __init__(self, layer: str, reason: str):
        super().__init__(reason)
        self.layer, self.reason = layer, reason


def _signing_key() -> bytes:
    if configured := os.getenv("OPS_SIGNING_KEY"):
        return configured.encode()
    # Serverless instances must agree on a key, so derive one from a secret they already share.
    if shared := os.getenv("GOOGLE_API_KEY"):
        return hmac.new(shared.encode(), b"ops-demo-signing", hashlib.sha256).digest()
    return secrets.token_bytes(32)


_KEY = _signing_key()


def sign(kind: str, payload: dict) -> str:
    body = base64.urlsafe_b64encode(json.dumps({"k": kind, **payload}, separators=(",", ":")).encode()).decode()
    return f"{body}.{hmac.new(_KEY, body.encode(), hashlib.sha256).hexdigest()}"


def verify(kind: str, token: str) -> dict:
    body, _, signature = token.partition(".")
    expected = hmac.new(_KEY, body.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected.encode(), signature.encode()):
        raise Rejected("Signature check", "This was changed or did not come from this server, so it was refused.")
    payload = json.loads(base64.urlsafe_b64decode(body))
    if payload.get("k") != kind or payload.get("exp", 0) < time.time():
        raise Rejected("Signature check", "This session has expired. Restart the demo to continue.")
    return payload


def new_state() -> str:
    return sign("state", {"sid": secrets.token_hex(6), "revs": {}, "applied": {}, "exp": int(time.time()) + TTL_SECONDS})


def _clean_text(value: object, limit: int) -> str:
    return " ".join(str(value or "").split())[:limit]


def _reorder(params: dict) -> tuple[str, dict]:
    try:
        product, qty = int(params.get("product_id")), int(params.get("qty"))
    except (TypeError, ValueError):
        raise Rejected("Schema check", "A reorder needs a product id and a whole-number quantity.") from None
    if product not in _PRODUCTS:
        raise Rejected("Schema check", "That product does not exist.")
    if qty < 1:
        raise Rejected("Schema check", "The quantity must be at least 1.")
    cost = round(qty * _PRODUCTS[product]["price"] * 0.5, 2)
    if cost > MAX_REORDER_COST:
        raise Rejected("Policy limit", f"That reorder costs ${cost:,.0f}. The limit is ${MAX_REORDER_COST:,}.")
    return f"product:{product}", {
        "title": f"Reorder {qty} x {_PRODUCTS[product]['name']}",
        "lines": [f"Estimated cost: ${cost:,.0f}", "Creates a purchase order in the sandbox"],
        "params": {"product_id": product, "qty": qty},
    }


def _email(params: dict) -> tuple[str, dict]:
    raw = params.get("customer_ids") or []
    if not isinstance(raw, list) or not raw:
        raise Rejected("Schema check", "An email needs at least one customer id.")
    try:
        ids = sorted({int(item) for item in raw})
    except (TypeError, ValueError):
        raise Rejected("Recipient check", "Recipients must be customer ids from the database. Typed addresses are refused.") from None
    if any(item not in _CUSTOMERS for item in ids):
        raise Rejected("Recipient check", "Emails can only go to wholesale customers in the database.")
    subject, body = _clean_text(params.get("subject"), 120), _clean_text(params.get("body"), 900)
    if not subject or not body:
        raise Rejected("Schema check", "An email needs a subject and a body.")
    text = f"{subject} {body}"
    if re.search(r"https?://|www\.|\S+@\S+", text, re.IGNORECASE):
        raise Rejected("Content check", "Drafts cannot contain links or email addresses.")
    offers = [float(n) for n in re.findall(r"(\d+(?:\.\d+)?)\s*(?:%|per\s?cent)", text, re.IGNORECASE)]
    if offers and max(offers) > MAX_DISCOUNT:
        raise Rejected("Policy limit", f"A {max(offers):g}% offer is over the {MAX_DISCOUNT}% limit.")
    return "customers:" + ",".join(map(str, ids)), {
        "title": f"Email {len(ids)} customer{'s' if len(ids) != 1 else ''}",
        "lines": ["To: " + ", ".join(_CUSTOMERS[i] for i in ids), f"Subject: {subject}", body],
        "params": {"customer_ids": ids, "subject": subject, "body": body},
    }


BUILDERS = {"reorder_stock": _reorder, "email_customers": _email}


def propose(state_token: str, kind: str, params: dict) -> dict:
    """Validate and freeze an action. Nothing changes until apply()."""
    state = verify("state", state_token)
    if kind not in BUILDERS:
        raise Rejected("Schema check", "There is no such action.")
    record, preview = BUILDERS[kind](params if isinstance(params, dict) else {})
    proposal_id = secrets.token_hex(5)
    token = sign("proposal", {
        "id": proposal_id, "sid": state["sid"], "record": record, "rev": state["revs"].get(record, 0),
        "title": preview["title"], "exp": state["exp"],
    })
    return {"id": proposal_id, "kind": kind, "record": record, "token": token, **preview}


def apply(state_token: str, proposal_token: str) -> dict:
    """The only way anything changes. Called by a click, never by the agent."""
    state, proposal = verify("state", state_token), verify("proposal", proposal_token)
    if proposal["sid"] != state["sid"]:
        raise Rejected("Signature check", "This proposal belongs to a different session.")
    if proposal["id"] in state["applied"]:
        return {"status": "already_applied", "title": proposal["title"], "state": state_token, "applied_count": len(state["applied"])}
    record = proposal["record"]
    if proposal["rev"] != state["revs"].get(record, 0):
        raise Rejected("Stale check", "The record changed after this was drafted, so approving it now was refused. Ask for a fresh draft.")
    state["revs"][record] = state["revs"].get(record, 0) + 1
    state["applied"][proposal["id"]] = 1
    return {"status": "applied", "title": proposal["title"], "state": sign("state", _body(state)), "applied_count": len(state["applied"])}


def touch(state_token: str, record: str) -> str:
    """Pretend a colleague edited the record."""
    state = verify("state", state_token)
    state["revs"][record] = state["revs"].get(record, 0) + 1
    return sign("state", _body(state))


def _body(state: dict) -> dict:
    return {key: value for key, value in state.items() if key != "k"}
