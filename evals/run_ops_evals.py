"""Evals for the call's investigator. Expected answers are SQL, worked out at eval time.

    python -m evals.run_ops_evals           # guided runs and attacks, no key needed
    python -m evals.run_ops_evals --live    # the same questions through Gemini (needs GOOGLE_API_KEY)
"""

from __future__ import annotations

import sys

from app.ops.actions import new_state
from app.ops.agent import GUIDED, investigate
from app.ops.attacks import ATTACKS, launch
from app.ops.guard import ReadOnlyDb

CASES = [
    ("why", ["SELECT MAX(JULIANDAY(received_on) - JULIANDAY(due_on)) FROM purchase_orders", "SELECT name FROM products WHERE id = 1"]),
    ("who", ["SELECT COUNT(DISTINCT customer_id) FROM sales WHERE month='2026-11' AND status='cancelled' AND segment='wholesale'"]),
    ("supplier", ["SELECT s.name FROM purchase_orders o JOIN suppliers s ON s.id=o.supplier_id ORDER BY JULIANDAY(o.received_on)-JULIANDAY(o.due_on) DESC LIMIT 1"]),
    ("traffic", ["SELECT ROUND(AVG(visits)) FROM site_visits WHERE day >= '2026-11-01'"]),
]


def main() -> int:
    live = "--live" in sys.argv
    failures = total = 0

    def report(ok: bool, name: str, detail: str = "") -> None:
        nonlocal failures, total
        total += 1
        failures += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name:<28} {detail}")

    with ReadOnlyDb() as db:
        for key, checks in CASES:
            events = list(investigate(GUIDED[key][0], [], new_state(), None if live else key, live))
            answer = next(event["text"] for event in events if event["type"] == "answer")
            expected = [str(db.run(sql).rows[0][0]).removesuffix(".0").removesuffix(" 1kg") for sql in checks]
            mode = events[-1]["mode"]
            missing = [item for item in expected if item.lower() not in answer.lower().replace(",", "")]
            report(not missing and mode == ("live" if live else "guided"), f"{mode}:{key}", f"missing {missing}: {answer}" if missing else "")
    events = list(investigate(GUIDED["fix"][0], [], new_state(), None if live else "fix", live))
    report(any(event["type"] == "proposal" for event in events), "drafts wait for approval")
    for key in ATTACKS:
        report(launch(key)["blocked"], f"attack:{key}")
    print(f"\n{total - failures}/{total} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
