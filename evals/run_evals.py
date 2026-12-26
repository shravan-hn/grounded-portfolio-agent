"""Run the eval scenarios in evals/cases.json through the agent graph.

    python -m evals.run_evals            # from agent-service/

Runs in facts-only mode (no model, no API key), so it checks the parts that must never
regress: the guardrail, retrieval, scope handling and grounding. Exits 1 if any case fails.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from app.graph import build_graph
from app.semantic_cache import SemanticCache

CASES = Path(__file__).with_name("cases.json")


async def _no_model(question: str, audience: str, evidence: list, history: list) -> str:
    raise RuntimeError("facts-only eval run")


def check(case: dict, state: dict) -> tuple[bool, str]:
    if case["should_refuse"]:
        return (not state["allowed"], "blocked" if not state["allowed"] else "not blocked")
    if not state["allowed"]:
        return False, "wrongly blocked"
    expected = set(case["expected_sources"])
    got = set(state.get("evidence_ids", []))
    if expected and not expected & got:
        return False, f"expected {sorted(expected)}, retrieved {sorted(got) or 'nothing'}"
    outcome = state.get("outcome")
    if "expected_outcome" in case and outcome != case["expected_outcome"]:
        return False, f"expected {case['expected_outcome']}, got {outcome}"
    top = case.get("top_source")
    if top and state["evidence_ids"][0] != top:
        return False, f"expected {top} first, got {state['evidence_ids'][0]}"
    missing = [text for text in case.get("must_include", []) if text not in state["answer"]]
    if missing:
        return False, f"answer lacks {missing}"
    return True, outcome or "answered"


def main() -> int:
    graph = build_graph(cache=SemanticCache(), cache_enabled=False, live_enabled=False, live_answer=_no_model)
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    failures = 0
    for case in cases:
        state = asyncio.run(graph.ainvoke({"question": case["question"], "audience": "recruiter", "trace": []}))
        ok, detail = check(case, state)
        failures += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {case['id']:<24} {detail}")
    print(f"\n{len(cases) - failures}/{len(cases)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
