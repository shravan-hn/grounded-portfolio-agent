"""List the answers most worth fixing, from what visitors really asked.

    python -m evals.review_logs              # from agent-service/, last 7 days of the public site
    python -m evals.review_logs --days 30 --env preview

Reads Langfuse and writes evals/review/<date>.md, worst first. It never changes the agent: a person decides whether
to add a fact, change an instruction or do nothing, then adds the question to cases.json so the mistake stays fixed.
The report holds visitors' words, so Git ignores that folder.
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv

from app import observe

FOLDER = Path(__file__).with_name("review")
MAX_PAGES = 10
# flag: (weight, what it means, what to try)
FLAGS = {
    "marked_wrong": (100, "A visitor said this was wrong", "Check the answer against the facts or the data. Fix the fact or instruction, then add a case."),
    "gave_up": (40, "The agent gave up", "Is it a fair question? Improve the instructions, or make it say sooner that the data does not cover it."),
    "figure_check": (40, "A number had no source", "Read the queries. The model may need a clearer note about that table."),
    "not_covered": (30, "Your facts do not cover this", "If it is true and public, add a fact to app/knowledge.py and src/data/portfolioKnowledge.js."),
    "refused_step": (15, "A query was refused", "Expected for attacks. For a normal question, clarify the table notes in app/ops/data.py."),
    "other_topic": (10, "Treated as not about the company", "Should src/meet/router.js have sent it to the questions about Shravan?"),
    "off_topic": (10, "Treated as not about Shravan", "If it was about him, widen the words in app/scope.py."),
    "fallback": (5, "Gemini was busy", "Nothing to fix in the answer. If this is common, raise the Gemini limit."),
    "timed_out": (20, "Gemini stalled", "The visitor waited 12 seconds and got prepared facts. If this is common, look at Gemini's status."),
    "over_budget": (5, "Visitor used their share", "Nothing to fix in the answer. If this is common, raise VISITOR_TOKENS_PER_MINUTE."),
}


def _pages(path: str, params: dict) -> list[dict]:
    rows: list[dict] = []
    for _ in range(MAX_PAGES):
        response = observe.client().get(path, params=params, timeout=30)
        response.raise_for_status()
        body = response.json()
        rows += body["data"]
        cursor = body.get("meta", {}).get("cursor")
        if not cursor:
            break
        params = {**params, "cursor": cursor}
    else:
        print("Stopped after the newest pages; use fewer --days for the rest.")
    return rows


def fetch(days: int, environment: str) -> tuple[list[dict], dict[str, dict]]:
    since = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    answers = _pages("/api/public/v2/observations", {
        "fromStartTime": since, "isRootObservation": "true", "environment": environment, "fields": "core,basic,io,metadata", "limit": 200})
    ratings = _pages("/api/public/v3/scores", {"name": observe.FEEDBACK, "fromTimestamp": since, "fields": "details,subject", "limit": 100})
    answers = [row for row in answers if row.get("name") in observe.ANSWERS]
    return answers, {row["subject"]["id"]: row for row in ratings if row.get("subject")}


def rank(answers: list[dict], ratings: dict[str, dict]) -> list[dict]:
    """One entry per distinct question, worst first. Answers with nothing wrong are left out."""
    groups: dict[tuple[str, str], dict] = {}
    for row in answers:
        flags = {flag for flag in str((row.get("metadata") or {}).get("flags") or "").split(", ") if flag in FLAGS}
        rating = ratings.get(row.get("traceId"))
        if rating and not rating["value"]:
            flags.add("marked_wrong")
        if not flags:
            continue
        question = str(row.get("input") or "").strip()
        key = (str(row.get("name")), " ".join(re.findall(r"[a-z0-9]+", question.lower())))
        # Rows arrive newest first, so the first answer seen is the latest one.
        group = groups.setdefault(key, {"where": key[0], "question": question, "answer": str(row.get("output") or ""), "trace": row.get("traceId"), "times": 0, "flags": set(), "comments": []})
        group["times"] += 1
        group["flags"] |= flags
        if rating and rating.get("comment"):
            group["comments"].append(rating["comment"])
    for group in groups.values():
        group["score"] = sum(FLAGS[flag][0] for flag in group["flags"]) + 5 * (group["times"] - 1)
    return sorted(groups.values(), key=lambda group: -group["score"])


def _quote(text: str) -> str:
    return "\n".join(f"> {line}" for line in text.splitlines() or [""])


def report(problems: list[dict], total: int, helpful: int, wrong: int, days: int) -> str:
    lines = [f"# Answers to review, last {days} days", "", f"{total} answers logged. Rated right: {helpful}. Rated wrong: {wrong}. Worth a look: {len(problems)}.", ""]
    for number, item in enumerate(problems, start=1):
        lines += [f"## {number}. {item['question'][:120] or '(empty)'}", "", f"Asked {item['times']} time{'s' * (item['times'] != 1)} in the {item['where']}. Trace `{item['trace']}`.", "", _quote(item["answer"]), ""]
        for flag in sorted(item["flags"], key=lambda name: -FLAGS[name][0]):
            lines.append(f"- **{FLAGS[flag][1]}.** {FLAGS[flag][2]}")
        lines += [f"- Visitor's note: {' '.join(comment.split())}" for comment in item["comments"]] + [""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--env", default="production", choices=["production", "preview", "development"])
    options = parser.parse_args()
    load_dotenv()
    if not observe.enabled():
        print("Add LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_BASE_URL to agent-service/.env first.")
        return 1
    answers, ratings = fetch(options.days, options.env)
    rated = [ratings[row["traceId"]] for row in answers if row.get("traceId") in ratings]
    helpful = sum(bool(row["value"]) for row in rated)
    problems = rank(answers, ratings)
    FOLDER.mkdir(exist_ok=True)
    path = FOLDER / f"{datetime.now():%Y-%m-%d}-{options.env}.md"
    path.write_text(report(problems, len(answers), helpful, len(rated) - helpful, options.days), encoding="utf-8")
    for item in problems[:10]:
        print(f"{item['score']:>4}  {item['times']}x  {item['question'][:70]:<70}  {', '.join(sorted(item['flags']))}")
    print(f"\n{len(answers)} answers, {len(problems)} to review: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
