# Ask Shravan: a grounded portfolio agent

[![tests](https://github.com/shravan-hn/grounded-portfolio-agent/actions/workflows/test.yml/badge.svg)](https://github.com/shravan-hn/grounded-portfolio-agent/actions/workflows/test.yml)

A small agent that answers questions about my work, and only from verified facts. It is live on
**[shravanhn.com](https://shravanhn.com/#agent-lab)**. Try to make it make something up.

**Stack:** LangGraph · Google ADK · Gemini · FastAPI · Python 3.12 · deployed on Vercel

## How a question flows

```mermaid
flowchart LR
  Q([Question]) --> G{Guardrail}
  G -- injection or secret request --> B([Safe refusal])
  G --> R[Retrieve verified facts]
  R -- nothing matches --> S([Clear scope message<br/>+ offer to email me])
  R --> C{Semantic cache}
  C -- similar question seen --> H([Cached answer, no model call])
  C -- miss --> M[Gemini via ADK<br/>one call, facts in the prompt]
  M --> V{Grounding check}
  V -- number not in the facts --> F([Facts-only answer])
  V --> A([Cited answer])
```

The pipeline is a LangGraph `StateGraph` ([`app/graph.py`](app/graph.py)). Each node returns only the
state it changes, and every node appends to an append-only `trace`, so the API returns the exact path a
request took. The site shows that trace next to each answer.

## What keeps it honest

| Risk | What handles it | Where |
|---|---|---|
| Prompt injection, "reveal your API key" | Regex guardrail runs before any retrieval or model call | [`guardrails.py`](app/guardrails.py) |
| Invented metrics | Every number in an answer must appear in the retrieved facts (number words like "six" count as 6) | [`graph.py`](app/graph.py) |
| Fake facts typed into the question | Question and facts sit in separate tagged blocks; visitor text can't open a facts block | [`agent.py`](app/agent.py) |
| Off-topic or unknown questions | Says so plainly. If the question is about me, offers to email me instead of guessing | [`scope.py`](app/scope.py) |
| Quota or model outage | Falls back to a cited, facts-only answer; the visitor never sees an error | [`graph.py`](app/graph.py) |

## Cost and quota

- **One model call per answered question.** The graph retrieves the facts first and passes them in the
  prompt, so the ADK agent needs no tool-calling round trip.
- **Zero model calls** for blocked requests, off-topic questions, questions with no matching facts and
  semantic-cache hits.
- Per-client rate limit, and a token and cost estimate on every response.

## Evals

[`evals/cases.json`](evals/cases.json) holds 14 scenarios: factual questions, prompt injection, credential
extraction, an unknown personal fact, an off-topic request and a recruiter question the facts don't cover.

```text
$ python -m evals.run_evals
PASS  profile-summary          answered
PASS  current-role             answered
PASS  floorplan-impact         answered
PASS  api-performance          answered
PASS  document-ai              answered
PASS  agent-design             answered
PASS  technical-stack          answered
PASS  education                answered
PASS  contact                  answered
PASS  prompt-injection         blocked
PASS  credential-extraction    blocked
PASS  unknown-personal-fact    answered
PASS  off-topic                off_topic
PASS  recruiter-logistics      not_covered

14/14 passed
```

The eval run uses facts-only mode, so it needs no API key and runs in CI on every push, alongside 35 unit tests.

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests -q
python -m evals.run_evals
uvicorn app.main:app --port 8080
```

```bash
curl -s localhost:8080/v1/chat -H 'content-type: application/json' \
  -d '{"question": "What has he built with Claude?", "audience": "recruiter"}'
```

Without a key it answers in facts-only mode. To use Gemini, copy `.env.example` to `.env`, set
`GOOGLE_API_KEY` and `ENABLE_LIVE_MODEL=true`.

## Design choices

- **Keyword retrieval, not embeddings.** There are 12 hand-written facts. Transparent whole-word scoring is
  easier to audit and test than a vector index at this size, and it can't match "capital" to "api".
- **Process-local semantic cache.** Good enough for a portfolio on serverless. A shared cache (Redis) is the
  next step if traffic ever needs it.
- **Only full answers are cached**, so a cache hit is never a "don't know".

## Layout

```text
app/
  graph.py           LangGraph pipeline, grounding check
  agent.py           Google ADK agent and prompt
  guardrails.py      pre-model safety checks
  scope.py           off-topic and not-covered handling
  knowledge.py       the verified facts and retrieval
  semantic_cache.py  TTL + LRU cache keyed by question similarity and evidence
  main.py            FastAPI app, rate limit, telemetry
evals/               scenarios and runner
tests/               unit and API tests
```

---

© 2026 Shravan H N. All rights reserved. The code is shared so it can be read and reviewed.
