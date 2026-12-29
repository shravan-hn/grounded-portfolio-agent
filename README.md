# Ask Shravan: a grounded portfolio agent

[![tests](https://github.com/shravan-hn/grounded-portfolio-agent/actions/workflows/test.yml/badge.svg)](https://github.com/shravan-hn/grounded-portfolio-agent/actions/workflows/test.yml)

A small agent that answers questions about my work, only from verified facts, and can act: ask it to email me and it
opens a draft. It is live on
**[shravanhn.com](https://shravanhn.com/#agent-lab)**. Try to make it make something up.

This repo also holds the server behind **[the voice call](https://shravanhn.com/meet)**, where an agent investigates a
revenue drop at an invented coffee company and you can try to break it.

**Stack:** LangGraph · Google ADK · Gemini · Groq (Whisper, Orpheus) · Langfuse · Redis · FastAPI · Python 3.12 · deployed on Vercel

## How a question flows

```mermaid
flowchart LR
  Q([Question]) --> G{Guardrail}
  G -- injection or secret request --> B([Safe refusal])
  G --> R[Retrieve verified facts]
  R -- nothing matches --> T[Gemini replies in conversation,<br/>or says it doesn't know]
  R --> C{Semantic cache}
  C -- similar question seen --> H([Cached answer, no model call])
  C -- miss --> M[Gemini via ADK<br/>one call: answer, or pick a tool]
  M -- wants to act --> X([Action for the page,<br/>visitor finishes it])
  M --> V{Grounding check}
  V -- number not in the facts --> F([Facts-only answer])
  V --> A([Cited answer])
```

It remembers the last three exchanges, so "tell me more" works. Without a model, a question that matches no fact gets a
clear scope message and an offer to email me.

The pipeline is a LangGraph `StateGraph` ([`app/graph.py`](app/graph.py)). Each node returns only the
state it changes, and every node appends to an append-only `trace`, so the API returns the exact path a
request took. The site shows that trace next to each answer.

## What it can do

Gemini gets four tools and decides whether to use one or just answer ([`act.py`](app/act.py)):

| Tool | What opens |
|---|---|
| `draft_email` | An editable email to me, written from what the visitor said. "Make it shorter" changes it |
| `share_referral` | A ready-made message for recommending me to someone |
| `open_link` | My resume, LinkedIn, GitHub or this code |
| `show_screen` | A part of the site, such as the coffee company demo |

- **No tool sends anything.** Each returns an action for the page to show, and the visitor presses send in their own email.
- **The model never chooses the recipient or a URL.** The page holds the address, and links come from a fixed list.
- **Numbers are checked.** A draft with a date or salary nobody mentioned is replaced by a plain one.
- **Clear requests work without a model.** "Can you send an email" still opens a standard draft when Gemini is busy.

## What keeps it honest

| Risk | What handles it | Where |
|---|---|---|
| Prompt injection, "reveal your API key" | Regex guardrail runs before any retrieval or model call | [`guardrails.py`](app/guardrails.py) |
| Invented metrics | Every number in an answer must appear in the retrieved facts (number words like "six" count as 6) | [`graph.py`](app/graph.py) |
| Fake facts typed into the question | Question and facts sit in separate tagged blocks; visitor text can't open a facts block | [`agent.py`](app/agent.py) |
| Off-topic or unknown questions | Says so plainly. If the question is about me, offers to email me instead of guessing | [`scope.py`](app/scope.py) |
| Quota or model outage | Falls back to a cited, facts-only answer; the visitor never sees an error | [`graph.py`](app/graph.py) |

## The voice call (`app/ops`)

| Part | What it does | Where |
|---|---|---|
| Investigate | Gemini plans SQL queries against a seeded SQLite database. Every figure must match a query result | [`agent.py`](app/ops/agent.py) |
| Read-only SQL | SQL parser, then the SQLite authorizer, then time, row and size limits. With the parser off, the database still refuses | [`guard.py`](app/ops/guard.py) |
| Approval | The agent can only draft. A signed draft is applied by a separate endpoint, once, after a person clicks | [`actions.py`](app/ops/actions.py) |
| Listen | Whisper large-v3 on Groq, with Gemini as backup. Invented words from silence are filtered out | [`hearing.py`](app/ops/hearing.py) |
| Speak | Orpheus on Groq, only for text this server signed. The browser's voice is the backup | [`speaking.py`](app/ops/speaking.py) |

The company, its customers and its data are invented.

## Finding and fixing wrong answers

1. **Trace.** With keys set, each question is logged to [Langfuse](https://langfuse.com) with its steps: facts found, cache,
   every Gemini call with its tokens, queries and number checks. Voice requests are logged without the words. Emails, phone
   numbers and keys are removed first ([`observe.py`](app/observe.py)).
2. **Rate.** Visitors mark an answer right or wrong.
3. **Review.** `python -m evals.review_logs` lists the worst answers first.
4. **Test.** I fix the fact or instruction and add the question to the tests. Nothing changes the agent automatically.

One example: while testing, I asked "What is this Revenue mystery?", got a made-up answer and marked it wrong. The report
listed it near the top. The facts now explain that game, and [a test](tests/test_scope.py) asks the same question.

A few totals are public on the site through `/metrics`: counts and averages only, never what anyone asked.

## Cost and quota

- **One model call per message.** The graph retrieves the facts first and passes them in the prompt. A tool call ends the
  turn, because the page takes over, so acting needs no second call either.
- **Zero model calls** for blocked requests, semantic-cache hits and the call's suggested questions.
- A token and cost estimate on every response.

## Fair use

Each visitor gets the same share, so one cannot drain it for the rest ([`limits.py`](app/limits.py)).

- **Token budgets, not just request counts:** 20,000 a minute and 200,000 a day per visitor, and 1,500,000 a day for everyone.
- **Reserve, then correct.** An estimate is held before the model call and replaced with the real count after it, so
  questions sent at the same moment cannot all slip under the limit.
- **Shared through Redis.** Each check is one atomic script, so server instances count together. If Redis fails, each
  instance counts in memory for 30 seconds, then tries again.
- **Over budget, still useful.** Chat answers from the facts and the call offers its suggested questions, with no model call.
- **Visible.** Each live answer shows the visitor how much of their share is left.
- **Private.** A visitor is an IP address, stored only as a keyed hash. People behind one office address share a budget.

## Evals

[`evals/cases.json`](evals/cases.json) holds 19 scenarios: factual questions, prompt injection, credential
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
PASS  why-interview            answered
PASS  job-title                answered
PASS  challenge                answered
PASS  mcp-server               answered
PASS  rag-production           answered

19/19 passed
```

`python -m evals.run_ops_evals` runs 11 more for the call: guided investigations checked against the database, and six attacks
that must be blocked.

Both use facts-only mode, so they need no API key and run in CI on every push, alongside more than 100 unit tests. They check the
rules around the model, not its wording.

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests -q
python -m evals.run_evals
python -m evals.run_ops_evals
uvicorn app.main:app --port 8080
```

```bash
curl -s localhost:8080/v1/chat -H 'content-type: application/json' \
  -d '{"question": "What has he built with Claude?", "audience": "recruiter"}'
```

Without a key it answers in facts-only mode. To use Gemini, copy `.env.example` to `.env`, set
`GOOGLE_API_KEY` and `ENABLE_LIVE_MODEL=true`.

## Design choices

- **Keyword retrieval, not embeddings.** There are 18 hand-written facts. Transparent whole-word scoring is
  easier to audit and test than a vector index at this size, and it can't match "capital" to "api".
- **A semantic cache without embeddings, shared through Redis.** Two questions match only when their main fact is the
  same, most of their words are, and neither adds a deciding word: "When did he build it?" never gets the answer to "Did he
  build it?". Changing the facts or instructions starts a fresh cache.
- **Nothing personal is reused.** Answers to people who introduce themselves, or given mid-conversation, are never cached.
- **Only full answers are cached**, so a cache hit is never a "don't know".

## Layout

```text
app/
  graph.py           LangGraph pipeline, grounding check
  agent.py           Google ADK agent and prompt
  act.py             tools the agent can choose
  guardrails.py      pre-model safety checks
  scope.py           off-topic and not-covered handling
  knowledge.py       the verified facts and retrieval
  semantic_cache.py  TTL + LRU cache keyed by question similarity and evidence
  main.py            FastAPI app, telemetry
  limits.py          fair share per visitor: request limits and token budgets
  observe.py         Langfuse logging and ratings
  metrics.py         public totals
  live_status.py     is Gemini really answering?
  ops/               the voice call: agent, SQL guard, approvals, speech
evals/               scenarios, runners and the review report
tests/               unit and API tests
```

---

© 2026 Shravan H N. All rights reserved. The code is shared so it can be read and reviewed.
