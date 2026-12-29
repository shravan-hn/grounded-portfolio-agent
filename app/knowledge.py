"""Small, auditable knowledge base used by the portfolio retrieval tool."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class KnowledgeItem:
    item_id: str
    title: str
    keywords: tuple[str, ...]
    content: str
    source: str
    href: str


KNOWLEDGE: tuple[KnowledgeItem, ...] = (
    KnowledgeItem(
        "profile",
        "Professional profile",
        ("shravan", "profile", "summary", "background", "engineer", "years", "title", "position", "job", "current", "now"),
        "Shravan is an AI Engineer with 3.5 years of experience building LLM systems and the production platforms they run in. His current job is Software Developer (AI & Backend Systems) at Inhabitr, since January 2025. Before that he was Software Engineer (AI Systems) at ContentEase.AI. He works across AI agents, document AI, retrieval, evals and backend engineering in Python and TypeScript.",
        "Portfolio · About",
        "#about-section",
    ),
    KnowledgeItem(
        "why-interview",
        "Why interview Shravan",
        ("why", "hire", "hiring", "interview", "strength", "strongest", "stand", "fit", "candidate", "impact", "achievement"),
        "Three reasons to interview Shravan for an AI role. He ships AI into real business workflows: a document AI pipeline he co-built at Inhabitr cut a hotel spec book from 4 to 7 hours of manual entry to about 3 minutes plus a human review of about 30 minutes. He measures it: he built the evaluation scorer that checks prompt and model changes before release. And he builds the systems around the AI: he built PDM V2, Inhabitr's quoting and sales-order platform, end to end.",
        "Portfolio · Highlights",
        "#about-section",
    ),
    KnowledgeItem(
        "challenge",
        "Engineering challenges in Spec Review",
        ("challenge", "hardest", "difficult", "problem", "toughest", "tricky", "obstacle", "solved"),
        "One engineering challenge Shravan solved was making an AI agent safe to edit real product data, in Agentic Spec Review at Inhabitr. The model only returns a plan and code applies it, so it cannot write invented values. If someone edits the data after a preview was made, the stale preview is rejected, and approving twice does not write twice.",
        "Projects · Agentic Spec Review",
        "#projects-section",
    ),
    KnowledgeItem(
        "inhabitr",
        "Current role at Inhabitr",
        ("inhabitr", "current", "role", "work", "experience", "pdm", "netsuite", "hubspot", "docusign", "quote", "platform", "production"),
        "At Inhabitr (January 2025 to present), Shravan works as a Software Developer (AI & Backend Systems). He built PDM V2, the company's quoting and sales-order platform, end to end and in production, with NestJS, Next.js and PostgreSQL. Sales and operations run the whole deal-to-order flow in it, for a catalog of thousands of products: HubSpot deal, quote, DocuSign agreement and NetSuite sales order.",
        "Experience · Inhabitr",
        "#experience-section",
    ),
    KnowledgeItem(
        "contentease",
        "Applied AI at ContentEase.AI",
        ("contentease", "computer vision", "yolo", "floorplan", "pip", "fastapi", "accuracy", "chrome", "extension"),
        "At ContentEase.AI (June 2023 to December 2024), Shravan developed a Property Improvement Plan system that extracted furniture from PDF floorplans. The pipeline used YOLOv8 and attribute prediction models, reduced manual effort by 80%, and achieved more than 85% detection accuracy. He also built an LLM-powered Chrome extension with LangChain and OpenAI GPT APIs.",
        "Experience · ContentEase.AI",
        "#experience-section",
    ),
    KnowledgeItem(
        "performance",
        "Backend performance",
        ("performance", "latency", "api", "database", "postgresql", "optimization", "async", "query", "indexing", "faster", "speed"),
        "At ContentEase.AI, working for Inhabitr when it was a client, Shravan cut a key API's response time from six seconds to under one second with query optimization and indexing. He also used asynchronous inference to cut an LLM feature's processing time by 50%.",
        "Experience · Outcomes",
        "#experience-section",
    ),
    KnowledgeItem(
        "spec-extraction",
        "Spec extraction with Claude",
        ("spec", "pdf", "document", "extraction", "llm", "pipeline", "claude", "bedrock", "anthropic", "scorer", "structured"),
        "At Inhabitr, Shravan co-built a document AI pipeline that turns hotel furniture specification PDFs into ready-to-import product sheets, using Claude on AWS Bedrock with structured output and Celery and Redis workers. He built its evaluation scorer, which measures item recall, precision and per-field accuracy against ground truth, so every prompt or model change is measured before release. A complete hotel spec book used to take 4 to 7 hours of manual entry; with the pipeline it takes about 3 minutes, plus a human review of about 30 minutes.",
        "Projects · Spec extraction with Claude",
        "#projects-section",
    ),
    KnowledgeItem(
        "spec-review",
        "Agentic Spec Review",
        ("review", "agentic", "chat", "correction", "approval", "human", "loop", "preview", "schema"),
        "Shravan built Agentic Spec Review at Inhabitr: users correct extracted spec data in plain English, the agent proposes schema-validated edits shown as previews, and nothing is saved until the user approves. The same service also has an MCP server he built.",
        "Projects · Agentic Spec Review",
        "#projects-section",
    ),
    KnowledgeItem(
        "semantic-search",
        "Semantic product search",
        ("search", "semantic", "embedding", "vector", "pgvector", "rag", "retrieval", "sku", "openai"),
        "Shravan built semantic product search for PDM V2, the platform Inhabitr runs in production, with OpenAI embeddings stored in pgvector. A gpt-4o-mini query parser turns natural-language queries into structured filters, combined with hard filters and exact-SKU priority, so the sales team finds products without knowing SKUs.",
        "Projects · Semantic product search",
        "#projects-section",
    ),
    KnowledgeItem(
        "spec-review-mcp",
        "MCP server for Spec Review",
        ("mcp", "server", "claude", "tool", "protocol", "agent"),
        "Shravan built an MCP server for Agentic Spec Review at Inhabitr. It runs on the same service layer as the web API, so an AI client gets the same ownership and approval checks as a person using the review screen. The agent itself uses Claude on AWS Bedrock, and its only tool creates a preview, so it cannot save anything on its own.",
        "Projects · Agentic Spec Review",
        "#projects-section",
    ),
    KnowledgeItem(
        "agent-engineering",
        "How this portfolio agent works",
        ("portfolio", "langgraph", "graph", "guardrail", "hallucinat", "grounding", "avoid", "making", "evaluation", "eval", "gemini", "google", "adk", "cache", "running", "langfuse", "trace", "monitor"),
        "This portfolio agent, Ask Shravan, is a LangGraph state graph. A guardrail blocks prompt injection and secret requests, retrieval finds verified facts, a semantic cache skips repeat model calls, Gemini via Google ADK writes the answer, and a grounding check rejects any number that is not in the facts. Every factual answer is cited. When the facts do not cover a question, it says so and offers to email Shravan instead of guessing. 19 evaluation scenarios cover it, and every answer is logged in Langfuse so wrong ones can be found and fixed.",
        "Projects · Ask Shravan",
        "#agent-lab",
    ),
    KnowledgeItem(
        "call-demo",
        "Join a call with my AI",
        ("call", "demo", "voice", "whisper", "coffee", "meet", "investigat", "mystery", "game", "tab", "screen", "break"),
        "Join a call with my AI is a personal project on this site. A visitor talks or types to the AI and can play two games. In Revenue mystery, the visitor owns an invented coffee company whose revenue fell, and the AI searches its database for the cause and suggests a fix. In Try to break it, the visitor tries to make the AI delete orders, reveal a salary or overspend. The AI runs read-only SQL behind a parser and database permissions, links every figure to its query, and drafts actions that only a person can approve with a click. Visitors choose how it hears them: Whisper on Groq with Gemini as backup, the browser's own speech recognition, or Whisper running on their device, which keeps the audio private.",
        "Projects · Join a call",
        "/meet",
    ),
    KnowledgeItem(
        "models",
        "Models behind this site",
        ("model", "llm", "chatgpt", "gemini", "whisper", "groq", "orpheus", "speech", "voice", "powered", "powering"),
        "The AI on this site, in both the chat and the call, answers with Gemini 3.5 Flash-Lite. On the call, speech is turned into text by Whisper large-v3 on Groq, with Gemini as the backup. It speaks with Orpheus, also on Groq, and if that is busy it uses the voice built into the visitor's browser. When Gemini is busy, the site shows prepared answers and says so. In his own work, Shravan uses Claude on AWS Bedrock, OpenAI and Gemini.",
        "Projects · Join a call",
        "/meet",
    ),
    KnowledgeItem(
        "fair-use",
        "Limits, cache and tracing on this site",
        ("limit", "limits", "quota", "budget", "token", "tokens", "cache", "cached", "caching", "langfuse", "tracing", "trace", "logged", "logging"),
        "Shravan built fair-use limits and caching into this site's AI, so one visitor can't use up the live answers for everyone. Each visitor gets the same share of model tokens by the minute and by the day, counted in Redis so every server agrees. An estimate is held before each model call and corrected with the real count. When a share is used up, the chat answers from saved facts and the call still offers its suggested questions. Answers to similar standalone questions are reused from a cache for up to an hour. Questions and answers are traced in Langfuse, and visitors can rate them.",
        "Portfolio · How I check it",
        "#quality",
    ),
    KnowledgeItem(
        "stack",
        "Technical stack",
        ("stack", "skills", "technologies", "tools", "python", "typescript", "nestjs", "fastapi", "docker", "aws", "langchain", "model", "llm"),
        "Shravan works with Claude on AWS Bedrock, OpenAI, Gemini via Google ADK, LangGraph, LangChain, MCP, tool calling, pgvector, Python, TypeScript, FastAPI, NestJS, Next.js, PostgreSQL, Redis, Celery, Docker and AWS.",
        "Portfolio · Skills",
        "#about-section",
    ),
    KnowledgeItem(
        "education",
        "Education and credentials",
        ("education", "degree", "college", "university", "cgpa", "study", "ieee", "publication", "paper", "research", "certification", "course"),
        "Shravan earned a B.E. in Computer Science from SJB Institute of Technology, Bangalore, under VTU, with a CGPA of 8.44. He published a paper on coffee leaf disease detection with DenseNet-264 and SLIC segmentation at IEEE UPCON 2023, reaching 97.17% accuracy. He completed a credit-linked Data Science program from IIT Guwahati and Supervised Machine Learning from DeepLearning.AI and Stanford.",
        "Portfolio · Education",
        "#education-section",
    ),
    KnowledgeItem(
        "availability",
        "Notice period",
        ("notice", "availability", "joining", "start", "soon"),
        "Shravan's notice period is one month. He agrees the exact start date himself, by email.",
        "Portfolio · Contact",
        "#contact-section",
    ),
    KnowledgeItem(
        "contact",
        "Contact and opportunities",
        ("contact", "email", "linkedin", "opportunity", "available", "location", "relocation", "remote", "reach"),
        "Shravan is based in Bengaluru and open to AI Engineer roles, including relocation or remote. His email is shravannrpura@gmail.com and his LinkedIn is linkedin.com/in/shravan-h-n.",
        "Portfolio · Contact",
        "#contact-section",
    ),
)


def _tokens(value: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9+.#]+", value.lower()) if len(token) > 2}


def _matches(token: str, keyword: str) -> bool:
    """Whole-word or prefix matching, so "apis" finds "api" but "capital" does not.

    Mirrored in src/components/AgentLab.js for the in-browser fallback.
    """
    if token == keyword or token.startswith(keyword) or (len(token) >= 4 and keyword.startswith(token)):
        return True
    # Long keywords may still sit inside a compound word ("pgvector" in "pgvector-based").
    return len(keyword) >= 5 and keyword in token


def about_him() -> list[dict[str, object]]:
    """The profile alone: enough to hold a conversation when no fact matches what was said."""
    return [asdict(item) for item in KNOWLEDGE if item.item_id == "profile"]


def retrieve(query: str, limit: int = 3) -> list[dict[str, object]]:
    """Return the most relevant verified facts using transparent keyword scoring."""
    query_tokens = _tokens(query)
    scored: list[tuple[int, KnowledgeItem]] = []
    for item in KNOWLEDGE:
        score = sum(
            1
            for keyword in item.keywords
            if any(_matches(token, keyword) for token in query_tokens)
        )
        if score:
            scored.append((score, item))

    scored.sort(key=lambda pair: (-pair[0], pair[1].item_id))
    selected = [item for _, item in scored[:limit]]
    return [asdict(item) for item in selected]
