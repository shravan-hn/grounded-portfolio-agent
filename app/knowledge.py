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
        ("shravan", "profile", "summary", "background", "engineer", "hire", "interview", "years"),
        "Shravan is an AI Engineer with 3.5 years of experience building LLM systems and the production platforms they run in. He works across AI agents, document AI, retrieval, evals and backend engineering in Python and TypeScript.",
        "Portfolio · About",
        "#about-section",
    ),
    KnowledgeItem(
        "inhabitr",
        "Current role at Inhabitr",
        ("inhabitr", "current", "role", "work", "experience", "pdm", "netsuite", "hubspot", "docusign", "quote", "platform"),
        "At Inhabitr (January 2025 to present), Shravan built PDM V2, the company's quoting and sales-order platform, end to end with NestJS, Next.js and PostgreSQL. Sales and operations run the whole deal-to-order flow in it, for a catalog of thousands of products: HubSpot deal, quote, DocuSign agreement and NetSuite sales order.",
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
        "Shravan built Agentic Spec Review at Inhabitr: users correct extracted spec data in plain English, the agent proposes schema-validated edits shown as previews, and nothing is saved until the user approves.",
        "Projects · Agentic Spec Review",
        "#projects-section",
    ),
    KnowledgeItem(
        "semantic-search",
        "Semantic product search",
        ("search", "semantic", "embedding", "vector", "pgvector", "rag", "retrieval", "sku", "openai"),
        "Shravan built semantic product search at Inhabitr with OpenAI embeddings stored in pgvector. A gpt-4o-mini query parser turns natural-language queries into structured filters, combined with hard filters and exact-SKU priority, so the sales team finds products without knowing SKUs.",
        "Projects · Semantic product search",
        "#projects-section",
    ),
    KnowledgeItem(
        "ai-rebuild",
        "AI-native rebuild of PDM",
        ("mcp", "rebuild", "claude", "native", "tool", "approval", "agent"),
        "Shravan proposed and shaped the AI-native rebuild of PDM: a chat-first Claude agent and MCP server built on PDM V2's business logic, with human approval before any external action and evals on every change.",
        "Experience · Inhabitr",
        "#experience-section",
    ),
    KnowledgeItem(
        "agent-engineering",
        "How this portfolio agent works",
        ("portfolio", "langgraph", "graph", "guardrail", "hallucinat", "grounding", "avoid", "making", "evaluation", "eval", "gemini", "google", "adk", "cache"),
        "This portfolio agent, Ask Shravan, is a LangGraph state graph. A guardrail blocks prompt injection and secret requests, retrieval finds verified facts, a semantic cache skips repeat model calls, Gemini via Google ADK writes the answer, and a grounding check rejects any number that is not in the facts. Every factual answer is cited. When the facts do not cover a question, it says so and offers to email Shravan instead of guessing. 14 evaluation scenarios cover it.",
        "Projects · Ask Shravan",
        "#agent-lab",
    ),
    KnowledgeItem(
        "stack",
        "Technical stack",
        ("stack", "skills", "technologies", "tools", "python", "typescript", "nestjs", "fastapi", "docker", "aws", "langchain"),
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
