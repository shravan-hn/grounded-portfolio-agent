"""Retrieval-aware semantic response cache with no embedding API dependency."""

from __future__ import annotations

import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock
from typing import Any


STOP_WORDS = {
    "about",
    "and",
    "can",
    "did",
    "does",
    "for",
    "from",
    "has",
    "have",
    "how",
    "his",
    "me",
    "shravan",
    "tell",
    "the",
    "what",
    "which",
    "with",
}

ALIASES = {
    "accelerate": "performance",
    "accelerated": "performance",
    "faster": "performance",
    "improve": "performance",
    "improved": "performance",
    "improvement": "performance",
    "latency": "performance",
    "optimize": "performance",
    "optimized": "performance",
    "optimization": "performance",
    "speed": "performance",
    "agentic": "agent",
    "adk": "agent",
    "gemini": "agent",
    "guardrails": "safety",
    "guardrail": "safety",
    "eval": "evaluation",
    "evals": "evaluation",
    "pdf": "document",
    "spec": "document",
    "specification": "document",
    "floorplan": "vision",
    "furniture": "vision",
    "yolo": "vision",
    "technologies": "stack",
    "technology": "stack",
    "skills": "stack",
    "college": "education",
    "degree": "education",
    "remote": "availability",
    "relocation": "availability",
}


def semantic_features(question: str) -> frozenset[str]:
    """Map common paraphrases to stable domain concepts."""

    tokens = re.findall(r"[a-z0-9+.#]+", question.lower())
    return frozenset(
        ALIASES.get(token, token)
        for token in tokens
        if len(token) > 2 and token not in STOP_WORDS
    )


def jaccard(left: set[str] | frozenset[str], right: set[str] | frozenset[str]) -> float:
    if not left and not right:
        return 1.0
    union = left | right
    return len(left & right) / len(union) if union else 0.0


@dataclass(frozen=True)
class CacheHit:
    answer: str
    citations: list[dict[str, str]]
    similarity: float
    token_estimate: int
    age_seconds: int


@dataclass
class CacheEntry:
    question: str
    features: frozenset[str]
    audience: str
    evidence_ids: tuple[str, ...]
    answer: str
    citations: list[dict[str, str]]
    token_estimate: int
    created_at: float
    expires_at: float


class SemanticCache:
    """Thread-safe TTL/LRU cache tuned for a small, grounded portfolio domain."""

    def __init__(self, max_entries: int = 256, ttl_seconds: int = 3600, threshold: float = 0.62):
        self.max_entries = max(1, max_entries)
        self.ttl_seconds = max(1, ttl_seconds)
        self.threshold = min(1.0, max(0.0, threshold))
        self._entries: OrderedDict[int, CacheEntry] = OrderedDict()
        self._next_id = 1
        self._lock = RLock()
        self.hits = 0
        self.misses = 0

    def _prune(self, now: float) -> None:
        expired = [entry_id for entry_id, entry in self._entries.items() if entry.expires_at <= now]
        for entry_id in expired:
            self._entries.pop(entry_id, None)

    @staticmethod
    def _similarity(
        query_features: frozenset[str],
        query_evidence: tuple[str, ...],
        entry: CacheEntry,
    ) -> float:
        if not query_evidence or not entry.evidence_ids:
            return 0.0
        if query_evidence[0] != entry.evidence_ids[0]:
            return 0.0

        query_score = jaccard(query_features, entry.features)
        evidence_score = jaccard(frozenset(query_evidence), frozenset(entry.evidence_ids))
        return min(1.0, (0.7 * query_score) + (0.3 * evidence_score) + 0.15)

    def get(self, question: str, audience: str, evidence_ids: list[str]) -> CacheHit | None:
        now = time.monotonic()
        query_features = semantic_features(question)
        query_evidence = tuple(evidence_ids)

        with self._lock:
            self._prune(now)
            best_id: int | None = None
            best_score = 0.0
            for entry_id, entry in self._entries.items():
                if entry.audience != audience:
                    continue
                score = self._similarity(query_features, query_evidence, entry)
                if score > best_score:
                    best_id = entry_id
                    best_score = score

            if best_id is None or best_score < self.threshold:
                self.misses += 1
                return None

            entry = self._entries[best_id]
            self._entries.move_to_end(best_id)
            self.hits += 1
            return CacheHit(
                answer=entry.answer,
                citations=[dict(citation) for citation in entry.citations],
                similarity=best_score,
                token_estimate=entry.token_estimate,
                age_seconds=max(0, round(now - entry.created_at)),
            )

    def put(
        self,
        question: str,
        audience: str,
        evidence_ids: list[str],
        answer: str,
        citations: list[dict[str, str]],
        token_estimate: int,
    ) -> None:
        if not evidence_ids:
            return
        now = time.monotonic()
        entry = CacheEntry(
            question=question,
            features=semantic_features(question),
            audience=audience,
            evidence_ids=tuple(evidence_ids),
            answer=answer,
            citations=[dict(citation) for citation in citations],
            token_estimate=max(0, token_estimate),
            created_at=now,
            expires_at=now + self.ttl_seconds,
        )

        with self._lock:
            self._prune(now)
            entry_id = self._next_id
            self._next_id += 1
            self._entries[entry_id] = entry
            self._entries.move_to_end(entry_id)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.hits = 0
            self.misses = 0

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "hits": self.hits,
                "misses": self.misses,
                "ttl_seconds": self.ttl_seconds,
                "threshold": self.threshold,
            }
