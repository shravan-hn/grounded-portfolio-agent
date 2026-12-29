"""Retrieval-aware semantic response cache with no embedding API dependency.

Each server keeps its own copy and, when Redis is configured, also shares answers through it. Shared answers
are filed under the version of the facts and instructions, so changing those never serves an old answer.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock
from typing import Any

from .limits import shared_store, store_failed
from .observe import CONTENT_VERSION


STOP_WORDS = {
    "was",
    "were",
    "are",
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


# Words that change what is being asked, so "When did he build it?" must not get the answer to "Did he build it?".
DECIDING = {
    "when", "why", "where", "who", "whom", "long", "many", "much", "often", "alone", "not", "never", "without", "only",
    "best", "worst", "first", "last", "next", "before", "after", "currently", "now", "future", "more", "less",
}
# The visitor is telling us about themselves. The answer may use their name or company, so it is never shared.
ABOUT_VISITOR = re.compile(r"\b(i['’]?m|i am|my|mine|we|we['’]re|our|ours|us|call me|name is|this is)\b", re.I)
MIN_SAME_WORDS = 0.6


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


MAX_SHARED = 50  # answers per main fact
_SAVE = """
if redis.call('HLEN', KEYS[1]) >= tonumber(ARGV[4]) then redis.call('DEL', KEYS[1]) end
redis.call('HSET', KEYS[1], ARGV[1], ARGV[2])
redis.call('EXPIRE', KEYS[1], ARGV[3])
return 1
"""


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
        different = query_features ^ entry.features
        if query_score < MIN_SAME_WORDS or any(word in DECIDING or any(c.isdigit() for c in word) for word in different):
            return 0.0
        evidence_score = jaccard(frozenset(query_evidence), frozenset(entry.evidence_ids))
        return min(1.0, (0.7 * query_score) + (0.3 * evidence_score) + 0.15)

    def _shared_key(self, audience: str, evidence_ids: list[str] | tuple[str, ...]) -> str:
        return f"ask:cache:{os.getenv('VERCEL_ENV', 'development')}:{CONTENT_VERSION}:{audience}:{evidence_ids[0]}"

    def _load_shared(self, audience: str, evidence_ids: list[str]) -> None:
        """Copies answers other servers found for these facts into this one."""
        store = shared_store()
        if not store or not evidence_ids:
            return
        try:
            rows = (store.run("HGETALL", self._shared_key(audience, evidence_ids)) or [])[1::2]
        except Exception as error:
            store_failed(error)
            return
        with self._lock:
            known = {(entry.audience, entry.features, entry.evidence_ids) for entry in self._entries.values()}
            for row in rows:
                data = json.loads(row)
                age = time.time() - data["made"]
                features, evidence = frozenset(data["features"]), tuple(data["evidence"])
                if age < self.ttl_seconds and (audience, features, evidence) not in known:
                    self._add(CacheEntry(
                        question="", features=features, audience=audience, evidence_ids=evidence, answer=data["answer"],
                        citations=data["citations"], token_estimate=data["tokens"],
                        created_at=time.monotonic() - age, expires_at=time.monotonic() + self.ttl_seconds - age,
                    ))

    def _save_shared(self, entry: CacheEntry) -> None:
        store = shared_store()
        if not store:
            return
        features = sorted(entry.features)
        field = hashlib.sha256(json.dumps([features, entry.evidence_ids]).encode()).hexdigest()[:16]
        # The question itself is not stored, only its words in order of the alphabet.
        value = json.dumps({"features": features, "evidence": entry.evidence_ids, "answer": entry.answer,
                            "citations": entry.citations, "tokens": entry.token_estimate, "made": time.time()})
        try:
            store.run("EVAL", _SAVE, 1, self._shared_key(entry.audience, entry.evidence_ids), field, value, self.ttl_seconds, MAX_SHARED)
        except Exception as error:
            store_failed(error)

    def get(self, question: str, audience: str, evidence_ids: list[str]) -> CacheHit | None:
        if ABOUT_VISITOR.search(question):
            return None
        hit = self._find(question, audience, evidence_ids)
        if hit is None and evidence_ids and shared_store():
            self._load_shared(audience, evidence_ids)
            hit = self._find(question, audience, evidence_ids)
        with self._lock:
            self.hits += hit is not None
            self.misses += hit is None
        return hit

    def _find(self, question: str, audience: str, evidence_ids: list[str]) -> CacheHit | None:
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
                return None

            entry = self._entries[best_id]
            self._entries.move_to_end(best_id)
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
        if not evidence_ids or ABOUT_VISITOR.search(question):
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
            self._add(entry)
        self._save_shared(entry)

    def _add(self, entry: CacheEntry) -> None:
        """Call with the lock held."""
        self._entries[self._next_id] = entry
        self._next_id += 1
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
