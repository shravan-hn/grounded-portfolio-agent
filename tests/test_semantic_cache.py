import unittest

from app.semantic_cache import SemanticCache, semantic_features


class SemanticCacheTests(unittest.TestCase):
    def test_paraphrases_share_canonical_features(self) -> None:
        first = semantic_features("How did Shravan improve API performance?")
        second = semantic_features("How did he optimize backend API latency?")
        self.assertIn("performance", first)
        self.assertIn("performance", second)
        self.assertIn("api", first & second)

    def test_cache_requires_matching_audience(self) -> None:
        cache = SemanticCache(threshold=0.5)
        cache.put(
            question="Explain API performance improvements",
            audience="engineer",
            evidence_ids=["performance"],
            answer="Grounded answer",
            citations=[{"title": "Performance", "href": "#experience-section"}],
            token_estimate=80,
        )
        self.assertIsNone(
            cache.get(
                question="How was API latency optimized?",
                audience="recruiter",
                evidence_ids=["performance"],
            )
        )

    def test_cache_returns_token_savings(self) -> None:
        cache = SemanticCache(threshold=0.5)
        cache.put(
            question="How did he improve API performance?",
            audience="engineer",
            evidence_ids=["performance", "stack"],
            answer="Grounded answer",
            citations=[{"title": "Performance", "href": "#experience-section"}],
            token_estimate=120,
        )
        hit = cache.get(
            question="How was backend API latency optimized?",
            audience="engineer",
            evidence_ids=["performance", "stack"],
        )
        self.assertIsNotNone(hit)
        self.assertEqual(hit.token_estimate, 120)
        self.assertGreaterEqual(hit.similarity, 0.5)


if __name__ == "__main__":
    unittest.main()
