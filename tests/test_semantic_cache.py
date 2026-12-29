import json
import os
import unittest
from unittest.mock import patch

import httpx

from app import limits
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

    def ask(self, saved, asked, other=None):
        cache = SemanticCache()
        save = dict(audience="recruiter", evidence_ids=["pdm"])
        cache.put(question=saved, answer="Saved", citations=[], token_estimate=1, **save)
        return (other or cache).get(question=asked, **save)

    def test_a_different_question_about_the_same_fact_is_not_a_hit(self) -> None:
        self.assertIsNotNone(self.ask("Did he build PDM V2?", "Did Shravan build the PDM V2?"))
        for asked in ("When did he build PDM V2?", "Did he build PDM V2 alone?", "Why did he build PDM V2?", "Did he build PDM V3 in 2019?", "Which cloud runs PDM V2?"):
            with self.subTest(asked):
                self.assertIsNone(self.ask("Did he build PDM V2?", asked))

    def test_an_answer_to_someone_who_introduced_themselves_is_never_reused(self) -> None:
        self.assertIsNone(self.ask("I'm Priya. Did he build PDM V2?", "Did he build PDM V2?"))
        self.assertIsNone(self.ask("Did he build PDM V2?", "We are hiring. Did he build PDM V2?"))
        self.assertIsNotNone(self.ask("Why should I interview Shravan?", "Why should I interview Shravan"))

    def test_servers_share_answers_through_redis_and_survive_without_it(self) -> None:
        saved, up = {}, [True]

        def redis(request):
            if not up[0]:
                return httpx.Response(500)
            name, *rest = json.loads(request.content)
            if name == "EVAL":
                saved.setdefault(rest[2], {})[rest[3]] = rest[4]
                return httpx.Response(200, json={"result": 1})
            return httpx.Response(200, json={"result": [part for pair in saved.get(rest[0], {}).items() for part in pair]})

        store = limits.Redis("https://redis.test", "secret", httpx.MockTransport(redis))
        env = {"KV_REST_API_URL": "https://redis.test", "KV_REST_API_TOKEN": "secret"}
        with patch.dict(os.environ, env), patch.object(limits, "_redis", store), patch.object(limits, "_redis_rests_until", float("-inf")):
            hit = self.ask("Did he build PDM V2?", "Did he build PDM V2?", other=SemanticCache())
            self.assertEqual(hit.answer, "Saved")
            self.assertNotIn("Did he build", json.dumps(saved))
            with patch("app.semantic_cache.CONTENT_VERSION", "newer facts"):
                self.assertIsNone(SemanticCache().get("Did he build PDM V2?", "recruiter", ["pdm"]))
            up[0] = False
            self.assertIsNone(SemanticCache().get("Did he build PDM V2?", "recruiter", ["pdm"]))
            self.assertIsNotNone(self.ask("Did he build PDM V2?", "Did he build PDM V2?"), "each server still has its own copy")


if __name__ == "__main__":
    unittest.main()
