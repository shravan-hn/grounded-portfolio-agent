import json
import os
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from app import metrics, observe
from app.main import app

KEYS = {"LANGFUSE_PUBLIC_KEY": "pk-lf-test", "LANGFUSE_SECRET_KEY": "sk-lf-test"}


class MetricsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.asked, self.answers, self.ratings, self.status = [], 40, 12, 200
        metrics._saved = None
        observe._client = httpx.Client(base_url="https://langfuse.test", transport=httpx.MockTransport(self.reply))
        self.addCleanup(setattr, observe, "_client", None)
        self.addCleanup(setattr, metrics, "_saved", None)
        self.http = TestClient(app)

    def reply(self, request):
        query = json.loads(request.url.params["query"])
        self.asked.append(query)
        if query["view"] == "scores-boolean":
            row = {"count_count": self.ratings, "avg_value": 0.75}
        else:
            row = {"count_count": str(self.answers), "p50_latency": 884.4}
        return httpx.Response(self.status, json={"data": [row]})

    def read(self, **keys):
        with patch.dict(os.environ, {**KEYS, **keys}):
            return self.http.get("/metrics")

    def test_totals_are_read_once_and_only_from_the_public_site(self) -> None:
        first = self.read()
        self.assertEqual(self.read().json(), first.json())
        self.assertEqual(first.json(), {"available": True, "days": 30, "answers": 40, "queries": 40, "ratings": 12, "medianMs": 884, "ratedRight": 75})
        self.assertEqual(len(self.asked), 3)
        self.assertTrue(all({"column": "environment", "operator": "=", "value": "production", "type": "string"} in query["filters"] for query in self.asked))
        self.assertIn("s-maxage=3600", first.headers["cache-control"])

    def test_small_numbers_are_not_shown_off(self) -> None:
        self.ratings = 9
        self.assertIsNone(self.read().json()["ratedRight"])
        self.answers, metrics._saved = 19, None
        self.assertFalse(self.read().json()["available"])

    def test_an_outage_or_missing_keys_hides_the_totals(self) -> None:
        self.assertEqual(self.read(LANGFUSE_SECRET_KEY="").json(), {"available": False})
        self.status = 500
        self.assertEqual(self.read().json(), {"available": False})
        self.read()
        self.assertEqual(len(self.asked), 1, "waits before trying again")


if __name__ == "__main__":
    unittest.main()
