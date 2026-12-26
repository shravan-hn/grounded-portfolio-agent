import json
import os
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from app import observe
from app.main import app, request_windows
from app.ops.actions import new_state
from evals.review_logs import rank, report

KEYS = {"LANGFUSE_PUBLIC_KEY": "pk-lf-test", "LANGFUSE_SECRET_KEY": "sk-lf-test"}


def attributes(span):
    return {item["key"]: item["value"] for item in span["attributes"]}


class ObserveTests(unittest.TestCase):
    def setUp(self) -> None:
        request_windows.clear()
        self.sent, self.status = [], 200
        observe._paused_until = 0.0
        observe._client = httpx.Client(base_url="https://langfuse.test", transport=httpx.MockTransport(self.receive))
        self.addCleanup(setattr, observe, "_client", None)
        self.addCleanup(setattr, observe, "_paused_until", 0.0)
        self.http = TestClient(app)

    def receive(self, request):
        self.sent.append((request.url.path, json.loads(request.content)))
        return httpx.Response(self.status, json={})

    def spans(self, index=0):
        return self.sent[index][1]["resourceSpans"][0]["scopeSpans"][0]["spans"]

    def test_off_without_keys(self) -> None:
        with patch.dict(os.environ, {key: "" for key in KEYS}):
            reply = self.http.post("/v1/chat", json={"question": "What salary does he expect?"}).json()
            self.assertFalse(self.http.get("/live-status").json()["logging"])
        self.assertEqual((reply["trace"], self.sent), ("", []))

    def test_a_chat_answer_is_logged_and_can_be_rated(self) -> None:
        with patch.dict(os.environ, KEYS):
            reply = self.http.post("/v1/chat", json={"question": "What salary does he expect?", "visit": "ab" * 16}).json()
            rated = self.http.post("/v1/feedback", json={"trace": reply["trace"], "helpful": False, "comment": "Mail me at a@b.com"}).json()
        [span] = self.spans()
        found = attributes(span)
        self.assertEqual((span["traceId"], span["name"]), (reply["trace"], "chat"))
        self.assertEqual(found["langfuse.observation.input"]["stringValue"], "What salary does he expect?")
        self.assertEqual(found["langfuse.observation.metadata.flags"]["stringValue"], "not_covered")
        self.assertEqual(found["session.id"]["stringValue"], "ab" * 16)
        self.assertTrue(rated["saved"])
        path, [score] = self.sent[1]
        self.assertEqual((path, score["traceId"], score["value"], score["comment"]), ("/api/public/scores", reply["trace"], 0, "Mail me at [email]"))

    def test_a_call_is_logged_with_its_queries(self) -> None:
        with patch.dict(os.environ, KEYS):
            text = self.http.post("/ops/run", json={"question": "Which customers were affected?", "guided": "who", "state": new_state()}).text
        done = json.loads(text.splitlines()[-1])
        root, *steps = self.spans()
        self.assertEqual(done["trace"], root["traceId"])
        self.assertEqual(len(steps), done["queries"])
        self.assertTrue(all(step["parentSpanId"] == root["spanId"] for step in steps))
        self.assertIn("SELECT", attributes(steps[0])["langfuse.observation.input"]["stringValue"])

    def test_an_outage_never_reaches_the_visitor_and_pauses_logging(self) -> None:
        self.status = 500
        with patch.dict(os.environ, KEYS):
            for _ in range(2):
                self.assertEqual(self.http.post("/v1/chat", json={"question": "Where did Shravan study?"}).status_code, 200)
        self.assertEqual(len(self.sent), 1)

    def test_private_details_are_removed_but_figures_stay(self) -> None:
        self.assertEqual(observe.redact("Call +91 98765 43210 or a.b@c.co.in, key gsk_abcdefghijklmnop1234"), "Call [phone] or [email], key [key]")
        for text in ("Revenue was $34,912 in 2026-11", "ordered 2026-11-01, received 2026-11-17", "1,809 orders and 8.44"):
            self.assertEqual(observe.redact(text), text)

    def test_bad_trace_ids_are_refused(self) -> None:
        self.assertEqual(self.http.post("/v1/feedback", json={"trace": "x", "helpful": True}).status_code, 422)


class ReviewTests(unittest.TestCase):
    def test_worst_first_repeats_grouped_and_good_answers_left_out(self) -> None:
        def row(trace, question, flags=""):
            return {"traceId": trace, "name": "chat", "input": question, "output": "An answer", "metadata": {"flags": flags}}

        answers = [row("1", "Notice period?", "not_covered"), row("2", "notice period", "not_covered"), row("3", "Who cancelled most?"), row("4", "Good one")]
        ratings = {"3": {"value": False, "comment": "It is a tie"}, "4": {"value": True}}
        problems = rank(answers, ratings)
        self.assertEqual([(item["question"], item["times"]) for item in problems], [("Who cancelled most?", 1), ("Notice period?", 2)])
        text = report(problems, 4, 1, 1, 7)
        self.assertIn("It is a tie", text)
        self.assertNotIn("Good one", text)
