import asyncio
import json
import os
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from starlette.requests import Request

from app import limits
from app.main import MAX_REQUESTS_PER_MINUTE, app, semantic_cache
from app.ops.actions import new_state


def request(address="10.0.0.1", **headers):
    raw = [(name.replace("_", "-").encode(), value.encode()) for name, value in headers.items()]
    return Request({"type": "http", "client": (address, 1), "headers": raw})


class LimitsTests(unittest.TestCase):
    def setUp(self):
        limits.reset()
        self.addCleanup(limits.reset)
        quiet = patch.dict(os.environ, {name: "" for name in ("KV_REST_API_URL", "KV_REST_API_TOKEN", "UPSTASH_REDIS_REST_URL", "UPSTASH_REDIS_REST_TOKEN")})
        quiet.start()
        self.addCleanup(quiet.stop)

    def spend(self, visitor, tokens):
        held = limits.reserve(visitor, tokens)
        held.used(tokens)
        held.settle()

    def test_one_visitor_cannot_drain_the_rest(self):
        self.spend("a", limits.VISITOR_TOKENS_PER_MINUTE)
        self.assertRaises(limits.OverBudget, limits.reserve, "a", 1)
        self.spend("b", limits.VISITOR_TOKENS_PER_MINUTE)

    def test_the_estimate_is_corrected_with_the_real_count(self):
        held = limits.reserve("a", limits.VISITOR_TOKENS_PER_MINUTE)
        held.used(1000)
        held.used(None)
        held.settle()
        held.settle()  # a second call changes nothing
        self.spend("a", limits.VISITOR_TOKENS_PER_MINUTE - 1000)
        self.assertRaises(limits.OverBudget, limits.reserve, "a", 1)

    def test_a_refused_request_costs_nothing(self):
        self.assertTrue(limits.take(("small", 1, 60), ("big", 5, 60)))
        for _ in range(9):
            self.assertFalse(limits.take(("small", 1, 60), ("big", 5, 60)))
        self.assertTrue(limits.take(("big", 2, 60)))

    def test_requests_at_the_same_moment_cannot_slip_past(self):
        with ThreadPoolExecutor(16) as pool:
            self.assertEqual(sum(pool.map(lambda _: limits.take(("k", 10, 60)), range(200))), 10)

    def test_a_window_ends(self):
        with patch("app.limits.time.monotonic", return_value=1000.0):
            self.assertTrue(limits.take(("k", 1, 60)))
            self.assertFalse(limits.take(("k", 1, 60)))
        with patch("app.limits.time.monotonic", return_value=1061.0):
            self.assertTrue(limits.take(("k", 1, 60)))

    def test_visitor_ids(self):
        with patch.dict(os.environ, {"VERCEL": "1"}):
            one, two = (limits.visitor_id(request(x_real_ip=ip)) for ip in ("203.0.113.1", "203.0.113.2"))
            self.assertNotEqual(one, two)
            self.assertNotIn("203", one)
            self.assertEqual(one, limits.visitor_id(request("10.9.9.9", x_real_ip="203.0.113.1", x_forwarded_for="1.2.3.4")))
            self.assertEqual(*(limits.visitor_id(request(x_real_ip=ip)) for ip in ("2001:db8:1:2::1", "2001:db8:1:2:ffff::9")))
            self.assertNotEqual(*(limits.visitor_id(request(x_real_ip=ip)) for ip in ("2001:db8:1:2::1", "2001:db8:1:3::1")))
        with patch.dict(os.environ, {"VERCEL": ""}):
            self.assertEqual(limits.visitor_id(request(x_real_ip="1.1.1.1")), limits.visitor_id(request(x_real_ip="2.2.2.2")))

    def test_home_chat_counts_each_visitor_separately(self):
        http = TestClient(app)
        ask = lambda ip: http.post("/v1/chat", json={"question": "hello"}, headers={"x-real-ip": ip}).status_code
        with patch.dict(os.environ, {"VERCEL": "1"}):
            self.assertEqual([ask("203.0.113.1") for _ in range(MAX_REQUESTS_PER_MINUTE + 1)][-2:], [200, 429])
            self.assertEqual(ask("203.0.113.2"), 200)

    def test_redis_gets_one_atomic_command_and_memory_covers_an_outage(self):
        sent, up = [], [True]

        def answer(req):
            sent.append(json.loads(req.content))
            return httpx.Response(200, json={"result": 0}) if up[0] else httpx.Response(500)

        store = limits.Redis("https://redis.test", "secret", httpx.MockTransport(answer))
        env = {"KV_REST_API_URL": "https://redis.test", "KV_REST_API_TOKEN": "secret"}
        with patch.dict(os.environ, env), patch.object(limits, "_redis", store), patch.object(limits, "_redis_rests_until", float("-inf")):
            self.assertTrue(limits.shared())
            self.assertTrue(limits.take(("k", 1, 60), ("all", 9, 3600)))
            self.assertEqual(sent[0][0], "EVAL")
            self.assertEqual(sent[0][2:], ["2", "ask:k", "ask:all", "1", "1", "60", "9", "3600"])
            up[0] = False
            self.assertTrue(limits.take(("k", 1, 60)))
            self.assertFalse(limits.take(("k", 1, 60)), "memory still limits while Redis is down")
            self.assertFalse(limits.shared())
            self.assertEqual(len(sent), 2, "Redis is left alone after a failure")


class OverBudgetTests(unittest.TestCase):
    def setUp(self):
        limits.reset()
        semantic_cache.clear()
        self.addCleanup(limits.reset)
        self.http = TestClient(app)

    def test_chat_answers_from_the_facts_and_gemini_is_not_marked_down(self):
        from app.graph import build_graph
        from app.main import live_adk_answer

        graph = build_graph(cache=semantic_cache, cache_enabled=False, live_enabled=True, live_answer=live_adk_answer)
        with patch("app.main.agent_graph", graph), patch("app.limits.VISITOR_TOKENS_PER_MINUTE", 10), patch("app.graph.live_status") as status:
            known = self.http.post("/v1/chat", json={"question": "How did Shravan improve API performance?"}).json()
            unknown = self.http.post("/v1/chat", json={"question": "What is his favourite holiday destination?"}).json()
        self.assertEqual(known["telemetry"]["mode"], limits.BUDGET_MODE)
        self.assertIn("six seconds", known["answer"].lower())
        self.assertEqual(unknown["answer"], limits.BUDGET_MESSAGE)
        status.failed.assert_not_called()

    def test_a_stalled_model_gives_the_backup_answer_and_its_tokens_back(self):
        from app.graph import build_graph
        from app.main import live_adk_answer

        async def stall(*_, **__):
            await asyncio.sleep(30)
            yield

        graph = build_graph(cache=semantic_cache, cache_enabled=False, live_enabled=True, live_answer=live_adk_answer)
        started = time.monotonic()
        with patch("app.main.agent_graph", graph), patch("app.main.MODEL_TIMEOUT_SECONDS", 0.2), \
                patch("google.adk.runners.Runner.run_async", stall), patch("app.graph.live_status"):
            reply = self.http.post("/v1/chat", json={"question": "How did Shravan improve API performance?"}).json()
        self.assertLess(time.monotonic() - started, 15)
        self.assertEqual(reply["telemetry"]["mode"], "Quota-safe fallback")
        self.assertIn("six seconds", reply["answer"].lower())
        limits.reserve(limits.visitor_id(request("testclient")), limits.VISITOR_TOKENS_PER_MINUTE).settle()  # nothing left held

    def ask_company(self, generate):
        with patch.dict(os.environ, {"ENABLE_LIVE_MODEL": "true"}), patch("app.ops.agent._generate", generate), patch("app.ops.agent.live_status"):
            reply = self.http.post("/ops/run", json={"question": "How many teapots were sold?", "state": new_state()})
        return [json.loads(line) for line in reply.text.splitlines()]

    def test_a_failed_investigation_pays_only_for_what_it_used(self):
        usage = SimpleNamespace(prompt_token_count=700, candidates_token_count=50, thoughts_token_count=0)
        call = SimpleNamespace(name="run_sql", id="1", args={"purpose": "count", "sql": "SELECT COUNT(*) FROM orders"})
        parts = [SimpleNamespace(function_call=call, text=None, thought=False)]
        from google.genai import types

        first = SimpleNamespace(usage_metadata=usage, candidates=[SimpleNamespace(content=types.Content(role="model", parts=[types.Part(text="x")]))])
        first.candidates[0].content = SimpleNamespace(parts=parts)
        replies = [first]

        def generate(_):
            if not replies:
                raise RuntimeError("429")
            return replies.pop()

        with patch("app.limits.reserve", wraps=limits.reserve) as reserve:
            held = []
            reserve.side_effect = lambda *args: held.append(limits.Reservation([], 0, limits._memory)) or held[0]
            self.ask_company(generate)
        self.assertEqual(held[0].spent, 750)
        self.assertTrue(held[0]._settled)

    def test_over_budget_investigation_does_not_call_gemini_and_says_why(self):
        def generate(_):
            raise AssertionError("must not be called")

        with patch("app.limits.VISITOR_TOKENS_PER_MINUTE", 10):
            events = self.ask_company(generate)
        self.assertNotIn("limit", [event["type"] for event in events])
        self.assertIn("your share", next(event for event in events if event["type"] == "answer")["text"])


if __name__ == "__main__":
    unittest.main()
