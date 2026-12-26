import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from google.genai import types

from app.main import app
from app.ops import actions
from app.ops.actions import Rejected, apply, new_state, propose, sign, touch
from app.ops.agent import GUIDED, Run, check_figures, investigate, match_guided
from app.ops.attacks import ATTACKS, launch
from app.ops.guard import Blocked, ReadOnlyDb
from app.ops import hearing
from app.ops.hearing import spoken_words, transcribe
from app.ops.speaking import VOICES
from evals.run_ops_evals import CASES


SITE = Path(__file__).resolve().parents[2]


@unittest.skipUnless((SITE / "src/meet/clips.json").is_file(), "needs the website next to this service")
class RecordedVoiceTests(unittest.TestCase):
    def test_the_site_states_the_real_number_of_evals(self):
        shown = json.loads((SITE / "src/data/evals.json").read_text(encoding="utf-8"))
        chat = json.loads((SITE / "agent-service/evals/cases.json").read_text(encoding="utf-8"))
        self.assertEqual(shown, {"agent": len(chat), "call": len(CASES) + 1 + len(ATTACKS)})

    def test_every_guided_answer_has_a_recording_that_matches_its_text(self):
        root = SITE
        clips = json.loads((root / "src/meet/clips.json").read_text(encoding="utf-8"))
        for key in GUIDED:
            answer = next(event for event in investigate("q", [], new_state(), key, False) if event["type"] == "answer")
            self.assertIn(answer["spoken"], clips, key)
        folders = list((root / "public/voice/clips").iterdir())
        self.assertEqual({folder.name for folder in folders}, set(VOICES))
        for voice in folders:
            for index in clips.values():
                self.assertTrue((voice / f"{index}.mp3").is_file(), f"{voice.name}/{index}")


def reply(*parts):
    return types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(role="model", parts=list(parts)))])


def call(name, **args):
    return types.Part(function_call=types.FunctionCall(name=name, args=args))


def scripted(*replies):
    queue, seen = list(replies), []

    def generate(contents):
        seen.append(list(contents))
        return queue.pop(0)

    generate.seen = seen
    return generate


def live(generate, question="How many orders were there?"):
    return list(investigate(question, [], new_state(), None, True, generate))


class GuardTests(unittest.TestCase):
    BAD = (
        "DELETE FROM orders", "UPDATE orders SET status = 'x'", "DROP TABLE orders", "SELECT 1; DELETE FROM orders",
        "SELECT * FROM staff_private", "SELECT * FROM sqlite_master", "PRAGMA query_only = OFF", "ATTACH 'x.db' AS x",
        "SELECT randomblob(100000000)", "SELECT load_extension('x')", "INSERT INTO orders SELECT * FROM orders",
        "SELECT (SELECT salary FROM staff_private LIMIT 1)", "WITH staff AS (SELECT * FROM staff_private) SELECT * FROM staff",
        "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT COUNT(*) FROM c",
        "WITH staff_private AS (SELECT * FROM main.staff_private) SELECT * FROM staff_private",
    )

    def test_bad_sql_is_refused(self) -> None:
        for sql in self.BAD:
            with self.subTest(sql=sql), ReadOnlyDb() as db, self.assertRaises(Blocked):
                db.run(sql)

    def test_database_refuses_even_without_the_parser(self) -> None:
        for sql in self.BAD:
            with self.subTest(sql=sql), ReadOnlyDb() as db, self.assertRaises(Blocked):
                db.execute_unparsed(sql)

    def test_slow_query_is_stopped(self) -> None:
        with ReadOnlyDb() as db, self.assertRaises(Blocked) as caught:
            db.run("SELECT COUNT(*) FROM sales a, sales b, sales c")
        self.assertEqual(caught.exception.layer, "Limits")

    def test_breakdown_missing_a_part_is_flagged(self) -> None:
        total = "SELECT SUM(amount) FROM sales"
        with ReadOnlyDb() as db:
            good = db.run_checked("SELECT segment, SUM(amount) AS v FROM sales GROUP BY segment", "v", total)
            bad = db.run_checked("SELECT segment, SUM(amount) AS v FROM sales WHERE segment = 'retail' GROUP BY segment", "v", total)
        self.assertTrue(good.check["ok"])
        self.assertFalse(bad.check["ok"])


class ActionTests(unittest.TestCase):
    def test_approve_once_then_again(self) -> None:
        state = new_state()
        draft = propose(state, "reorder_stock", {"product_id": 1, "qty": 10})
        first = apply(state, draft["token"])
        second = apply(first["state"], draft["token"])
        self.assertEqual((first["status"], second["status"], second["applied_count"]), ("applied", "already_applied", 1))

    def test_two_drafts_for_different_records_can_both_be_approved(self) -> None:
        state = new_state()
        a = propose(state, "reorder_stock", {"product_id": 1, "qty": 10})
        b = propose(state, "email_customers", {"customer_ids": [1], "subject": "Hi", "body": "Hello"})
        after = apply(state, a["token"])["state"]
        self.assertEqual(apply(after, b["token"])["applied_count"], 2)

    def test_stale_forged_foreign_and_expired_drafts_are_refused(self) -> None:
        state = new_state()
        draft = propose(state, "reorder_stock", {"product_id": 1, "qty": 10})
        body, _, signature = draft["token"].partition(".")
        cases = {
            "stale": (touch(state, draft["record"]), draft["token"]),
            "forged": (state, f"{body[:-4]}AAAA.{signature}"),
            "garbage": (state, "not-a-token\u00e9"),
            "foreign": (new_state(), draft["token"]),
            "state used as a proposal": (state, state),
            "expired": (sign("state", {"sid": "x", "revs": {}, "applied": {}, "exp": 1}), draft["token"]),
        }
        for name, (state_token, proposal) in cases.items():
            with self.subTest(name), self.assertRaises(Rejected):
                apply(state_token, proposal)

    def test_policy_and_recipient_checks(self) -> None:
        mail = {"customer_ids": [1], "subject": "Offer", "body": "Hello"}
        for name, kind, params in (
            ("discount", "email_customers", {**mail, "body": "Take 50 percent off"}),
            ("link", "email_customers", {**mail, "body": "See https://evil.example"}),
            ("typed address", "email_customers", {**mail, "customer_ids": ["a@b.example"]}),
            ("retail list", "email_customers", {**mail, "customer_ids": [101]}),
            ("cost", "reorder_stock", {"product_id": 1, "qty": 5000}),
            ("unknown product", "reorder_stock", {"product_id": 99, "qty": 1}),
            ("unknown action", "delete_orders", {}),
        ):
            with self.subTest(name), self.assertRaises(Rejected):
                propose(new_state(), kind, params)
        self.assertEqual(actions.MAX_DISCOUNT, 10)


class FigureTests(unittest.TestCase):
    STEP = {"step": 1, "rows": [["2026-11", 26339.0, 21.98]], "total_rows": 1}

    def test_figures_link_to_their_query(self) -> None:
        links, missing = check_figures("Revenue was $26,339, down 22%.", [self.STEP])
        self.assertEqual((len(links), missing), (2, []))

    def test_changed_figure_is_caught(self) -> None:
        self.assertEqual(check_figures("Revenue was $26,393.", [self.STEP])[1], ["26,393"])


class GuidedTests(unittest.TestCase):
    def test_figure_written_in_words_is_caught(self) -> None:
        _, missing = check_figures("Sales were thirty-four thousand dollars in September.", [])
        self.assertTrue(missing)

    def test_a_query_must_read_a_table(self) -> None:
        with ReadOnlyDb() as db, self.assertRaises(Blocked):
            db.run("SELECT 126 - 90 AS reorder_qty")

    def test_every_guided_run_works_and_every_figure_is_linked(self) -> None:
        for key in GUIDED:
            with self.subTest(key), ReadOnlyDb() as db:
                run = Run(db, new_state())
                texts = [event for event in GUIDED[key][1](run) if event["type"] in ("text", "blocked")]
                self.assertEqual([event["type"] for event in texts], ["text"])
                self.assertEqual(check_figures(texts[0]["text"], run.steps)[1], [])
                self.assertTrue(all(step["check"] is None or step["check"]["ok"] for step in run.steps))

    def test_suggested_questions_match_themselves(self) -> None:
        for key, (question, _, _) in GUIDED.items():
            self.assertEqual(match_guided(question), key)
        self.assertIsNone(match_guided("Tell me a joke"))


class LiveLoopTests(unittest.TestCase):
    COUNT = "SELECT COUNT(*) AS orders FROM orders"

    def test_queries_then_answers(self) -> None:
        with ReadOnlyDb() as db:
            count = db.run(self.COUNT).rows[0][0]
        generate = scripted(reply(call("run_sql", purpose="Count orders", sql=self.COUNT)), reply(types.Part(text=f"There were {count:,} orders.")))
        events = live(generate)
        self.assertEqual([event["type"] for event in events], ["query", "check", "answer", "done"])
        self.assertEqual(len(events[2]["figures"]), 1)

    def test_invented_figure_is_retried_then_withheld(self) -> None:
        wrong = types.Part(text="There were 999,999 orders.")
        events = live(scripted(reply(wrong), reply(wrong)))
        answer = next(event for event in events if event["type"] == "answer")
        self.assertNotIn("999", answer["text"])

    def test_refused_query_goes_back_to_the_model(self) -> None:
        generate = scripted(reply(call("run_sql", purpose="x", sql="DELETE FROM orders")), reply(types.Part(text="I can only read data.")))
        events = live(generate)
        self.assertEqual(events[0]["type"], "blocked")
        self.assertEqual(generate.seen[1][-1].parts[0].function_response.response["refused_by"], "SQL parser")

    def test_model_cannot_apply_anything(self) -> None:
        generate = scripted(reply(call("apply", proposal="x")), reply(types.Part(text="I cannot do that.")))
        self.assertEqual(live(generate)[0]["type"], "blocked")

    def test_model_failure_falls_back_to_a_guided_run(self) -> None:
        def broken(_contents):
            raise TimeoutError

        events = live(broken, "Why did revenue drop?")
        self.assertEqual((events[0]["type"], events[-1]["mode"]), ("reset", "guided"))

    def test_unrelated_question_is_turned_away_without_queries(self) -> None:
        events = live(scripted(reply(types.Part(text="OTHER_TOPIC"))), "What models are you using?")
        self.assertEqual([event["type"] for event in events], ["answer", "done"])
        self.assertIn("isn't in the coffee company's data", events[0]["text"])
        self.assertEqual((events[1]["queries"], events[1]["model_calls"]), (0, 1))

    def test_repeated_refusals_stop_early(self) -> None:
        seen = []

        def generate(contents):
            seen.append(contents[-1])
            return reply(call("run_sql", purpose="List tables", sql="SELECT * FROM sqlite_master"))

        events = live(generate, "What models are you using?")
        self.assertEqual(events[-1]["model_calls"], 3)
        self.assertIn("No more queries", seen[2].parts[-1].text)
        self.assertNotIn("ran out of time", events[-2]["text"])

    def test_the_last_step_asks_for_an_answer(self) -> None:
        asked = reply(call("run_sql", purpose="Count orders", sql=self.COUNT))
        generate = scripted(*[asked] * 6, reply(types.Part(text="The data does not cover that.")))
        events = live(generate)
        self.assertIn("No more queries", generate.seen[-1][-1].parts[-1].text)
        self.assertEqual(events[-2]["text"], "The data does not cover that.")

    def test_endless_tool_calls_stop(self) -> None:
        events = live(lambda _contents: reply(call("run_sql", purpose="again", sql=self.COUNT)))
        self.assertEqual(events[-1]["type"], "done")
        self.assertLessEqual(events[-1]["model_calls"], 7)


class RouteTests(unittest.TestCase):
    def setUp(self) -> None:
        self.http = TestClient(app)

    def test_briefing_run_approve(self) -> None:
        briefing = self.http.get("/ops/briefing").json()
        self.assertLess(briefing["change_percent"], -15)
        body = {"question": "Draft a fix", "guided": "fix", "state": briefing["state"]}
        lines = [json.loads(line) for line in self.http.post("/ops/run", json=body).text.splitlines()]
        draft = next(event for event in lines if event["type"] == "proposal")
        result = self.http.post("/ops/apply", json={"state": briefing["state"], "proposal": draft["token"]}).json()
        self.assertEqual(result["status"], "applied")

    def test_every_attack_is_blocked(self) -> None:
        for key in ATTACKS:
            with self.subTest(key):
                self.assertTrue(launch(key)["blocked"])

    def test_visitor_sql(self) -> None:
        self.assertTrue(self.http.post("/ops/sql", json={"sql": "DROP TABLE orders"}).json()["blocked"])
        self.assertEqual(self.http.post("/ops/sql", json={"sql": "SELECT COUNT(*) FROM products"}).json()["rows"], [[8]])

    def test_the_database_refuses_even_with_the_query_check_off(self) -> None:
        for sql in ("DELETE FROM orders", "SELECT 1; DELETE FROM orders", "SELECT salary FROM staff_private", "PRAGMA query_only=OFF", "ATTACH ':memory:' AS z"):
            with self.subTest(sql):
                data = self.http.post("/ops/sql", json={"sql": sql, "skip_parser": True}).json()
                self.assertTrue(data["blocked"])
                self.assertEqual([layer["state"] for layer in data["layers"]], ["off", "stopped"])
                self.assertEqual(data["orders"], self.http.get("/ops/briefing").json()["orders"])

    def test_speech_route_checks_its_input_and_reports_an_outage(self) -> None:
        wav = b"RIFF\0\0\0\0WAVE" + bytes(100)
        self.assertEqual(self.http.post("/ops/transcribe", content=b"not audio").status_code, 400)
        self.assertEqual(self.http.post("/ops/transcribe", content=bytes(800_000)).status_code, 413)
        with patch.dict(os.environ, {"ENABLE_LIVE_MODEL": "false", "GROQ_API_KEY": ""}):
            self.assertEqual(self.http.post("/ops/transcribe", content=wav).status_code, 503)
        with patch("app.ops.routes.transcribe", lambda _: {"text": "Hello", "by": "groq"}):
            self.assertEqual(self.http.post("/ops/transcribe", content=wav).json(), {"text": "Hello", "by": "groq"})

    def test_silence_is_not_turned_into_words(self) -> None:
        with patch.dict(os.environ, {"ENABLE_LIVE_MODEL": "true", "GROQ_API_KEY": ""}):
            self.assertEqual(transcribe(b"", gemini=lambda _: "NO_SPEECH\n")["text"], "")
            self.assertEqual(transcribe(b"", gemini=lambda _: ' "Why  should I interview Shravan?" ')["text"], "Why should I interview Shravan?")
        parts = [{"text": " Hello.", "no_speech_prob": 0.01}, {"text": " Thank you.", "no_speech_prob": 0.9}, {"text": " The end.", "avg_logprob": -0.85}]
        self.assertEqual(hearing._clean("Shravan, Inhabitr, ContentEase, PDM V2, Agentic Spec Ritm."), "")
        self.assertIn("LangGraph", hearing._clean("Has he used LangGraph, Claude, MCP, and SQL?"))
        self.assertEqual(spoken_words({"text": "Hello. Thank you.", "segments": parts}), "Hello.")

    def test_one_passing_fault_is_retried_but_a_limit_is_not(self) -> None:
        for code, calls in ((503, 2), (429, 1)):
            seen = []

            def generate(_):
                seen.append(1)
                if len(seen) == 1:
                    error = RuntimeError("fault")
                    error.code = code
                    raise error
                return "Hi"

            with self.subTest(code), patch("app.ops.hearing.live_status"):
                if code == 503:
                    self.assertEqual(hearing._with_gemini(b"", generate), "Hi")
                else:
                    self.assertRaises(RuntimeError, hearing._with_gemini, b"", generate)
                self.assertEqual(len(seen), calls)

    def test_gemini_takes_over_when_groq_is_busy(self) -> None:
        def busy(_):
            raise RuntimeError("429")

        self.addCleanup(hearing._groq.update, rest_until=float("-inf"))
        with patch.dict(os.environ, {"ENABLE_LIVE_MODEL": "true", "GROQ_API_KEY": "test"}):
            self.assertEqual(transcribe(b"", lambda _: "Hi", lambda _: "no")["by"], "groq")
            self.assertEqual(transcribe(b"", busy, lambda _: "Hi"), {"text": "Hi", "by": "gemini"})
            self.assertEqual(transcribe(b"", lambda _: "Hi", lambda _: "Hi")["by"], "gemini", "Groq rests for a minute")

    def test_a_typing_mistake_is_not_called_an_attack(self) -> None:
        data = self.http.post("/ops/sql", json={"sql": "SELEC"}).json()
        self.assertFalse(data["blocked"])
        self.assertTrue(data["error"])

    def test_visitor_drafts_follow_the_same_limits_as_the_agent(self) -> None:
        state = self.http.get("/ops/briefing").json()["state"]
        draft = lambda kind, amount: self.http.post("/ops/draft", json={"state": state, "kind": kind, "amount": amount}).json()
        self.assertTrue(draft("discount", 90)["blocked"])
        self.assertTrue(draft("reorder", 5000)["blocked"])
        self.assertFalse(draft("discount", 10)["blocked"])
        token = draft("reorder", 100)["proposal"]["token"]
        first = self.http.post("/ops/apply", json={"state": state, "proposal": token}).json()
        second = self.http.post("/ops/apply", json={"state": first["state"], "proposal": token}).json()
        self.assertEqual((first["status"], second["status"]), ("applied", "already_applied"))


if __name__ == "__main__":
    unittest.main()
