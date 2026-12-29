import asyncio
import unittest

from app.agent import root_agent
from app.graph import build_graph
from app.knowledge import KNOWLEDGE
from app.scope import NOT_COVERED_MESSAGE, OFF_TOPIC_MESSAGE, admits_gap, is_about_shravan, read_label, no_answer
from app.semantic_cache import SemanticCache


def run(graph, question, history=()):
    return asyncio.run(graph.ainvoke({"question": question, "audience": "recruiter", "history": list(history), "trace": []}))


def make_graph(reply=None, calls=None):
    async def live(question: str, audience: str, evidence: list, history: list) -> str:
        if calls is not None:
            calls.append(question)
        return reply or "unused"

    return build_graph(cache=SemanticCache(), cache_enabled=True, live_enabled=reply is not None, live_answer=live)


class ScopeRoutingTests(unittest.TestCase):
    def test_off_topic_question_without_a_model_gets_the_scope_message(self) -> None:
        state = run(make_graph(), "What's the weather in Paris?")
        self.assertEqual((state["outcome"], state["answer"], state["citations"]), ("off_topic", OFF_TOPIC_MESSAGE, []))

    def test_the_model_can_chat_decline_or_say_it_does_not_know(self) -> None:
        for reply, outcome in (("CHAT: Nice to meet you, Priya.", "chat"), ("OFF_TOPIC: I can't help with that one.", "off_topic"),
                               ("NO_ANSWER: I don't have that detail.", "not_covered")):
            with self.subTest(reply):
                state = run(make_graph(reply), "I'm Priya, a recruiter")
                self.assertEqual((state["outcome"], state["answer"], state["citations"]), (outcome, reply.split(": ", 1)[1], []))

    def test_chat_cannot_carry_an_invented_number(self) -> None:
        state = run(make_graph("NO_ANSWER: He expects 90 lakhs."), "What salary does he expect?")
        self.assertEqual(state["answer"], NOT_COVERED_MESSAGE)

    def test_a_follow_up_uses_the_turn_before_and_is_not_cached(self) -> None:
        calls, before = [], [{"question": "What did he build with the MCP server?", "answer": "He built one for Agentic Spec Review."}]
        graph = make_graph("It shares one service layer with the web API.", calls)
        self.assertIn("spec-review-mcp", run(graph, "Tell me more about it", before)["evidence_ids"])
        run(graph, "Tell me more about it", before)
        self.assertEqual(len(calls), 2)

    def test_a_visitors_name_never_reaches_the_next_visitor(self) -> None:
        graph = make_graph("Priya, he studied at SJB Institute of Technology.")
        run(graph, "Where did he study?", [{"question": "I'm Priya", "answer": "Hello Priya."}])
        self.assertNotIn("cache", run(graph, "Where did he study?")["mode"].lower())

    def test_when_gemini_is_busy_chat_still_gets_a_clear_reply(self) -> None:
        async def busy(question: str, audience: str, evidence: list, history: list) -> str:
            raise TimeoutError

        graph = build_graph(cache=SemanticCache(), cache_enabled=True, live_enabled=True, live_answer=busy)
        self.assertEqual(run(graph, "Write me a poem")["answer"], OFF_TOPIC_MESSAGE)

    def test_questions_about_the_ai_itself_are_answered(self) -> None:
        for question in ("What models are you using?", "Which LLM is this?", "What speech model do you use?", "Are you ChatGPT?"):
            with self.subTest(question):
                state = run(make_graph(), question)
                self.assertEqual(state["outcome"], "answered")
                self.assertEqual(state["evidence_ids"][0], "models")
                self.assertIn("Gemini 3.5 Flash-Lite", state["answer"])

    def test_models_he_has_used_are_always_found(self) -> None:
        for question in ("What models has he used at work?", "Which LLMs has Shravan worked with?"):
            with self.subTest(question):
                self.assertIn("Claude on AWS Bedrock, OpenAI", str(run(make_graph(), question)["evidence"]))

    def test_the_published_model_is_the_one_in_the_code(self) -> None:
        fact = next(item.content for item in KNOWLEDGE if item.item_id == "models")
        self.assertIn(str(root_agent.model).replace("-", " ").lower(), fact.replace("-", " ").lower())
        self.assertIn("whisper large v3", fact.replace("-", " ").lower())

    def test_questions_visitors_asked_that_had_no_good_answer(self) -> None:
        for question, fact in {
            "What is his notice period?": "availability", "How soon can he join?": "availability",
            "Oh what is this Revenue mystery": "call-demo", "Like how are you running": "agent-engineering",
        }.items():
            with self.subTest(question):
                state = run(make_graph(), question)
                self.assertEqual((state["outcome"], state["evidence_ids"][0]), ("answered", fact))
        self.assertIn("one month", run(make_graph(), "What is his notice period?")["answer"])

    def test_unknown_fact_about_shravan_offers_email(self) -> None:
        state = run(make_graph(), "What salary does he expect?")
        self.assertEqual(state["outcome"], "not_covered")
        self.assertEqual(state["answer"], NOT_COVERED_MESSAGE)

    def test_model_sentinel_becomes_clear_message(self) -> None:
        # "Shravan" matches the profile fact, but the model finds no answer in it.
        state = run(make_graph("NO_ANSWER"), "What is Shravan's favorite movie?")
        self.assertEqual(state["outcome"], "not_covered")
        self.assertEqual(state["answer"], NOT_COVERED_MESSAGE)
        self.assertEqual(state["citations"], [])

    def test_partial_answer_keeps_text_and_offers_email(self) -> None:
        reply = "He works with Docker and AWS. The portfolio does not mention Kubernetes."
        state = run(make_graph(reply), "Does he know Docker and Kubernetes?")
        self.assertEqual(state["outcome"], "not_covered")
        self.assertEqual(state["answer"], reply)
        self.assertGreater(len(state["citations"]), 0)

    def test_gap_in_an_answer_is_never_off_topic(self) -> None:
        state = run(make_graph("It uses LangGraph. The portfolio does not mention the hosting cost."), "How does this agent work?")
        self.assertEqual(state["outcome"], "not_covered")

    def test_real_questions_from_the_log(self) -> None:
        from app.knowledge import retrieve
        for question in ("Do you have a limit set up here for this call?", "Oh what what has he worked on caching"):
            self.assertIn("fair-use", [item["item_id"] for item in retrieve(question)][:2], question)
        self.assertEqual(no_answer("hello")[0], "chat")
        self.assertEqual(no_answer("Hey there, nice site!")[0], "chat")
        self.assertEqual(no_answer("hello, what is the capital of France?")[0], "off_topic")

    def test_unanswered_questions_are_not_cached(self) -> None:
        calls = []
        graph = make_graph("NO_ANSWER", calls)
        run(graph, "What is Shravan's favorite movie?")
        run(graph, "What is Shravan's favourite film?")
        self.assertEqual(len(calls), 2)

    def test_real_answer_is_marked_answered(self) -> None:
        state = run(make_graph(), "What has he built with Claude?")
        self.assertEqual(state["outcome"], "answered")


class ScopeHelperTests(unittest.TestCase):
    def test_is_about_shravan(self) -> None:
        self.assertTrue(is_about_shravan("Is he open to relocation?"))
        self.assertTrue(is_about_shravan("What's your salary expectation?"))
        self.assertFalse(is_about_shravan("Write me a poem about cats"))
        self.assertFalse(is_about_shravan("Who won the world cup?"))

    def test_sentinel_and_gap_detection(self) -> None:
        self.assertEqual(read_label(" NO_ANSWER. "), ("not_covered", ""))
        self.assertEqual(read_label("**CHAT:** Hello"), ("chat", "Hello"))
        self.assertEqual(read_label("A. Revenue mystery is a game."), (None, "Revenue mystery is a game."))
        self.assertEqual(read_label("A.I. is his field."), (None, "A.I. is his field."))
        self.assertEqual(read_label("He built NO_ANSWER-free systems.")[0], None)
        self.assertEqual(read_label("Chatting is fun.")[0], None)
        self.assertTrue(admits_gap("The portfolio doesn't mention his notice period."))
        self.assertFalse(admits_gap("He built a document AI pipeline with Claude."))
        # Describing the agent's own behaviour is not a gap.
        self.assertFalse(admits_gap("It checks numbers. When the facts do not cover a question, it says so."))


if __name__ == "__main__":
    unittest.main()
