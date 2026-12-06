import asyncio
import unittest

from app.graph import build_graph
from app.scope import NOT_COVERED_MESSAGE, OFF_TOPIC_MESSAGE, admits_gap, is_about_shravan, is_no_answer
from app.semantic_cache import SemanticCache


def run(graph, question):
    return asyncio.run(graph.ainvoke({"question": question, "audience": "recruiter", "trace": []}))


def make_graph(reply=None, calls=None):
    async def live(question: str, audience: str, evidence: list) -> str:
        if calls is not None:
            calls.append(question)
        return reply or "unused"

    return build_graph(cache=SemanticCache(), cache_enabled=True, live_enabled=reply is not None, live_answer=live)


class ScopeRoutingTests(unittest.TestCase):
    def test_off_topic_question_gets_scope_message_without_model_call(self) -> None:
        calls = []
        state = run(make_graph("should not be used", calls), "What's the weather in Paris?")
        self.assertEqual(state["outcome"], "off_topic")
        self.assertEqual(state["answer"], OFF_TOPIC_MESSAGE)
        self.assertEqual(state["citations"], [])
        self.assertEqual(calls, [])

    def test_unknown_fact_about_shravan_offers_email(self) -> None:
        state = run(make_graph(), "What is his notice period?")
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
        self.assertTrue(is_no_answer(" NO_ANSWER. "))
        self.assertFalse(is_no_answer("He built NO_ANSWER-free systems with Claude."))
        self.assertTrue(admits_gap("The portfolio doesn't mention his notice period."))
        self.assertFalse(admits_gap("He built a document AI pipeline with Claude."))


if __name__ == "__main__":
    unittest.main()
