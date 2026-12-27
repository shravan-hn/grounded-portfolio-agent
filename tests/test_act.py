import asyncio
import unittest

from app.act import GENERIC, Decision, decide, plain_decision
from app.agent import root_agent
from app.graph import build_graph
from app.semantic_cache import SemanticCache


def run(question, decision=None, error=None, history=()):
    async def live(*_):
        if error:
            raise error
        return decision

    graph = build_graph(cache=SemanticCache(), cache_enabled=True, live_enabled=bool(decision or error), live_answer=live)
    return asyncio.run(graph.ainvoke({"question": question, "audience": "recruiter", "history": list(history), "trace": []}))


def email(message, say="The draft is open."):
    return decide([("draft_email", {"subject": "AI role", "message": message, "say": say})])


class ActTests(unittest.TestCase):
    def test_gemini_is_offered_the_tools(self):
        names = {tool.name for tool in asyncio.run(root_agent.canonical_tools())}
        self.assertEqual(names, {"draft_email", "share_referral", "open_link", "show_screen"})

    def test_a_choice_by_the_model_becomes_an_action(self):
        state = run("Tell him I'm Priya from Acme", email("Hi Shravan,\n\nI'm Priya from Acme.\n\nThanks,"))
        self.assertEqual((state["outcome"], state["actions"][0]["type"]), ("action", "email"))
        self.assertIn("Decided to open an email draft", state["trace"])

    def test_the_model_cannot_choose_who_gets_the_email(self):
        action = decide([("draft_email", {"subject": "x", "message": "y", "say": "z", "to": "someone@else.com"})]).actions[0]
        self.assertEqual(set(action), {"type", "subject", "message"})

    def test_unknown_tools_and_targets_are_dropped(self):
        self.assertIsNone(decide([("send_email", {}), ("open_link", {"target": "https://evil.example"})]))

    def test_an_invented_number_never_reaches_the_draft(self):
        state = run("Send him an email", email("Hi Shravan,\n\nWe can pay 40 lakhs."))
        self.assertEqual(state["actions"], [GENERIC])

    def test_an_empty_draft_gets_a_usable_message(self):
        for message in ("Hi Shravan,", "Hi Shravan,\n\nThanks,", ""):
            self.assertEqual(email(message).actions, [GENERIC])
        self.assertIn("Can we talk?", email("Hi Shravan,\n\nCan we talk?\n\nThanks,").actions[0]["message"])

    def test_a_number_the_visitor_gave_earlier_is_kept(self):
        state = run("Put that in an email", email("Hi Shravan,\n\nCan we talk at 4 pm?"), history=[{"question": "I'm free at 4 pm", "answer": "Noted."}])
        self.assertIn("4 pm", state["actions"][0]["message"])

    def test_clear_requests_work_without_gemini(self):
        for question, kind in (("Can you send an email", "email"), ("can you send an email to him?", "email"), ("Email Shravan", "email"),
                               ("I want to contact him", "email"), ("open his resume", "link"), ("can you show me the CV?", "link"),
                               ("I'd like to refer him", "refer"), ("Please open LinkedIn", "link")):
            for extra in ({}, {"error": TimeoutError()}):
                with self.subTest(question, **extra):
                    self.assertEqual(run(question, **extra)["actions"][0]["type"], kind)

    def test_questions_are_not_taken_as_requests(self):
        for question in ("What is his email?", "What does his resume say about Python?", "Did he build an email tool?",
                         "Why should I interview Shravan?", "What is on his GitHub?"):
            with self.subTest(question):
                self.assertIsNone(plain_decision(question))

    def test_actions_are_not_cached(self):
        self.assertNotIn("actions", run("What does he do at Inhabitr?"))


if __name__ == "__main__":
    unittest.main()
