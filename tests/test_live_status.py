import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import live_status
from app.main import app


def broken():
    raise RuntimeError("429 RESOURCE_EXHAUSTED")


class LiveStatusTests(unittest.TestCase):
    def setUp(self) -> None:
        live_status._state.update(ok_at=float("-inf"), busy_until=float("-inf"))

    tearDown = setUp

    def test_not_live_when_the_model_is_switched_off(self) -> None:
        with patch.dict(os.environ, {"ENABLE_LIVE_MODEL": "false", "GROQ_API_KEY": "", "LANGFUSE_SECRET_KEY": ""}):
            self.assertEqual(TestClient(app).get("/live-status").json(), {"live": False, "speech": "", "logging": False, "sharedLimits": False})

    def test_live_only_after_gemini_answers(self) -> None:
        with patch.dict(os.environ, {"ENABLE_LIVE_MODEL": "true"}):
            self.assertFalse(live_status.is_live(broken))
            self.assertFalse(live_status.is_live(lambda: None), "stays off while busy")
            live_status.worked()
            self.assertTrue(live_status.is_live(broken), "a real answer is proof enough")
            live_status.failed(RuntimeError("429"))
            self.assertFalse(live_status.is_live(lambda: None))


if __name__ == "__main__":
    unittest.main()
