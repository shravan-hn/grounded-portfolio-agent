import io
import os
import unittest
import wave
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from app.main import app, request_windows
from app.ops import speaking
from app.ops.actions import new_state


def tone(frames, streamed=False):
    out = io.BytesIO()
    with wave.open(out, "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(24000)
        target.writeframes(bytes(2 * frames))
    data = bytearray(out.getvalue())
    if streamed:  # the lengths a service writes when it does not know them yet
        data[4:8] = data[40:44] = b"\xff\xff\xff\xff"
    return bytes(data)


class SpeakingTests(unittest.TestCase):
    def setUp(self) -> None:
        request_windows.clear()
        speaking._cache.clear()
        self.addCleanup(setattr, speaking, "_paused_until", 0.0)
        self.http = TestClient(app)

    def ask(self):
        return self.http.post("/v1/chat", json={"question": "What is his notice period?"}).json()

    def test_only_lines_this_server_wrote_are_read_out(self) -> None:
        said = []
        with patch.dict(os.environ, {"GROQ_API_KEY": "test"}), patch.object(speaking, "_say", lambda part, voice: said.append(part) or tone(10)):
            reply = self.ask()
            good = self.http.post("/ops/speak", json={"ticket": reply["speech"], "voice": "hannah"})
            state = self.http.post("/ops/speak", json={"ticket": new_state(), "voice": "hannah"})
            forged = self.http.post("/ops/speak", json={"ticket": "e30=.00", "voice": "hannah"})
            other = self.http.post("/ops/speak", json={"ticket": reply["speech"], "voice": "nobody"})
        self.assertEqual((good.status_code, good.headers["content-type"], good.content[:4]), (200, "audio/wav", b"RIFF"))
        self.assertEqual(" ".join(said), reply["spoken"])
        self.assertEqual([state.status_code, forged.status_code, other.status_code], [403, 403, 400])

    def test_no_key_means_the_browser_voice(self) -> None:
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}):
            self.assertEqual(self.ask()["speech"], "")

    def test_a_busy_service_is_left_alone_for_a_while(self) -> None:
        busy = httpx.Response(429, headers={"retry-after": "30"}, request=httpx.Request("POST", speaking.URL))
        with patch.dict(os.environ, {"GROQ_API_KEY": "test"}), patch.object(speaking.httpx, "post", return_value=busy) as post:
            ticket = self.ask()["speech"]
            codes = [self.http.post("/ops/speak", json={"ticket": ticket, "voice": "hannah"}).status_code for _ in range(2)]
            self.assertEqual((codes, post.call_count, self.ask()["speech"]), ([503, 503], 1, ""))

    def test_long_lines_are_split_within_the_limit_and_joined(self) -> None:
        text = "He earned a B.E. in Bangalore. " + "It covers many things, " * 14 + "and ends. " + "x" * 400
        pieces = speaking.parts(text)
        self.assertTrue(all(0 < len(piece) <= speaking.MAX_PART for piece in pieces))
        self.assertEqual("".join(pieces).replace(" ", ""), text.replace(" ", ""))
        with wave.open(io.BytesIO(speaking.join([tone(100, True), tone(50, True)]))) as joined:
            self.assertEqual(joined.getnframes(), 150)

    def test_money_and_directions_are_readable(self) -> None:
        self.assertEqual(speaking.readable("House Blend 1kg lost $6,630 [shout]."), "House Blend 1 kilogram lost 6630 dollars (shout).")


if __name__ == "__main__":
    unittest.main()
