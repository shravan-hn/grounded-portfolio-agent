"""The assistant's voice: Orpheus on Groq, the same voice the fixed lines were recorded in.

The browser can only ask for text this server wrote (each answer carries a signature), so nobody can use the
site as a free speech service. If Groq is busy or over its limit, the browser's own voice takes over.
"""

from __future__ import annotations

import io
import os
import re
import threading
import time
import wave
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import httpx

from .actions import TTL_SECONDS, sign, verify

URL = "https://api.groq.com/openai/v1/audio/speech"
MODEL = "canopylabs/orpheus-v1-english"
VOICES = ("hannah",)
MAX_PART = 195  # the model takes up to 200 characters at a time
MAX_SPOKEN = 190  # one request, and the free plan allows only about 3,600 characters a day
CACHE_SIZE = 40
_cache: OrderedDict[tuple[str, str], bytes] = OrderedDict()
_lock = threading.Lock()
_paused_until = 0.0  # after "too many requests", so replies fall back to the browser voice at once


def enabled() -> bool:
    return bool(os.getenv("GROQ_API_KEY")) and time.monotonic() >= _paused_until


def ticket(spoken: str) -> str:
    """Proof that this server wrote the line. The browser swaps it for audio. "" when there is no voice service."""
    return sign("speech", {"text": spoken, "exp": int(time.time()) + TTL_SECONDS}) if spoken and enabled() else ""


def redeem(token: str) -> str:
    return str(verify("speech", token)["text"])


def sentences(text: str) -> list[str]:
    """A full stop after a capital, as in "B.E.", does not end a sentence."""
    return [part.strip() for part in re.split(r"(?<=[^A-Z\s][.!?])\s+", text.strip()) if part.strip()]


def brief(text: str) -> str:
    """The first sentence or two. The full answer is on screen, so nobody waits a minute for it to be read out."""
    spoken = ""
    for sentence in sentences(text):
        if spoken and len(spoken) + len(sentence) > MAX_SPOKEN:
            break
        spoken = f"{spoken} {sentence}".strip()
    return spoken


def readable(text: str) -> str:
    """Written text to something a voice reads well."""
    text = re.sub(r"\$([\d,]+(?:\.\d+)?)", r"\1 dollars", text)
    text = re.sub(r" (\d+)kg\b", r" \1 kilogram", text)
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    return text.replace("[", "(").replace("]", ")")  # square brackets are voice directions


def parts(text: str) -> list[str]:
    """Pieces the model accepts, broken at sentences, then commas, then words."""
    out: list[str] = []
    for sentence in sentences(text):
        while len(sentence) > MAX_PART:
            cut = max(sentence.rfind(", ", 60, MAX_PART) + 1, 0) or sentence.rfind(" ", 0, MAX_PART)
            cut = cut if cut > 0 else MAX_PART
            out.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if out and len(out[-1]) + len(sentence) < MAX_PART and out[-1][-1] in ".!?":
            out[-1] = f"{out[-1]} {sentence}"
        elif sentence:
            out.append(sentence)
    return out


def _say(part: str, voice: str) -> bytes:
    global _paused_until
    response = httpx.post(
        URL, headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"}, timeout=12,
        json={"model": MODEL, "voice": voice, "input": part, "response_format": "wav"},
    )
    if response.status_code == 429:
        try:
            wait = float(response.headers.get("retry-after", 60))
        except ValueError:
            wait = 60.0
        _paused_until = time.monotonic() + min(max(wait, 10.0), 600.0)
    response.raise_for_status()
    return response.content


def join(pieces: list[bytes]) -> bytes:
    """One WAV with a correct length. Groq streams its WAVs, so their headers do not know it."""
    out = io.BytesIO()
    with wave.open(out, "wb") as target:
        for index, piece in enumerate(pieces):
            with wave.open(io.BytesIO(piece)) as source:
                if index == 0:
                    target.setnchannels(source.getnchannels())
                    target.setsampwidth(source.getsampwidth())
                    target.setframerate(source.getframerate())
                target.writeframes(source.readframes(len(piece)))
    return out.getvalue()


def speak(text: str, voice: str) -> bytes:
    key = (voice, text)
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    with ThreadPoolExecutor(3) as pool:
        audio = join(list(pool.map(lambda part: _say(part, voice), parts(readable(text)))))
    with _lock:
        _cache[key] = audio
        while len(_cache) > CACHE_SIZE:
            _cache.popitem(last=False)
    return audio
