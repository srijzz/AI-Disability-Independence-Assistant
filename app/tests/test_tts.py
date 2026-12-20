"""Tests for offline multilingual Text-to-Speech (EN, TE, HI)."""

from __future__ import annotations

import threading
import wave
from pathlib import Path

import pytest

from app.app.text_to_speech.voice import (
    OfflineTTS,
    PRIORITY_EMERGENCY,
    PRIORITY_NORMAL,
)


def test_tts_detects_offline_backend_and_languages() -> None:
    with OfflineTTS(language="en", mute=True) as tts:
        assert tts.backend == "espeak-ng"
        assert "en" in tts.supported_languages
        assert "te" in tts.supported_languages
        assert "hi" in tts.supported_languages


@pytest.mark.parametrize(
    ("lang", "text"),
    [
        ("en", "Welcome to the AI Disability Independence Assistant."),
        ("te", "ఏఐ డిసబిలిటీ ఇండిపెండెన్స్ అసిస్టెంట్‌కు స్వాగతం."),
        ("hi", "एआई डिसेबिलिटी इंडिपेंडेंस असिस्टेंट में आपका स्वागत है।"),
    ],
)
def test_tts_synthesizes_valid_wav_offline(tmp_path: Path, lang: str, text: str) -> None:
    wav_path = tmp_path / f"sample_{lang}.wav"
    with OfflineTTS(language=lang, mute=True) as tts:
        out = tts.synthesize_to_wav(text, wav_path, language=lang)
        assert out.exists()
        assert out.stat().st_size > 4000
        with wave.open(str(out), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getframerate() > 8000
            assert wf.getnframes() > 1000


def test_tts_empty_text_raises() -> None:
    with OfflineTTS(mute=True) as tts:
        with pytest.raises(ValueError):
            tts.synthesize_to_wav("   ", "/tmp/unused.wav")


def test_tts_repeat_and_emergency_priority() -> None:
    spoken: list[tuple[str, str]] = []
    done = threading.Event()

    def _on_speak(text: str, lang: str) -> None:
        spoken.append((lang, text))
        if "Emergency" in text:
            done.set()

    with OfflineTTS(language="en", mute=True, on_speak=_on_speak) as tts:
        tts.speak("First normal message", priority=PRIORITY_NORMAL, block=True)
        assert tts.last_spoken_text == "First normal message"

        repeated = tts.repeat_last()
        assert repeated == "First normal message"

        tts.speak("Emergency alert!", priority=PRIORITY_EMERGENCY, block=True)
        assert done.wait(timeout=3.0)
        assert spoken[-1] == ("en", "Emergency alert!")
