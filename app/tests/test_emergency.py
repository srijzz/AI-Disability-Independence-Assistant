"""Tests for offline Emergency Support module."""

from __future__ import annotations

import time
import wave
from pathlib import Path

from app.app.config import EmergencyContact
from app.app.emergency_support.emergency import EmergencySupport, generate_alarm_wav


def test_generate_alarm_wav(tmp_path: Path) -> None:
    alarm = generate_alarm_wav(tmp_path / "siren.wav", duration_sec=1.5, sample_rate=16000)
    assert alarm.exists()
    with wave.open(str(alarm), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 24000


def test_emergency_countdown_and_cancel(tmp_path: Path) -> None:
    spoken: list[tuple[str, str]] = []
    em = EmergencySupport(
        speak_fn=lambda text, language="en", **kw: spoken.append((language, text)),
        log_path=tmp_path / "log.jsonl",
        alarm_path=tmp_path / "alarm.wav",
        countdown_sec=3,
        language="en",
    )
    prompt = em.trigger(language="en")
    assert "cancel" in prompt.lower()
    assert em.state == "countdown"

    cancel_msg = em.cancel(language="en")
    assert "cancelled" in cancel_msg.lower()
    assert em.state == "cancelled"

    entries = em.get_log_entries()
    assert len(entries) == 1
    assert entries[0]["event"] == "emergency_cancelled"


def test_emergency_activation_logs_offline_multilingual(tmp_path: Path) -> None:
    spoken: list[tuple[str, str]] = []
    played: list[Path] = []
    em = EmergencySupport(
        speak_fn=lambda text, language="en", **kw: spoken.append((language, text)),
        play_wav_fn=lambda p: (played.append(p) or True),
        log_path=tmp_path / "log.jsonl",
        alarm_path=tmp_path / "alarm.wav",
        countdown_sec=0,
        contacts=[EmergencyContact(name="Asha", phone="9999999999", relationship="Sister")],
        medical_notes="Asthma",
        language="hi",
    )
    msg = em.trigger(language="hi")
    assert em.state == "active"
    assert "112" in msg
    assert "Asha" in msg
    assert "Asthma" in msg
    assert len(played) == 1 and played[0].exists()

    entries = em.get_log_entries()
    assert len(entries) == 1
    assert entries[0]["offline_mode"] is True
    assert entries[0]["remote_dispatch_status"] == "queued_offline"
    assert entries[0]["alarm_played"] is True


def test_emergency_countdown_fires_after_delay(tmp_path: Path) -> None:
    em = EmergencySupport(
        speak_fn=lambda *a, **kw: None,
        log_path=tmp_path / "log.jsonl",
        alarm_path=tmp_path / "alarm.wav",
        countdown_sec=1,
        language="te",
    )
    em.trigger(language="te")
    time.sleep(1.3)
    assert em.state == "active"
    entries = em.get_log_entries()
    assert entries[0]["event"] == "emergency_triggered"
    assert entries[0]["language"] == "te"
