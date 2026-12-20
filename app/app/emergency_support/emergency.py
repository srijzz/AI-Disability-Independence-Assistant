"""Offline-first Emergency Support module (English, Telugu, Hindi).

Features:
- Voice-triggered SOS with cancellable countdown to prevent accidental alarms.
- Synthesized two-tone alarm siren WAV (zero external audio files required).
- High-priority multilingual TTS alert with local emergency numbers and
  optional medical notes / primary contact details.
- Persistent offline emergency log (JSONL) so alerts are never lost without
  internet access.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from app.app.config import DEFAULT_EMERGENCY_NUMBERS, EmergencyContact
from app.app.i18n import get_text, normalize_language

logger = logging.getLogger(__name__)


def generate_alarm_wav(
    output_path: str | Path,
    duration_sec: float = 3.0,
    sample_rate: int = 16000,
    volume: float = 0.7,
) -> Path:
    """Generate a high-visibility two-tone emergency siren WAV offline."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    num_samples = max(1, int(duration_sec * sample_rate))
    t = np.arange(num_samples, dtype=np.float32) / float(sample_rate)

    # Alternate between 880 Hz and 1320 Hz every 0.35s for a clear SOS siren.
    toggle = (np.floor(t / 0.35) % 2) == 0
    freqs = np.where(toggle, 880.0, 1320.0)
    phase = 2.0 * np.pi * np.cumsum(freqs) / float(sample_rate)
    signal = np.sin(phase) * float(np.clip(volume, 0.1, 1.0))

    pcm16 = (signal * 32767.0).astype(np.int16)
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return out


class EmergencySupport:
    """Manages SOS countdown, offline alarm, spoken alerts, and local event logs."""

    def __init__(
        self,
        speak_fn: Callable[..., None],
        play_wav_fn: Optional[Callable[[Path], bool]] = None,
        log_path: str | Path = "app/assets/emergency_log.jsonl",
        alarm_path: str | Path = "app/assets/models/sos_alarm.wav",
        countdown_sec: int = 5,
        emergency_numbers: Optional[Dict[str, str]] = None,
        contacts: Optional[List[EmergencyContact]] = None,
        user_name: str = "",
        medical_notes: str = "",
        language: str = "en",
        emergency_priority: int = 0,
    ) -> None:
        self.speak_fn = speak_fn
        self.play_wav_fn = play_wav_fn
        self.log_path = Path(log_path)
        self.alarm_path = Path(alarm_path)
        self.countdown_sec = max(0, int(countdown_sec))
        self.emergency_numbers = dict(emergency_numbers or DEFAULT_EMERGENCY_NUMBERS)
        self.contacts = list(contacts or [])
        self.user_name = user_name
        self.medical_notes = medical_notes
        self.language = normalize_language(language)
        self.emergency_priority = emergency_priority

        self._lock = threading.Lock()
        self._state = "idle"  # idle | countdown | active | cancelled
        self._cancel_event = threading.Event()
        self._timer_thread: Optional[threading.Thread] = None

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def is_active_or_pending(self) -> bool:
        return self.state in ("countdown", "active")

    def set_language(self, language: str) -> str:
        self.language = normalize_language(language)
        return self.language

    def _say_emergency(self, text: str, lang: str) -> None:
        try:
            self.speak_fn(
                text,
                language=lang,
                priority=self.emergency_priority,
                interrupt=True,
            )
        except TypeError:
            self.speak_fn(text, lang)

    def build_alert_message(self, language: Optional[str] = None) -> str:
        """Build localized emergency announcement including numbers & medical info."""
        lang = normalize_language(language or self.language)
        primary_number = self.emergency_numbers.get("national_emergency", "112")
        parts = [get_text(lang, "emergency_active", number=primary_number)]
        if self.contacts:
            contact = self.contacts[0]
            parts.append(
                get_text(
                    lang,
                    "emergency_contact_info",
                    name=contact.name,
                    phone=contact.phone,
                )
            )
        if self.medical_notes:
            parts.append(
                get_text(lang, "emergency_medical", notes=self.medical_notes)
            )
        return " ".join(parts)

    def trigger(
        self,
        language: Optional[str] = None,
        reason: str = "voice_sos",
        blocking: bool = False,
    ) -> str:
        """Start an SOS countdown (cancellable by voice)."""
        lang = normalize_language(language or self.language)
        if self.countdown_sec == 0:
            return self.activate_immediately(language=lang, reason=reason)

        with self._lock:
            if self._state == "active":
                return self.build_alert_message(lang)
            self._state = "countdown"
            self._cancel_event.clear()

        prompt = get_text(lang, "emergency_countdown", seconds=self.countdown_sec)
        self._say_emergency(prompt, lang)

        def _countdown_worker() -> None:
            deadline = time.monotonic() + self.countdown_sec
            while time.monotonic() < deadline:
                if self._cancel_event.is_set():
                    return
                time.sleep(0.1)
            if not self._cancel_event.is_set():
                self.activate_immediately(language=lang, reason=reason)

        if blocking:
            _countdown_worker()
        else:
            self._timer_thread = threading.Thread(
                target=_countdown_worker, daemon=True
            )
            self._timer_thread.start()
        return prompt

    def cancel(self, language: Optional[str] = None) -> str:
        """Cancel a pending countdown or silence an active emergency state."""
        lang = normalize_language(language or self.language)
        with self._lock:
            was_pending = self._state in ("countdown", "active")
            self._cancel_event.set()
            self._state = "cancelled" if was_pending else "idle"

        if not was_pending:
            msg = get_text(lang, "emergency_not_active")
            self._say_emergency(msg, lang)
            return msg

        self._append_log(
            {
                "event": "emergency_cancelled",
                "language": lang,
                "status": "cancelled_by_user",
            }
        )
        msg = get_text(lang, "emergency_cancelled")
        self._say_emergency(msg, lang)
        return msg

    def activate_immediately(
        self,
        language: Optional[str] = None,
        reason: str = "voice_sos",
    ) -> str:
        """Activate offline alarm, log incident, and announce emergency info."""
        lang = normalize_language(language or self.language)
        with self._lock:
            self._state = "active"

        # Generate and attempt to play local siren WAV.
        alarm_played = False
        try:
            alarm_file = generate_alarm_wav(self.alarm_path, duration_sec=2.5)
            if self.play_wav_fn is not None:
                alarm_played = bool(self.play_wav_fn(alarm_file))
        except Exception as exc:
            logger.warning("Could not play alarm WAV: %s", exc)

        message = self.build_alert_message(lang)
        self._say_emergency(message, lang)

        entry = {
            "event": "emergency_triggered",
            "reason": reason,
            "language": lang,
            "user_name": self.user_name,
            "medical_notes": self.medical_notes,
            "numbers": self.emergency_numbers,
            "contacts": [
                {
                    "name": c.name,
                    "phone": c.phone,
                    "relationship": c.relationship,
                }
                for c in self.contacts
            ],
            "alarm_wav": str(self.alarm_path),
            "alarm_played": alarm_played,
            "offline_mode": True,
            "remote_dispatch_status": "queued_offline",
            "message": message,
        }
        self._append_log(entry)
        return message

    def _append_log(self, payload: Dict[str, object]) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **payload,
        }
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:
            logger.error("Failed to write emergency log: %s", exc)

    def get_log_entries(self) -> List[Dict[str, object]]:
        """Read all locally logged emergency events."""
        if not self.log_path.exists():
            return []
        entries: List[Dict[str, object]] = []
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return entries
