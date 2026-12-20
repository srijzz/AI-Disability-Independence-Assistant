"""Offline multilingual Text-to-Speech (English, Telugu, Hindi).

Uses espeak-ng as the primary offline backend because it ships built-in
support for English, Telugu, and Hindi across Linux, Windows, and macOS
without requiring internet access. Falls back to pyttsx3 when espeak-ng
is unavailable on the host machine.
"""

from __future__ import annotations

import itertools
import logging
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

from app.app.i18n import normalize_language

logger = logging.getLogger(__name__)

PRIORITY_EMERGENCY = 0
PRIORITY_HIGH = 1
PRIORITY_NORMAL = 2

# Preferred espeak-ng voice candidates in priority order per language.
_VOICE_PREFERENCES: Dict[str, List[str]] = {
    "en": ["en-in", "en-us", "en-gb", "en"],
    "te": ["te", "te-in"],
    "hi": ["hi", "hi-in"],
}


def find_espeak_binary() -> Optional[str]:
    """Locate espeak-ng or espeak executable on PATH."""
    for name in ("espeak-ng", "espeak"):
        path = shutil.which(name)
        if path:
            return path
    return None


def list_espeak_voices(binary: Optional[str] = None) -> List[str]:
    """Return installed espeak-ng voice codes (lowercase)."""
    exe = binary or find_espeak_binary()
    if not exe:
        return []
    try:
        proc = subprocess.run(
            [exe, "--voices"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    voices: List[str] = []
    for line in proc.stdout.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2:
            voices.append(parts[1].lower())
    return voices


def has_audio_output_device() -> bool:
    """Return True when an audio playback device appears available."""
    if os.name == "nt" or os.uname().sysname == "Darwin":
        return True
    snd_dir = Path("/dev/snd")
    if not snd_dir.exists():
        return False
    return any(snd_dir.glob("pcm*"))


@dataclass(order=True)
class _SpeechItem:
    priority: int
    seq: int
    text: str = ""
    lang: str = "en"
    done_event: Optional[threading.Event] = None


class OfflineTTS:
    """Thread-safe offline TTS engine supporting English, Telugu, and Hindi."""

    def __init__(
        self,
        language: str = "en",
        rate: int = 155,
        volume: int = 100,
        prefer_backend: str = "auto",
        mute: bool = False,
        on_speak: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        self.language = normalize_language(language)
        self.rate = max(80, min(350, int(rate)))
        self.volume = max(0, min(200, int(volume)))
        self.mute = mute
        self.on_speak = on_speak

        self._espeak_bin = find_espeak_binary()
        self._installed_voices = list_espeak_voices(self._espeak_bin)
        self._backend = self._select_backend(prefer_backend)
        self._audio_available = has_audio_output_device() and not mute

        self._queue: queue.PriorityQueue[_SpeechItem] = queue.PriorityQueue()
        self._seq = itertools.count()
        self._stop_event = threading.Event()
        self._proc_lock = threading.Lock()
        self._active_proc: Optional[subprocess.Popen[bytes]] = None
        self._pyttsx3_engine = None
        self._pyttsx3_lock = threading.Lock()

        self.last_spoken_text: str = ""
        self.last_spoken_lang: str = self.language
        self.history: List[tuple[str, str]] = []

        self._worker = threading.Thread(target=self._run_worker, daemon=True)
        self._worker.start()

    @property
    def backend(self) -> str:
        """Return active TTS backend name: 'espeak-ng', 'pyttsx3', or 'silent'."""
        return self._backend

    @property
    def supported_languages(self) -> List[str]:
        """Return language codes supported by the active offline backend."""
        if self._backend == "espeak-ng":
            langs = [
                code
                for code, prefs in _VOICE_PREFERENCES.items()
                if any(v in self._installed_voices for v in prefs)
            ]
            return langs or ["en"]
        return ["en", "te", "hi"] if self._backend == "pyttsx3" else []

    def _select_backend(self, prefer_backend: str) -> str:
        pref = (prefer_backend or "auto").lower()
        if pref == "silent":
            return "silent"
        if pref in ("espeak", "espeak-ng") and self._espeak_bin:
            return "espeak-ng"
        if pref == "pyttsx3":
            if self._can_import_pyttsx3():
                return "pyttsx3"
        # Auto selection: prefer espeak-ng for guaranteed offline EN/TE/HI support.
        if self._espeak_bin:
            return "espeak-ng"
        if self._can_import_pyttsx3():
            return "pyttsx3"
        return "silent"

    @staticmethod
    def _can_import_pyttsx3() -> bool:
        try:
            import pyttsx3  # noqa: F401

            return True
        except Exception:
            return False

    def _resolve_espeak_voice(self, lang: str) -> str:
        code = normalize_language(lang)
        prefs = _VOICE_PREFERENCES.get(code, ["en"])
        for candidate in prefs:
            if candidate in self._installed_voices:
                return candidate
        return prefs[0]

    def set_language(self, lang: str) -> str:
        """Update default speaking language."""
        self.language = normalize_language(lang)
        return self.language

    def speak(
        self,
        text: str,
        language: Optional[str] = None,
        priority: int = PRIORITY_NORMAL,
        block: bool = False,
        interrupt: bool = False,
    ) -> None:
        """Queue text to be spoken offline.

        Emergency priority automatically interrupts lower-priority speech.
        """
        cleaned = (text or "").strip()
        if not cleaned or self._stop_event.is_set():
            return
        lang = normalize_language(language or self.language)

        if interrupt or priority == PRIORITY_EMERGENCY:
            self.interrupt(clear_pending=True)

        done_event = threading.Event() if block else None
        item = _SpeechItem(
            priority=priority,
            seq=next(self._seq),
            text=cleaned,
            lang=lang,
            done_event=done_event,
        )
        self._queue.put(item)
        if block and done_event is not None:
            done_event.wait(timeout=30.0)

    def repeat_last(self, language: Optional[str] = None) -> Optional[str]:
        """Repeat the most recent spoken utterance."""
        if not self.last_spoken_text:
            return None
        self.speak(
            self.last_spoken_text,
            language=language or self.last_spoken_lang,
            priority=PRIORITY_HIGH,
        )
        return self.last_spoken_text

    def interrupt(self, clear_pending: bool = True) -> None:
        """Stop active playback and optionally drop queued non-emergency speech."""
        with self._proc_lock:
            if self._active_proc is not None and self._active_proc.poll() is None:
                try:
                    self._active_proc.terminate()
                except OSError:
                    pass
                self._active_proc = None

        if clear_pending:
            kept: List[_SpeechItem] = []
            while True:
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break
                if item.priority == PRIORITY_EMERGENCY:
                    kept.append(item)
                elif item.done_event is not None:
                    item.done_event.set()
            for item in kept:
                self._queue.put(item)

    def synthesize_to_wav(
        self,
        text: str,
        output_path: str | Path,
        language: Optional[str] = None,
    ) -> Path:
        """Synthesize offline speech directly to a WAV file (works headlessly)."""
        cleaned = (text or "").strip()
        if not cleaned:
            raise ValueError("Cannot synthesize empty text.")
        lang = normalize_language(language or self.language)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        if self._espeak_bin:
            voice = self._resolve_espeak_voice(lang)
            cmd = [
                self._espeak_bin,
                "-v",
                voice,
                "-s",
                str(self.rate),
                "-a",
                str(self.volume),
                "-w",
                str(out),
                cleaned,
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode != 0 or not out.exists() or out.stat().st_size <= 44:
                raise RuntimeError(
                    f"espeak-ng failed for lang={lang}: {proc.stderr.strip()}"
                )
            return out

        if self._backend == "pyttsx3":
            with self._pyttsx3_lock:
                engine = self._get_pyttsx3_engine()
                engine.setProperty("rate", self.rate)
                engine.setProperty("volume", min(1.0, self.volume / 100.0))
                engine.save_to_file(cleaned, str(out))
                engine.runAndWait()
            if not out.exists() or out.stat().st_size <= 44:
                raise RuntimeError(f"pyttsx3 failed to write WAV for lang={lang}")
            return out

        raise RuntimeError(
            "No offline TTS engine available. Install espeak-ng or pyttsx3."
        )

    def play_wav_file(self, wav_path: str | Path) -> bool:
        """Play a local WAV file if audio hardware is available."""
        path = Path(wav_path)
        if not path.exists():
            return False
        if not self._audio_available:
            return False
        try:
            import numpy as np
            import sounddevice as sd

            with wave.open(str(path), "rb") as wf:
                channels = wf.getnchannels()
                sample_rate = wf.getframerate()
                sample_width = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            if sample_width == 2:
                audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            else:
                return False
            if channels > 1:
                audio = audio.reshape(-1, channels)
            sd.play(audio, samplerate=sample_rate)
            sd.wait()
            return True
        except Exception as exc:
            logger.debug("Audio playback skipped: %s", exc)
            return False

    def _get_pyttsx3_engine(self):
        if self._pyttsx3_engine is None:
            import pyttsx3

            self._pyttsx3_engine = pyttsx3.init()
        return self._pyttsx3_engine

    def _speak_now(self, text: str, lang: str) -> None:
        self.last_spoken_text = text
        self.last_spoken_lang = lang
        self.history.append((lang, text))
        if len(self.history) > 50:
            self.history.pop(0)

        if self.on_speak is not None:
            try:
                self.on_speak(text, lang)
            except Exception as exc:
                logger.debug("TTS callback error: %s", exc)

        if not self._audio_available or self._backend == "silent":
            return

        if self._backend == "espeak-ng" and self._espeak_bin:
            voice = self._resolve_espeak_voice(lang)
            cmd = [
                self._espeak_bin,
                "-v",
                voice,
                "-s",
                str(self.rate),
                "-a",
                str(self.volume),
                text,
            ]
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                with self._proc_lock:
                    self._active_proc = proc
                proc.wait(timeout=30)
            except (OSError, subprocess.SubprocessError) as exc:
                logger.warning("espeak-ng playback failed: %s", exc)
            finally:
                with self._proc_lock:
                    self._active_proc = None
            return

        if self._backend == "pyttsx3":
            try:
                with self._pyttsx3_lock:
                    engine = self._get_pyttsx3_engine()
                    self._select_pyttsx3_voice(engine, lang)
                    engine.setProperty("rate", self.rate)
                    engine.setProperty("volume", min(1.0, self.volume / 100.0))
                    engine.say(text)
                    engine.runAndWait()
            except Exception as exc:
                logger.warning("pyttsx3 playback failed: %s", exc)

    @staticmethod
    def _select_pyttsx3_voice(engine, lang: str) -> None:
        code = normalize_language(lang)
        tokens = {
            "en": ("english", "en-in", "en_us", "en-us", "en-gb"),
            "te": ("telugu", "te-in", "te_in"),
            "hi": ("hindi", "hi-in", "hi_in"),
        }.get(code, ("english",))
        try:
            for voice in engine.getProperty("voices") or []:
                blob = f"{getattr(voice, 'id', '')} {getattr(voice, 'name', '')}".lower()
                if any(tok in blob for tok in tokens):
                    engine.setProperty("voice", voice.id)
                    return
        except Exception:
            return

    def _run_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                if item.text:
                    self._speak_now(item.text, item.lang)
            finally:
                if item.done_event is not None:
                    item.done_event.set()
                self._queue.task_done()

    def close(self) -> None:
        """Stop background worker cleanly."""
        self._stop_event.set()
        self.interrupt(clear_pending=True)
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)

    def __enter__(self) -> "OfflineTTS":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def create_temp_wav_path(prefix: str = "tts_") -> Path:
    """Create a temporary WAV path for synthesis/testing."""
    fd, raw_path = tempfile.mkstemp(prefix=prefix, suffix=".wav")
    os.close(fd)
    return Path(raw_path)
