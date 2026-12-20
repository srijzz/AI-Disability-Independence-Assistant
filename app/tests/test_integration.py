"""End-to-end offline integration tests combining all 5 modules."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from app.app.config import AppConfig, MODELS_DIR
from app.app.speech_to_text.speech import OfflineSTT, TranscriptionResult
from app.app.text_to_speech.voice import OfflineTTS
from app.app.voice_assistant.assistant import VoiceAssistant

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_main_cli_offline_sequence() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "main.py"),
            "--no-window",
            "--command",
            "status",
            "--command",
            "switch to telugu",
            "--command",
            "switch to hindi",
            "--command",
            "help",
            "--command",
            "exit",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "English" in proc.stdout
    assert "తెలుగు" in proc.stdout
    assert "हिंदी" in proc.stdout


def test_full_voice_roundtrip_offline(tmp_path: Path) -> None:
    """Synthesize spoken WAV -> transcribe with offline Whisper -> execute command -> TTS."""
    wav_path = tmp_path / "cmd_help.wav"
    tts = OfflineTTS(language="en", mute=True)
    stt = OfflineSTT(
        model_size="base",
        model_dir=MODELS_DIR / "whisper",
        offline_only=True,
    )
    tts.synthesize_to_wav("what time is it", wav_path, language="en")

    class _ReplaySTT(OfflineSTT):
        def __init__(self, inner: OfflineSTT, paths: list[Path]) -> None:
            self._inner = inner
            self._paths = list(paths)

        def listen_once(self, max_seconds: float = 6.0, language=None) -> TranscriptionResult:
            if not self._paths:
                return TranscriptionResult(
                    text="exit",
                    language="en",
                    language_probability=1.0,
                    duration_sec=0.5,
                )
            return self._inner.transcribe_file(self._paths.pop(0), language="en")

    config = AppConfig(
        language="en",
        offline_only=True,
        show_video_window=False,
        yolo_model_path=MODELS_DIR / "yolov8n.pt",
        whisper_model_dir=MODELS_DIR / "whisper",
        emergency_log_path=tmp_path / "em.jsonl",
    )
    assistant = VoiceAssistant(
        config=config,
        tts=tts,
        stt=_ReplaySTT(stt, [wav_path]),
    )
    replies = assistant.run_voice_loop(max_turns=3)
    assert len(replies) >= 2
    assert any("time is" in r.lower() for r in replies), replies
    assert assistant.should_exit is True
