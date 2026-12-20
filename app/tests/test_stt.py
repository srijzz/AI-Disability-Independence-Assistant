"""Tests for offline multilingual Speech-to-Text (EN, TE, HI)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.app.config import MODELS_DIR
from app.app.speech_to_text.speech import (
    AudioDeviceError,
    ModelNotFoundError,
    OfflineSTT,
    save_wav,
)
from app.app.text_to_speech.voice import OfflineTTS

WHISPER_DIR = MODELS_DIR / "whisper"


def test_stt_missing_model_fails_offline(tmp_path: Path) -> None:
    stt = OfflineSTT(model_size="base", model_dir=tmp_path / "empty", offline_only=True)
    with pytest.raises(ModelNotFoundError):
        stt.load_model()


def test_stt_silence_returns_empty_without_loading() -> None:
    stt = OfflineSTT(model_size="base", model_dir="/nonexistent", offline_only=True)
    silent = np.zeros(16000, dtype=np.float32)
    result = stt.transcribe_array(silent, sample_rate=16000, language="en")
    assert result.text == ""
    assert not stt.is_loaded


def test_stt_transcribes_english_wav_offline(tmp_path: Path) -> None:
    wav_path = tmp_path / "en_cmd.wav"
    with OfflineTTS(language="en", mute=True) as tts:
        tts.synthesize_to_wav("start detection", wav_path, language="en")

    stt = OfflineSTT(model_size="base", model_dir=WHISPER_DIR, offline_only=True)
    result = stt.transcribe_file(wav_path, language="en")
    print(f"[EN STT] {result}")
    assert result.text
    assert any(tok in result.text.lower() for tok in ("start", "detect"))


def test_stt_transcribes_telugu_and_hindi_offline(tmp_path: Path) -> None:
    stt = OfflineSTT(model_size="base", model_dir=WHISPER_DIR, offline_only=True)
    with OfflineTTS(mute=True) as tts:
        te_wav = tts.synthesize_to_wav(
            "నమస్కారం సహాయం కావాలి", tmp_path / "te.wav", language="te"
        )
        hi_wav = tts.synthesize_to_wav(
            "नमस्ते मदद चाहिए", tmp_path / "hi.wav", language="hi"
        )

    te_res = stt.transcribe_file(te_wav, language="te")
    hi_res = stt.transcribe_file(hi_wav, language="hi")
    print(f"[TE STT] {te_res}")
    print(f"[HI STT] {hi_res}")
    assert te_res.language == "te"
    assert hi_res.language == "hi"
    assert te_res.duration_sec > 0.5
    assert hi_res.duration_sec > 0.5


def test_stt_save_wav_and_missing_mic(tmp_path: Path) -> None:
    tone = 0.1 * np.sin(2 * np.pi * 440 * np.arange(8000) / 16000).astype(np.float32)
    out = save_wav(tone, tmp_path / "tone.wav", sample_rate=16000)
    assert out.exists() and out.stat().st_size > 16000

    stt = OfflineSTT(model_size="base", model_dir=WHISPER_DIR, offline_only=True)
    if not Path("/dev/snd").exists() or not list(Path("/dev/snd").glob("pcm*")):
        with pytest.raises(AudioDeviceError):
            stt.record_utterance(max_seconds=0.5, wait_for_speech_seconds=0.2)
