"""Offline multilingual Speech-to-Text (English, Telugu, Hindi).

Uses faster-whisper (CTranslate2 int8 on CPU) so a single local model
supports English, Telugu, and Hindi without requiring an internet connection.
Audio capture uses sounddevice with simple RMS energy-based endpointing so
users can speak naturally without pressing buttons.
"""

from __future__ import annotations

import logging
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from app.app.i18n import normalize_language

logger = logging.getLogger(__name__)


class AudioDeviceError(RuntimeError):
    """Raised when microphone input is unavailable."""


class ModelNotFoundError(FileNotFoundError):
    """Raised when the offline Whisper model has not been downloaded locally."""


@dataclass
class TranscriptionResult:
    """Structured speech transcription output."""

    text: str
    language: str
    language_probability: float
    duration_sec: float


def _has_local_whisper_files(directory: Path) -> bool:
    return directory.is_dir() and (directory / "model.bin").exists()


class OfflineSTT:
    """Offline Speech-to-Text engine using faster-whisper."""

    def __init__(
        self,
        model_size: str = "base",
        model_dir: str | Path = "app/assets/models/whisper",
        language: Optional[str] = None,
        compute_type: str = "int8",
        device: str = "cpu",
        sample_rate: int = 16000,
        offline_only: bool = True,
        input_device: Optional[int] = None,
        energy_threshold: float = 0.015,
        silence_seconds: float = 1.2,
    ) -> None:
        self.model_size = model_size
        self.model_dir = Path(model_dir)
        self.language = normalize_language(language) if language else None
        self.compute_type = compute_type
        self.device = device
        self.sample_rate = sample_rate
        self.offline_only = offline_only
        self.input_device = input_device
        self.energy_threshold = energy_threshold
        self.silence_seconds = silence_seconds
        self._model = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def set_language(self, language: Optional[str]) -> Optional[str]:
        """Set expected transcription language ('en', 'te', 'hi', or None for auto)."""
        self.language = normalize_language(language) if language else None
        return self.language

    def _resolve_model_target(self) -> str:
        """Prefer explicit local model subfolder if present, else model_size."""
        candidate = self.model_dir / self.model_size
        if _has_local_whisper_files(candidate):
            return str(candidate)
        if _has_local_whisper_files(self.model_dir):
            return str(self.model_dir)
        return self.model_size

    def load_model(self) -> None:
        """Load the offline faster-whisper model into memory."""
        if self._model is not None:
            return
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ImportError(
                "faster-whisper is not installed. Run: pip install -r requirements.txt"
            ) from exc

        target = self._resolve_model_target()
        kwargs = {
            "device": self.device,
            "compute_type": self.compute_type,
            "local_files_only": self.offline_only,
        }
        if target == self.model_size:
            self.model_dir.mkdir(parents=True, exist_ok=True)
            kwargs["download_root"] = str(self.model_dir)

        try:
            self._model = WhisperModel(target, **kwargs)
        except Exception as exc:
            raise ModelNotFoundError(
                f"Offline Whisper model '{self.model_size}' not found in "
                f"'{self.model_dir}'. Run scripts/download_models.py once while online."
            ) from exc
        logger.info("Loaded offline Whisper model: %s", target)

    def transcribe_file(
        self,
        audio_path: str | Path,
        language: Optional[str] = None,
    ) -> TranscriptionResult:
        """Transcribe a local audio file (WAV, etc.) completely offline.

        Decodes WAV natively via stdlib wave (and falls back to ffmpeg for
        other formats) so faster-whisper works cleanly even with newer PyAV
        releases that removed ``metadata_errors``.
        """
        path = Path(audio_path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")

        audio, sample_rate = _load_audio_file(path, target_rate=16000)
        return self.transcribe_array(
            audio,
            sample_rate=sample_rate,
            language=language,
        )

    def transcribe_array(
        self,
        audio: np.ndarray,
        sample_rate: Optional[int] = None,
        language: Optional[str] = None,
    ) -> TranscriptionResult:
        """Transcribe a mono float32 audio array completely offline."""
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return TranscriptionResult(
                text="",
                language=language or self.language or "en",
                language_probability=0.0,
                duration_sec=0.0,
            )

        sr = sample_rate or self.sample_rate
        if sr != 16000:
            from scipy.signal import resample_poly
            import math

            gcd = math.gcd(16000, sr)
            arr = resample_poly(arr, 16000 // gcd, sr // gcd).astype(np.float32)
            sr = 16000

        # Skip near-silent buffers immediately to avoid hallucinated words.
        rms = float(np.sqrt(np.mean(np.square(arr))))
        duration = float(arr.size / sr)
        if rms < 0.002:
            return TranscriptionResult(
                text="",
                language=language or self.language or "en",
                language_probability=0.0,
                duration_sec=duration,
            )

        self.load_model()
        lang_hint = normalize_language(language) if language else self.language
        prompt_hints = {
            "en": "Voice commands: start detection, stop detection, what do you see, status, help, emergency, cancel, time, repeat, exit.",
            "hi": "वॉयस कमांड: नमस्ते, मदद चाहिए, डिटेक्शन शुरू करो, सामने क्या है, आपातकाल, रद्द।",
        }
        segments, info = self._model.transcribe(
            arr,
            language=lang_hint,
            beam_size=3,
            vad_filter=False,
            condition_on_previous_text=False,
            repetition_penalty=1.1,
            initial_prompt=prompt_hints.get(lang_hint) if lang_hint else None,
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        detected_lang = getattr(info, "language", None) or lang_hint or "en"
        prob = float(getattr(info, "language_probability", 0.0) or 0.0)
        return TranscriptionResult(
            text=text,
            language=detected_lang,
            language_probability=prob,
            duration_sec=duration,
        )

    def record_utterance(
        self,
        max_seconds: float = 6.0,
        silence_seconds: Optional[float] = None,
        wait_for_speech_seconds: float = 4.0,
    ) -> np.ndarray:
        """Record a single spoken utterance from the laptop microphone."""
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise AudioDeviceError(
                "sounddevice is not installed. Run: pip install -r requirements.txt"
            ) from exc

        try:
            devices = sd.query_devices()
            has_input = any(d.get("max_input_channels", 0) > 0 for d in devices)
            if not has_input:
                raise AudioDeviceError("No microphone input device detected.")
        except AudioDeviceError:
            raise
        except Exception as exc:
            raise AudioDeviceError(f"Unable to query audio devices: {exc}") from exc

        block_duration = 0.1
        block_size = int(self.sample_rate * block_duration)
        stop_silence = silence_seconds if silence_seconds is not None else self.silence_seconds

        chunks: list[np.ndarray] = []
        speech_started = False
        silence_elapsed = 0.0
        start_time = time.monotonic()

        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=block_size,
                device=self.input_device,
            ) as stream:
                while True:
                    elapsed = time.monotonic() - start_time
                    if not speech_started and elapsed >= wait_for_speech_seconds:
                        break
                    if elapsed >= max_seconds:
                        break

                    data, _overflowed = stream.read(block_size)
                    frame = data[:, 0].copy()
                    rms = float(np.sqrt(np.mean(np.square(frame))))

                    if rms >= self.energy_threshold:
                        speech_started = True
                        silence_elapsed = 0.0
                        chunks.append(frame)
                    elif speech_started:
                        chunks.append(frame)
                        silence_elapsed += block_duration
                        if silence_elapsed >= stop_silence:
                            break
        except Exception as exc:
            raise AudioDeviceError(f"Microphone capture failed: {exc}") from exc

        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks)

    def listen_once(
        self,
        max_seconds: float = 6.0,
        language: Optional[str] = None,
    ) -> TranscriptionResult:
        """Capture one spoken command from the mic and transcribe offline."""
        audio = self.record_utterance(max_seconds=max_seconds)
        return self.transcribe_array(audio, sample_rate=self.sample_rate, language=language)


def _load_audio_file(audio_path: Path, target_rate: int = 16000) -> tuple[np.ndarray, int]:
    """Decode a local audio file into mono float32 PCM samples."""
    import shutil
    import subprocess

    if audio_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as wf:
                channels = wf.getnchannels()
                sample_rate = wf.getframerate()
                sample_width = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            if sample_width == 2:
                audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            elif sample_width == 1:
                audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            elif sample_width == 4:
                audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
            else:
                audio = np.zeros(0, dtype=np.float32)
            if channels > 1 and audio.size:
                audio = audio.reshape(-1, channels).mean(axis=1)
            return audio.astype(np.float32), sample_rate
        except wave.Error:
            pass  # Fall through to ffmpeg for compressed/non-PCM WAV containers.

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            f"Unsupported audio format '{audio_path.suffix}' and ffmpeg is not installed."
        )
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-threads",
            "0",
            "-i",
            str(audio_path),
            "-f",
            "s16le",
            "-ac",
            "1",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(target_rate),
            "-",
        ],
        capture_output=True,
        check=False,
        timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed to decode '{audio_path}': {proc.stderr.decode(errors='ignore')}")
    audio = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return audio, target_rate


def save_wav(audio: np.ndarray, output_path: str | Path, sample_rate: int = 16000) -> Path:
    """Save a mono float32 numpy audio array as a 16-bit PCM WAV file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return path
