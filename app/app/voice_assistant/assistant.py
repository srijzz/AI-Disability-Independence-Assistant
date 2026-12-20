"""Hands-free multilingual Voice Assistant orchestrator (English, Telugu, Hindi).

Connects offline STT, offline TTS, real-time Object Detection, and Emergency
Support so users control every feature purely through voice commands.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from app.app.config import AppConfig
from app.app.emergency_support.emergency import EmergencySupport
from app.app.i18n import get_text, normalize_language
from app.app.object_detection.detection import (
    CameraUnavailableError,
    DetectionModelMissingError,
    ObjectDetector,
    RealtimeDetector,
)
from app.app.speech_to_text.speech import AudioDeviceError, ModelNotFoundError, OfflineSTT
from app.app.text_to_speech.voice import OfflineTTS, PRIORITY_HIGH, PRIORITY_NORMAL

logger = logging.getLogger(__name__)


@dataclass
class ParsedCommand:
    """Result of interpreting a spoken command string."""

    intent: str
    target_language: Optional[str] = None
    raw_text: str = ""


# Keyword phrases cover native script + common English/transliterated variants.
_CANCEL_PHRASES: Tuple[str, ...] = (
    "cancel",
    "stop emergency",
    "stop alarm",
    "false alarm",
    "i am okay",
    "i am safe",
    "రద్దు",
    "ఆపు",
    "అలారం ఆపు",
    "నేను బాగున్నాను",
    "रद्द",
    "बंद करो अलार्म",
    "अलार्म बंद",
    "मैं ठीक हूँ",
    "मैं ठीक हूं",
    "raddu",
    "radd",
)

_EMERGENCY_PHRASES: Tuple[str, ...] = (
    "emergency",
    "sos",
    "help me",
    "i need help",
    "call police",
    "call ambulance",
    "danger",
    "accident",
    "save me",
    "fallen",
    "అత్యవసరం",
    "కాపాడండి",
    "సహాయం చేయండి",
    "సహాయం కావాలి",
    "ఎమర్జెన్సీ",
    "అంబులెన్స్",
    "పోలీస్",
    "ఆపద",
    "आपातकाल",
    "इमरजेंसी",
    "बचाओ",
    "मदद करो",
    "मदद चाहिए",
    "एंबुलेंस",
    "पुलिस बुलाओ",
    "खतरा",
    "atyavasaram",
    "kapadandi",
    "bachao",
    "madad karo",
)

_EXIT_PHRASES: Tuple[str, ...] = (
    "exit",
    "quit",
    "goodbye",
    "bye",
    "close app",
    "shut down",
    "turn off assistant",
    "నిష్క్రమించు",
    "బై",
    "బంద్ చేయి",
    "వీడ్కోలు",
    "యాప్ మూసివేయి",
    "बाहर निकलो",
    "अलविदा",
    "ऐप बंद करो",
    "बंद हो जाओ",
    "alvida",
    "bye bye",
)

_START_DETECTION_PHRASES: Tuple[str, ...] = (
    "start detection",
    "detect objects",
    "object detection",
    "start camera",
    "turn on camera",
    "enable camera",
    "scan surroundings",
    "watch ahead",
    "డిటెక్షన్ ప్రారంభించు",
    "వస్తువులను గుర్తించు",
    "వస్తువులు గుర్తించు",
    "కెమెరా ఆన్",
    "కెమెరా ప్రారంభించు",
    "ऑब्जेक्ट डिटेक्शन",
    "डिटेक्शन शुरू",
    "वस्तु पहचान",
    "कैमरा चालू",
    "कैमरा शुरू",
    "detection shuru",
    "camera on",
)

_STOP_DETECTION_PHRASES: Tuple[str, ...] = (
    "stop detection",
    "stop camera",
    "turn off camera",
    "disable camera",
    "pause detection",
    "డిటెక్షన్ ఆపు",
    "గుర్తింపు ఆపు",
    "కెమెరా ఆపు",
    "కెమెరా బంద్",
    "डिटेक्शन बंद",
    "कैमरा बंद",
    "पहचान बंद",
    "detection band",
    "camera off",
)

_DESCRIBE_PHRASES: Tuple[str, ...] = (
    "what do you see",
    "what is in front",
    "what's in front",
    "what is ahead",
    "describe scene",
    "describe",
    "look around",
    "tell me what you see",
    "ముందు ఏముంది",
    "చుట్టూ ఏముంది",
    "ఏం కనిపిస్తుంది",
    "ఏమి కనిపిస్తున్నాయి",
    "చూడు",
    "सामने क्या है",
    "क्या दिख रहा है",
    "आसपास क्या है",
    "देखकर बताओ",
    "mundu emundi",
    "samne kya hai",
)

_REPEAT_PHRASES: Tuple[str, ...] = (
    "repeat",
    "say again",
    "say that again",
    "pardon",
    "మళ్ళీ చెప్పు",
    "మళ్లీ చెప్పు",
    "తిరిగి చెప్పు",
    "दोहराओ",
    "फिर से बोलो",
    "दोबारा बोलो",
    "malli cheppu",
    "phir se bolo",
)

_TIME_PHRASES: Tuple[str, ...] = (
    "what time",
    "time now",
    "tell me the time",
    "time",
    "సమయం",
    "టైమ్",
    "ఇప్పుడు ఎంత",
    "समय",
    "टाइम",
    "कितने बजे",
    "samayam",
    "samay",
)

_DATE_PHRASES: Tuple[str, ...] = (
    "what date",
    "today's date",
    "date today",
    "date",
    "తేదీ",
    "ఈరోజు తేదీ",
    "तारीख",
    "आज की तारीख",
    "दिनांक",
    "tareekh",
)

_STATUS_PHRASES: Tuple[str, ...] = (
    "status",
    "system status",
    "are you ready",
    "offline mode",
    "స్థితి",
    "స్టేటస్",
    "సిస్టమ్ స్థితి",
    "स्थिति",
    "स्टेटस",
    "सिस्टम स्थिति",
)

_HELP_PHRASES: Tuple[str, ...] = (
    "help",
    "commands",
    "what can you do",
    "options",
    "instructions",
    "హెల్ప్",
    "కమాండ్స్",
    "సూచనలు",
    "हेल्प",
    "कमांड",
    "विकल्प",
    "निर्देश",
)

_LANGUAGE_PATTERNS: Dict[str, Tuple[str, ...]] = {
    "te": (
        "switch to telugu",
        "speak telugu",
        "speak in telugu",
        "telugu language",
        "in telugu",
        "telugu",
        "తెలుగులో మాట్లాడు",
        "తెలుగు మార్చు",
        "తెలుగులోకి",
        "తెలుగు",
        "तेलुगु में बोलो",
        "तेलुगु",
        "तेलुगू",
    ),
    "hi": (
        "switch to hindi",
        "speak hindi",
        "speak in hindi",
        "hindi language",
        "in hindi",
        "hindi",
        "హిందీలో మాట్లాడు",
        "హిందీ మార్చు",
        "హిందీ",
        "हिंदी में बोलो",
        "हिन्दी में बोलो",
        "हिंदी भाषा",
        "हिंदी",
        "हिन्दी",
    ),
    "en": (
        "switch to english",
        "speak english",
        "speak in english",
        "english language",
        "in english",
        "english",
        "ఇంగ్లీష్ లో మాట్లాడు",
        "ఇంగ్లీష్ మార్చు",
        "ఇంగ్లీష్",
        "ఆంగ్లం",
        "इंग्लिश में बोलो",
        "अंग्रेजी में बोलो",
        "इंग्लिश",
        "अंग्रेजी",
        "अंग्रेज़ी",
    ),
}


def _contains_any(text: str, phrases: Tuple[str, ...]) -> bool:
    return any(p in text for p in phrases)


def parse_command(text: str, current_lang: str = "en") -> ParsedCommand:
    """Classify a spoken command in English, Telugu, or Hindi."""
    cleaned = " ".join((text or "").strip().lower().split())
    if not cleaned:
        return ParsedCommand(intent="empty", raw_text="")

    # Highest safety priority: cancel or trigger emergency alerts.
    if _contains_any(cleaned, _CANCEL_PHRASES):
        return ParsedCommand(intent="emergency_cancel", raw_text=text)
    if _contains_any(cleaned, _EMERGENCY_PHRASES):
        return ParsedCommand(intent="emergency_trigger", raw_text=text)

    # Language switching works from any active language.
    for lang_code, patterns in _LANGUAGE_PATTERNS.items():
        if _contains_any(cleaned, patterns):
            return ParsedCommand(
                intent="switch_language",
                target_language=lang_code,
                raw_text=text,
            )

    if _contains_any(cleaned, _EXIT_PHRASES):
        return ParsedCommand(intent="exit", raw_text=text)
    if _contains_any(cleaned, _STOP_DETECTION_PHRASES):
        return ParsedCommand(intent="stop_detection", raw_text=text)
    if _contains_any(cleaned, _START_DETECTION_PHRASES):
        return ParsedCommand(intent="start_detection", raw_text=text)
    if _contains_any(cleaned, _DESCRIBE_PHRASES):
        return ParsedCommand(intent="describe_scene", raw_text=text)
    if _contains_any(cleaned, _REPEAT_PHRASES):
        return ParsedCommand(intent="repeat", raw_text=text)
    if _contains_any(cleaned, _TIME_PHRASES):
        return ParsedCommand(intent="time", raw_text=text)
    if _contains_any(cleaned, _DATE_PHRASES):
        return ParsedCommand(intent="date", raw_text=text)
    if _contains_any(cleaned, _STATUS_PHRASES):
        return ParsedCommand(intent="status", raw_text=text)
    if _contains_any(cleaned, _HELP_PHRASES):
        return ParsedCommand(intent="help", raw_text=text)

    return ParsedCommand(intent="unknown", raw_text=text)


class VoiceAssistant:
    """Hands-free controller coordinating all assistant modules offline."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        tts: Optional[OfflineTTS] = None,
        stt: Optional[OfflineSTT] = None,
        detector: Optional[ObjectDetector] = None,
        realtime_detector: Optional[RealtimeDetector] = None,
        emergency: Optional[EmergencySupport] = None,
    ) -> None:
        self.config = config or AppConfig()
        self.language = normalize_language(self.config.language)
        self.should_exit = False

        self.tts = tts or OfflineTTS(
            language=self.language,
            rate=self.config.tts_rate,
            volume=self.config.tts_volume,
            prefer_backend=self.config.tts_prefer_backend,
        )
        self.stt = stt or OfflineSTT(
            model_size=self.config.whisper_model_size,
            model_dir=self.config.whisper_model_dir,
            language=None,  # Auto-detect EN/TE/HI commands so switching works seamlessly.
            compute_type=self.config.whisper_compute_type,
            sample_rate=self.config.sample_rate,
            offline_only=self.config.offline_only,
            input_device=self.config.input_device,
            energy_threshold=self.config.listen_energy_threshold,
            silence_seconds=self.config.listen_silence_seconds,
        )
        self.detector = detector or ObjectDetector(
            model_path=self.config.yolo_model_path,
            confidence=self.config.detection_confidence,
            offline_only=self.config.offline_only,
        )
        self.realtime_detector = realtime_detector or RealtimeDetector(
            detector=self.detector,
            source=self.config.camera_index,
            language=self.language,
            cooldown_sec=self.config.detection_cooldown_sec,
            frame_skip=self.config.detection_frame_skip,
            show_window=self.config.show_video_window,
            on_announce=self._on_detection_announce,
        )
        self.emergency = emergency or EmergencySupport(
            speak_fn=self.tts.speak,
            play_wav_fn=self.tts.play_wav_file,
            log_path=self.config.emergency_log_path,
            countdown_sec=self.config.emergency_countdown_sec,
            emergency_numbers=self.config.emergency_numbers,
            contacts=self.config.emergency_contacts,
            user_name=self.config.user_name,
            medical_notes=self.config.medical_notes,
            language=self.language,
        )

    def _on_detection_announce(self, message: str, language: str) -> None:
        # Never talk over an active emergency countdown or SOS siren.
        if self.emergency.is_active_or_pending:
            return
        self.tts.speak(message, language=language, priority=PRIORITY_NORMAL)

    def _respond(self, message: str, priority: int = PRIORITY_HIGH, block: bool = False) -> str:
        self.tts.speak(message, language=self.language, priority=priority, block=block)
        return message

    def switch_language(self, lang: str) -> str:
        """Switch spoken and UI language across all modules."""
        self.language = normalize_language(lang)
        self.tts.set_language(self.language)
        self.realtime_detector.set_language(self.language)
        self.emergency.set_language(self.language)
        return self._respond(get_text(self.language, "lang_switched"))

    def handle_text_command(self, text: str) -> str:
        """Parse and execute a single voice command string."""
        cmd = parse_command(text, current_lang=self.language)
        logger.info("Command intent=%s raw=%r", cmd.intent, cmd.raw_text)

        if cmd.intent == "empty":
            return ""

        if cmd.intent == "emergency_cancel":
            return self.emergency.cancel(language=self.language)

        if cmd.intent == "emergency_trigger":
            if self.realtime_detector.is_running:
                self.realtime_detector.stop()
            return self.emergency.trigger(language=self.language, reason="voice_sos")

        if cmd.intent == "switch_language" and cmd.target_language:
            return self.switch_language(cmd.target_language)

        if cmd.intent == "start_detection":
            if self.realtime_detector.is_running:
                return self._respond(get_text(self.language, "detection_already_on"))
            try:
                self.realtime_detector.start()
            except DetectionModelMissingError:
                return self._respond(get_text(self.language, "model_missing"))
            except CameraUnavailableError:
                return self._respond(get_text(self.language, "camera_unavailable"))
            return self._respond(get_text(self.language, "detection_started"))

        if cmd.intent == "stop_detection":
            if not self.realtime_detector.is_running:
                return self._respond(get_text(self.language, "detection_already_off"))
            self.realtime_detector.stop()
            return self._respond(get_text(self.language, "detection_stopped"))

        if cmd.intent == "describe_scene":
            try:
                summary = self.realtime_detector.describe_now(language=self.language)
            except DetectionModelMissingError:
                return self._respond(get_text(self.language, "model_missing"))
            except CameraUnavailableError:
                return self._respond(get_text(self.language, "camera_unavailable"))
            return self._respond(summary)

        if cmd.intent == "repeat":
            repeated = self.tts.repeat_last(language=self.language)
            if repeated is None:
                return self._respond(get_text(self.language, "nothing_to_repeat"))
            return repeated

        if cmd.intent == "time":
            now_str = datetime.now().strftime("%I:%M %p").lstrip("0")
            return self._respond(get_text(self.language, "time_now", time=now_str))

        if cmd.intent == "date":
            today_str = datetime.now().strftime("%d %B %Y")
            return self._respond(get_text(self.language, "date_today", date=today_str))

        if cmd.intent == "status":
            det_key = "state_on" if self.realtime_detector.is_running else "state_off"
            msg = get_text(
                self.language,
                "status_msg",
                det_state=get_text(self.language, det_key),
            )
            return self._respond(msg)

        if cmd.intent == "help":
            return self._respond(get_text(self.language, "help_commands"))

        if cmd.intent == "exit":
            self.should_exit = True
            reply = self._respond(get_text(self.language, "goodbye"), block=True)
            self.shutdown()
            return reply

        return self._respond(get_text(self.language, "unknown_command"))

    def run_voice_loop(self, max_turns: Optional[int] = None) -> List[str]:
        """Run the hands-free voice command loop until exit command or Ctrl+C."""
        responses: List[str] = []
        welcome = get_text(self.language, "welcome")
        self.tts.speak(welcome, language=self.language, priority=PRIORITY_HIGH, block=True)
        print(welcome)

        turns = 0
        try:
            while not self.should_exit:
                if max_turns is not None and turns >= max_turns:
                    break
                turns += 1
                try:
                    result = self.stt.listen_once(
                        max_seconds=self.config.listen_max_seconds
                    )
                except ModelNotFoundError as exc:
                    msg = get_text(self.language, "stt_model_missing")
                    print(f"[STT Error] {exc}")
                    self._respond(msg, block=True)
                    break
                except AudioDeviceError as exc:
                    print(f"[Audio Error] {exc}")
                    break

                if not result.text:
                    continue
                print(f"[{result.language}] Heard: {result.text}")
                reply = self.handle_text_command(result.text)
                if reply:
                    print(f"[{self.language}] Assistant: {reply}")
                    responses.append(reply)
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown()
        return responses

    def shutdown(self) -> None:
        """Cleanly stop camera detection and TTS worker."""
        self.realtime_detector.stop()
        self.tts.close()
