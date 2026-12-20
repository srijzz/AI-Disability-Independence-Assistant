"""Central configuration for the AI Disability Independence Assistant."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = PROJECT_ROOT / "app" / "assets"
MODELS_DIR = ASSETS_DIR / "models"

SUPPORTED_LANGUAGES: Dict[str, str] = {
    "en": "English",
    "te": "Telugu",
    "hi": "Hindi",
}

DEFAULT_EMERGENCY_NUMBERS: Dict[str, str] = {
    "national_emergency": "112",
    "ambulance": "108",
    "police": "100",
    "fire": "101",
}


@dataclass
class EmergencyContact:
    """Represents a trusted local emergency contact."""

    name: str
    phone: str
    relationship: str = ""


@dataclass
class AppConfig:
    """Runtime configuration supporting fully offline execution."""

    language: str = field(default_factory=lambda: os.getenv("ASSISTANT_LANG", "en"))
    offline_only: bool = field(
        default_factory=lambda: os.getenv("ASSISTANT_OFFLINE_ONLY", "1") != "0"
    )
    camera_index: int = field(
        default_factory=lambda: int(os.getenv("ASSISTANT_CAMERA_INDEX", "0"))
    )
    yolo_model_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("ASSISTANT_YOLO_MODEL", str(MODELS_DIR / "yolov8n.pt"))
        )
    )
    detection_confidence: float = 0.45
    detection_cooldown_sec: float = 4.0
    detection_frame_skip: int = 2
    show_video_window: bool = True

    whisper_model_size: str = field(
        default_factory=lambda: os.getenv("ASSISTANT_WHISPER_MODEL", "base")
    )
    whisper_model_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("ASSISTANT_WHISPER_DIR", str(MODELS_DIR / "whisper"))
        )
    )
    whisper_compute_type: str = "int8"
    sample_rate: int = 16000
    listen_max_seconds: float = 6.0
    listen_silence_seconds: float = 1.2
    listen_energy_threshold: float = 0.015
    input_device: int | None = None

    tts_rate: int = 155
    tts_volume: int = 100
    tts_prefer_backend: str = field(
        default_factory=lambda: os.getenv("ASSISTANT_TTS_BACKEND", "auto")
    )

    emergency_countdown_sec: int = 5
    emergency_log_path: Path = ASSETS_DIR / "emergency_log.jsonl"
    emergency_contacts_path: Path = ASSETS_DIR / "emergency_contacts.json"
    user_name: str = ""
    medical_notes: str = ""
    emergency_numbers: Dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_EMERGENCY_NUMBERS)
    )
    emergency_contacts: List[EmergencyContact] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.language not in SUPPORTED_LANGUAGES:
            self.language = "en"
        self.yolo_model_path = Path(self.yolo_model_path)
        self.whisper_model_dir = Path(self.whisper_model_dir)
        self.emergency_log_path = Path(self.emergency_log_path)
        self.emergency_contacts_path = Path(self.emergency_contacts_path)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self.whisper_model_dir.mkdir(parents=True, exist_ok=True)
        self.load_emergency_profile()

    def load_emergency_profile(self) -> None:
        """Load optional local emergency profile JSON without requiring internet."""
        if not self.emergency_contacts_path.exists():
            return
        try:
            data = json.loads(self.emergency_contacts_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if isinstance(data.get("user_name"), str):
            self.user_name = data["user_name"]
        if isinstance(data.get("medical_notes"), str):
            self.medical_notes = data["medical_notes"]
        if isinstance(data.get("numbers"), dict):
            self.emergency_numbers.update(
                {str(k): str(v) for k, v in data["numbers"].items()}
            )
        contacts = data.get("contacts")
        if isinstance(contacts, list):
            parsed: List[EmergencyContact] = []
            for item in contacts:
                if isinstance(item, dict) and item.get("name") and item.get("phone"):
                    parsed.append(
                        EmergencyContact(
                            name=str(item["name"]),
                            phone=str(item["phone"]),
                            relationship=str(item.get("relationship", "")),
                        )
                    )
            self.emergency_contacts = parsed
