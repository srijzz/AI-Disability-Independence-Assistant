"""Tests for hands-free multilingual Voice Assistant orchestrator."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.app.config import AppConfig, MODELS_DIR
from app.app.text_to_speech.voice import OfflineTTS
from app.app.voice_assistant.assistant import VoiceAssistant, parse_command


@pytest.mark.parametrize(
    ("text", "expected_intent", "expected_lang"),
    [
        ("start detection", "start_detection", None),
        ("వస్తువులను గుర్తించు", "start_detection", None),
        ("डिटेक्शन शुरू करो", "start_detection", None),
        ("what do you see", "describe_scene", None),
        ("ముందు ఏముంది", "describe_scene", None),
        ("सामने क्या है", "describe_scene", None),
        ("stop detection", "stop_detection", None),
        ("switch to telugu", "switch_language", "te"),
        ("हिंदी में बोलो", "switch_language", "hi"),
        ("ఇంగ్లీష్ మార్చు", "switch_language", "en"),
        ("emergency help me", "emergency_trigger", None),
        ("అత్యవసరం కాపాడండి", "emergency_trigger", None),
        ("बचाओ आपातकाल", "emergency_trigger", None),
        ("cancel", "emergency_cancel", None),
        ("రద్దు", "emergency_cancel", None),
        ("रद्द", "emergency_cancel", None),
        ("repeat", "repeat", None),
        ("what time is it", "time", None),
        ("help", "help", None),
        ("exit", "exit", None),
    ],
)
def test_multilingual_command_parsing(
    text: str,
    expected_intent: str,
    expected_lang: str | None,
) -> None:
    parsed = parse_command(text)
    assert parsed.intent == expected_intent
    if expected_lang is not None:
        assert parsed.target_language == expected_lang


def test_assistant_hands_free_state_transitions(tmp_path: Path) -> None:
    config = AppConfig(
        language="en",
        offline_only=True,
        show_video_window=False,
        yolo_model_path=MODELS_DIR / "yolov8n.pt",
        emergency_log_path=tmp_path / "em.jsonl",
        emergency_countdown_sec=5,
    )
    tts = OfflineTTS(language="en", mute=True)
    assistant = VoiceAssistant(config=config, tts=tts)
    try:
        r_status = assistant.handle_text_command("status")
        assert "English" in r_status

        r_te = assistant.handle_text_command("switch to telugu")
        assert assistant.language == "te"
        assert "తెలుగు" in r_te

        r_hi = assistant.handle_text_command("हिंदी में बोलो")
        assert assistant.language == "hi"
        assert "हिंदी" in r_hi

        r_time = assistant.handle_text_command("समय बताओ")
        assert "समय" in r_time

        r_em = assistant.handle_text_command("आपातकाल बचाओ")
        assert assistant.emergency.state == "countdown"
        assert "रद्द" in r_em

        r_cancel = assistant.handle_text_command("रद्द")
        assert assistant.emergency.state == "cancelled"
        assert "रद्द" in r_cancel

        r_exit = assistant.handle_text_command("exit")
        assert assistant.should_exit is True
        assert r_exit != ""
    finally:
        assistant.shutdown()
