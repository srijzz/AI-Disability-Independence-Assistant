"""Entry point for the AI Disability Independence Assistant."""

from __future__ import annotations

import argparse
import logging
import sys
from typing import List, Optional

from app.app.config import AppConfig
from app.app.i18n import normalize_language
from app.app.voice_assistant.assistant import VoiceAssistant


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline multilingual AI Disability Independence Assistant (EN/TE/HI)."
    )
    parser.add_argument(
        "--lang",
        default="en",
        help="Starting language: en, te, or hi (default: en).",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Laptop camera index for real-time object detection (default: 0).",
    )
    parser.add_argument(
        "--whisper-model",
        default="base",
        help="Offline Whisper model size (tiny, base, small, medium; default: base).",
    )
    parser.add_argument(
        "--yolo-model",
        default=None,
        help="Path to local YOLOv8 .pt weights file.",
    )
    parser.add_argument(
        "--no-window",
        action="store_true",
        help="Disable the OpenCV camera preview window (headless mode).",
    )
    parser.add_argument(
        "--allow-online-models",
        action="store_true",
        help="Allow downloading missing models if internet is available.",
    )
    parser.add_argument(
        "--command",
        action="append",
        dest="commands",
        help="Run one or more text commands directly (useful for testing/scripting).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s | %(name)s | %(message)s",
    )

    config_kwargs = {
        "language": normalize_language(args.lang),
        "camera_index": args.camera,
        "whisper_model_size": args.whisper_model,
        "show_video_window": not args.no_window,
        "offline_only": not args.allow_online_models,
    }
    if args.yolo_model:
        config_kwargs["yolo_model_path"] = args.yolo_model

    config = AppConfig(**config_kwargs)
    assistant = VoiceAssistant(config=config)

    if args.commands:
        try:
            for cmd in args.commands:
                reply = assistant.handle_text_command(cmd)
                print(f"[{assistant.language}] {reply}")
                if assistant.should_exit:
                    break
        finally:
            assistant.shutdown()
        return 0

    assistant.run_voice_loop()
    return 0


if __name__ == "__main__":
    sys.exit(main())