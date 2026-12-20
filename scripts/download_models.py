"""One-time offline model downloader for YOLO and faster-whisper.

Run this script ONCE while connected to the internet. Afterward, the
application runs fully offline with ASSISTANT_OFFLINE_ONLY=1 (default).
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.app.config import MODELS_DIR  # noqa: E402


def download_yolo(model_name: str, target_path: Path) -> Path:
    """Download YOLOv8 weights and place them at target_path."""
    from ultralytics import YOLO

    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists() and target_path.stat().st_size > 1_000_000:
        print(f"[YOLO] Already present: {target_path}")
        return target_path

    print(f"[YOLO] Downloading {model_name}...")
    model = YOLO(model_name)
    downloaded = Path(getattr(model, "ckpt_path", model_name))
    if downloaded.exists() and downloaded.resolve() != target_path.resolve():
        shutil.copy2(downloaded, target_path)
    elif Path(model_name).exists() and Path(model_name).resolve() != target_path.resolve():
        shutil.move(model_name, target_path)
    print(f"[YOLO] Saved offline weights to {target_path}")
    return target_path


def download_whisper(model_size: str, whisper_dir: Path) -> Path:
    """Download a multilingual faster-whisper CTranslate2 model for offline STT."""
    from faster_whisper import WhisperModel

    whisper_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Whisper] Downloading faster-whisper '{model_size}' to {whisper_dir}...")
    WhisperModel(
        model_size,
        device="cpu",
        compute_type="int8",
        download_root=str(whisper_dir),
    )
    print(f"[Whisper] Cached '{model_size}' for offline use.")
    return whisper_dir


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pre-download offline YOLO and Whisper models."
    )
    parser.add_argument(
        "--yolo-model",
        default="yolov8n.pt",
        help="YOLO model name to download (default: yolov8n.pt).",
    )
    parser.add_argument(
        "--whisper-model",
        default="base",
        help="Whisper multilingual model size: tiny, base, small (default: base).",
    )
    parser.add_argument(
        "--skip-yolo",
        action="store_true",
        help="Skip downloading YOLO weights.",
    )
    parser.add_argument(
        "--skip-whisper",
        action="store_true",
        help="Skip downloading Whisper weights.",
    )
    args = parser.parse_args()

    if not args.skip_yolo:
        download_yolo(args.yolo_model, MODELS_DIR / args.yolo_model)
    if not args.skip_whisper:
        download_whisper(args.whisper_model, MODELS_DIR / "whisper")

    print("Offline model setup complete!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
