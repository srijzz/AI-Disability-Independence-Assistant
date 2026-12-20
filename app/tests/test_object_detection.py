"""Tests for real-time offline Object Detection module."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.app.config import MODELS_DIR
from app.app.object_detection.detection import (
    Detection,
    DetectionModelMissingError,
    ObjectDetector,
    RealtimeDetector,
    compute_direction_key,
    compute_proximity_key,
    describe_detections,
)

YOLO_MODEL = MODELS_DIR / "yolov8n.pt"


def test_direction_and_proximity_math() -> None:
    assert compute_direction_key((10, 10, 100, 100), 640) == "dir_left"
    assert compute_direction_key((270, 10, 370, 100), 640) == "dir_center"
    assert compute_direction_key((520, 10, 630, 100), 640) == "dir_right"

    assert compute_proximity_key((0, 0, 400, 400), 640, 480) == "prox_near"
    assert compute_proximity_key((0, 0, 200, 150), 640, 480) == "prox_mid"
    assert compute_proximity_key((0, 0, 60, 60), 640, 480) == "prox_far"


def test_multilingual_scene_descriptions() -> None:
    det = Detection(
        label="chair",
        localized_label="chair",
        confidence=0.9,
        bbox=(250, 100, 400, 350),
        direction_key="dir_center",
        proximity_key="prox_mid",
    )
    en_text = describe_detections([det], language="en")
    te_text = describe_detections([det], language="te")
    hi_text = describe_detections([det], language="hi")

    assert "chair" in en_text and "ahead" in en_text
    assert "కుర్చీ" in te_text and "ముందు" in te_text
    assert "कुर्सी" in hi_text and "आगे" in hi_text

    assert describe_detections([], "en") != ""
    assert describe_detections([], "te") != ""
    assert describe_detections([], "hi") != ""


def test_missing_model_raises_offline(tmp_path: Path) -> None:
    det = ObjectDetector(model_path=tmp_path / "missing.pt", offline_only=True)
    with pytest.raises(DetectionModelMissingError):
        det.load_model()


def test_yolo_offline_inference_and_annotation() -> None:
    detector = ObjectDetector(model_path=YOLO_MODEL, confidence=0.35, offline_only=True)
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = detector.detect_frame(blank, language="en")
    assert isinstance(detections, list)

    sample_det = Detection(
        label="person",
        localized_label="person",
        confidence=0.88,
        bbox=(100, 80, 300, 420),
        direction_key="dir_center",
        proximity_key="prox_near",
    )
    annotated = detector.annotate_frame(blank, [sample_det])
    assert annotated.shape == blank.shape
    assert not np.array_equal(annotated, blank)


def test_realtime_detector_runs_on_video_file(tmp_path: Path) -> None:
    video_path = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (640, 480),
    )
    for i in range(6):
        frame = np.full((480, 640, 3), (i * 20) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    detector = ObjectDetector(model_path=YOLO_MODEL, confidence=0.45, offline_only=True)
    rt = RealtimeDetector(
        detector=detector,
        source=str(video_path),
        language="en",
        frame_skip=1,
        show_window=False,
    )
    rt.start()
    time.sleep(0.8)
    summary = rt.describe_now(language="te")
    rt.stop()

    assert not rt.is_running
    assert rt.last_error is None
    assert isinstance(summary, str) and len(summary) > 0
