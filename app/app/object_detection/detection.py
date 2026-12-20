"""Real-time offline Object Detection using YOLOv8 and OpenCV.

Supports live laptop webcam capture, video files, and single images/frames.
Labels, left/center/right direction cues, and relative proximity cues are
formatted in English, Telugu, and Hindi.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.app.i18n import get_text, normalize_language, translate_label

logger = logging.getLogger(__name__)


class CameraUnavailableError(RuntimeError):
    """Raised when the laptop camera or video source cannot be opened."""


class DetectionModelMissingError(FileNotFoundError):
    """Raised when the offline YOLO weights file is missing."""


@dataclass
class Detection:
    """Single detected object with spatial cues for audio guidance."""

    label: str
    localized_label: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    direction_key: str  # dir_left, dir_center, dir_right
    proximity_key: str  # prox_near, prox_mid, prox_far

    def format_spoken(self, language: str = "en") -> str:
        """Format this detection as a concise spoken phrase."""
        lang = normalize_language(language)
        return get_text(
            lang,
            "object_cue",
            label=translate_label(self.label, lang),
            direction=get_text(lang, self.direction_key),
            proximity=get_text(lang, self.proximity_key),
        )


def compute_direction_key(
    bbox: Tuple[int, int, int, int],
    frame_width: int,
) -> str:
    """Map horizontal center of bbox to left / ahead / right."""
    if frame_width <= 0:
        return "dir_center"
    x1, _, x2, _ = bbox
    center_ratio = ((x1 + x2) / 2.0) / float(frame_width)
    if center_ratio < 0.35:
        return "dir_left"
    if center_ratio > 0.65:
        return "dir_right"
    return "dir_center"


def compute_proximity_key(
    bbox: Tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
) -> str:
    """Estimate relative proximity from bounding box area ratio."""
    total_area = float(max(1, frame_width * frame_height))
    x1, y1, x2, y2 = bbox
    box_area = float(max(0, x2 - x1) * max(0, y2 - y1))
    ratio = box_area / total_area
    if ratio >= 0.22:
        return "prox_near"
    if ratio >= 0.06:
        return "prox_mid"
    return "prox_far"


def describe_detections(
    detections: List[Detection],
    language: str = "en",
    max_items: int = 4,
) -> str:
    """Build a localized spoken description of detected objects."""
    lang = normalize_language(language)
    if not detections:
        return get_text(lang, "nothing_detected")

    top = detections[:max_items]
    phrases = [det.format_spoken(lang) for det in top]
    separator = ", "
    return get_text(lang, "scene_prefix", items=separator.join(phrases))


def _can_show_gui() -> bool:
    if os.name == "nt":
        return True
    return bool(os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"))


class ObjectDetector:
    """Offline YOLOv8 object detector wrapper."""

    def __init__(
        self,
        model_path: str | Path = "app/assets/models/yolov8n.pt",
        confidence: float = 0.45,
        offline_only: bool = True,
        imgsz: int = 640,
    ) -> None:
        self.model_path = Path(model_path)
        self.confidence = float(confidence)
        self.offline_only = offline_only
        self.imgsz = int(imgsz)
        self._model = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load_model(self) -> None:
        """Load YOLO weights from disk without requiring internet access."""
        if self._model is not None:
            return
        if self.offline_only and not self.model_path.exists():
            raise DetectionModelMissingError(
                f"YOLO model file not found at '{self.model_path}'. "
                "Run scripts/download_models.py once while online."
            )
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "ultralytics is not installed. Run: pip install -r requirements.txt"
            ) from exc

        self._model = YOLO(str(self.model_path))
        logger.info("Loaded YOLO model from %s", self.model_path)

    def detect_frame(
        self,
        frame: np.ndarray,
        language: str = "en",
    ) -> List[Detection]:
        """Run object detection on a single BGR numpy image frame."""
        if frame is None or frame.size == 0:
            return []
        self.load_model()
        lang = normalize_language(language)
        height, width = frame.shape[:2]

        results = self._model.predict(
            source=frame,
            conf=self.confidence,
            imgsz=self.imgsz,
            verbose=False,
        )
        detections: List[Detection] = []
        if not results:
            return detections

        res = results[0]
        names = res.names or {}
        boxes = getattr(res, "boxes", None)
        if boxes is None:
            return detections

        for box in boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            label = str(names.get(cls_id, cls_id)).strip().lower()
            bbox = (max(0, x1), max(0, y1), min(width, x2), min(height, y2))
            detections.append(
                Detection(
                    label=label,
                    localized_label=translate_label(label, lang),
                    confidence=conf,
                    bbox=bbox,
                    direction_key=compute_direction_key(bbox, width),
                    proximity_key=compute_proximity_key(bbox, width, height),
                )
            )

        # Prioritize closest objects (largest box area), then highest confidence.
        detections.sort(
            key=lambda d: (
                {"prox_near": 3, "prox_mid": 2, "prox_far": 1}[d.proximity_key],
                d.confidence,
            ),
            reverse=True,
        )
        return detections

    def detect_image(
        self,
        image_path: str | Path,
        language: str = "en",
    ) -> List[Detection]:
        """Load an image file from disk and detect objects."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Unable to decode image file: {path}")
        return self.detect_frame(frame, language=language)

    @staticmethod
    def annotate_frame(
        frame: np.ndarray,
        detections: List[Detection],
    ) -> np.ndarray:
        """Draw high-contrast bounding boxes and English labels onto a frame copy."""
        canvas = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = (0, 255, 0)
            if det.proximity_key == "prox_near":
                color = (0, 0, 255)
            elif det.proximity_key == "prox_mid":
                color = (0, 215, 255)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            caption = f"{det.label} {det.confidence:.0%}"
            cv2.putText(
                canvas,
                caption,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )
        return canvas


class RealtimeDetector:
    """Background real-time camera/video object detector with speech cooldowns."""

    def __init__(
        self,
        detector: ObjectDetector,
        source: int | str = 0,
        language: str = "en",
        cooldown_sec: float = 4.0,
        frame_skip: int = 2,
        show_window: bool = True,
        on_announce: Optional[Callable[[str, str], None]] = None,
        on_detections: Optional[Callable[[List[Detection], np.ndarray], None]] = None,
    ) -> None:
        self.detector = detector
        self.source = source
        self.language = normalize_language(language)
        self.cooldown_sec = float(cooldown_sec)
        self.frame_skip = max(1, int(frame_skip))
        self.show_window = show_window and _can_show_gui()
        self.on_announce = on_announce
        self.on_detections = on_detections

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._latest_detections: List[Detection] = []
        self._latest_frame: Optional[np.ndarray] = None
        self._last_announced: Dict[str, float] = {}
        self._last_error: Optional[str] = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def set_language(self, language: str) -> str:
        self.language = normalize_language(language)
        return self.language

    def start(self) -> None:
        """Start background real-time detection loop."""
        if self.is_running:
            return
        # Validate model exists before spawning thread.
        self.detector.load_model()
        self._stop_event.clear()
        self._last_error = None
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop background detection and release camera resources."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None

    def get_latest_detections(self) -> List[Detection]:
        with self._lock:
            return list(self._latest_detections)

    def describe_now(self, language: Optional[str] = None) -> str:
        """Describe the most recent frame immediately."""
        lang = normalize_language(language or self.language)
        with self._lock:
            frame = None if self._latest_frame is None else self._latest_frame.copy()
            detections = list(self._latest_detections)

        if frame is not None and not detections:
            detections = self.detector.detect_frame(frame, language=lang)
        elif frame is None:
            # Capture a one-shot frame from camera if loop is not running.
            cap = cv2.VideoCapture(self.source)
            try:
                if not cap.isOpened():
                    raise CameraUnavailableError(
                        f"Unable to open camera/video source: {self.source}"
                    )
                ok, shot = cap.read()
                if not ok or shot is None:
                    raise CameraUnavailableError("Failed to read frame from camera.")
                detections = self.detector.detect_frame(shot, language=lang)
            finally:
                cap.release()

        return describe_detections(detections, language=lang)

    def _run_loop(self) -> None:
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            self._last_error = f"Unable to open camera/video source: {self.source}"
            logger.error(self._last_error)
            if self.on_announce:
                self.on_announce(
                    get_text(self.language, "camera_unavailable"),
                    self.language,
                )
            return

        frame_idx = 0
        try:
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    # End of video file or transient read issue.
                    if isinstance(self.source, (str, Path)) and not str(self.source).isdigit():
                        break
                    time.sleep(0.05)
                    continue

                frame_idx += 1
                with self._lock:
                    self._latest_frame = frame

                if frame_idx % self.frame_skip != 0:
                    continue

                detections = self.detector.detect_frame(frame, language=self.language)
                with self._lock:
                    self._latest_detections = detections

                if self.on_detections:
                    self.on_detections(detections, frame)

                self._maybe_announce(detections)

                if self.show_window:
                    annotated = self.detector.annotate_frame(frame, detections)
                    cv2.imshow("AI Disability Independence Assistant - Camera", annotated)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        self._stop_event.set()
                        break
        finally:
            cap.release()
            if self.show_window:
                try:
                    cv2.destroyAllWindows()
                except cv2.error:
                    pass

    def _maybe_announce(self, detections: List[Detection]) -> None:
        if not self.on_announce or not detections:
            return
        now = time.monotonic()
        fresh: List[Detection] = []
        for det in detections:
            key = f"{det.label}:{det.direction_key}"
            last_time = self._last_announced.get(key, 0.0)
            if now - last_time >= self.cooldown_sec:
                fresh.append(det)
                self._last_announced[key] = now
        if fresh:
            message = describe_detections(fresh, language=self.language, max_items=3)
            self.on_announce(message, self.language)
