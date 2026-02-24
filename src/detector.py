"""
Rebar detector — primary detection via YOLOv8 (ultralytics).
Falls back to classical contour detection when the custom model is absent.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from loguru import logger

from config import cfg, DetectionConfig


@dataclass
class Detection:
    """Single detected object."""
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]   # x1, y1, x2, y2
    class_id: int = 0
    mask: np.ndarray | None = field(default=None, repr=False)


class RebarDetector:
    """
    Two-mode detector:
    1. YOLO (preferred) — loads custom model or falls back to yolov8n.pt
    2. Classical contour — used when YOLO is unavailable
    """

    def __init__(self, det_cfg: DetectionConfig | None = None):
        self._cfg = det_cfg or cfg.detection
        self._model = None
        self._use_yolo = False
        self._load_model()

    # ──────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run detection on a BGR frame. Returns list of Detection objects."""
        if self._use_yolo:
            return self._detect_yolo(frame)
        return self._detect_classical(frame)

    def draw(self, frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
        """Return annotated copy of frame."""
        out = frame.copy()
        colours = {
            "rebar_bundle":    (0, 255, 0),
            "single_rebar":    (0, 200, 255),
            "steel_plate":     (255, 100, 0),
            "other_material":  (0, 0, 255),
            "rebar_contour":   (0, 255, 200),
        }
        for d in detections:
            colour = colours.get(d.label, (200, 200, 200))
            x1, y1, x2, y2 = d.bbox
            cv2.rectangle(out, (x1, y1), (x2, y2), colour, 2)
            text = f"{d.label} {d.confidence:.0%}"
            cv2.putText(out, text, (x1, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
        return out

    # ──────────────────────────────────────────────────────────────
    # Model loading
    # ──────────────────────────────────────────────────────────────

    def _load_model(self) -> None:
        try:
            from ultralytics import YOLO
            model_path = self._cfg.model_path
            if model_path.exists():
                self._model = YOLO(str(model_path))
                logger.info(f"Loaded custom YOLO model: {model_path}")
            else:
                logger.warning(
                    f"Custom model not found at {model_path}. "
                    f"Falling back to {self._cfg.fallback_model}."
                )
                self._model = YOLO(self._cfg.fallback_model)
            self._use_yolo = True
        except ImportError:
            logger.warning("ultralytics not installed — using classical detector.")
        except Exception as exc:
            logger.warning(f"YOLO load failed ({exc}) — using classical detector.")

    # ──────────────────────────────────────────────────────────────
    # YOLO inference
    # ──────────────────────────────────────────────────────────────

    def _detect_yolo(self, frame: np.ndarray) -> list[Detection]:
        results = self._model.predict(
            frame,
            conf=self._cfg.confidence_threshold,
            iou=self._cfg.iou_threshold,
            verbose=False,
        )
        detections: list[Detection] = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                label = (
                    self._cfg.class_names.get(cls_id)
                    or (r.names[cls_id] if r.names else str(cls_id))
                )
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                detections.append(Detection(
                    label=label,
                    confidence=float(box.conf[0]),
                    bbox=(x1, y1, x2, y2),
                    class_id=cls_id,
                ))
        return detections

    # ──────────────────────────────────────────────────────────────
    # Classical contour fallback
    # ──────────────────────────────────────────────────────────────

    def _detect_classical(self, frame: np.ndarray) -> list[Detection]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, binary = cv2.threshold(blurred, 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        detections: list[Detection] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self._cfg.min_contour_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            detections.append(Detection(
                label="rebar_contour",
                confidence=1.0,
                bbox=(x, y, x + w, y + h),
            ))
        return detections
