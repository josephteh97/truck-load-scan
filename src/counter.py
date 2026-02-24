"""
Rebar quantity counter.
Uses two complementary strategies and returns the most reliable count:
  A) YOLO detection count  (if model available)
  B) Hough circle / line counting on the cross-section view
"""
from __future__ import annotations
from dataclasses import dataclass

import cv2
import numpy as np
from loguru import logger

from config import cfg
from src.detector import Detection


@dataclass
class CountResult:
    count: int
    method: str                       # "yolo" | "hough_circles" | "contours"
    confidence: float                 # 0–1 estimate
    circles: list[tuple[int, int, int]] = None   # (cx, cy, r) if detected
    annotated: np.ndarray | None = None


class RebarCounter:
    """
    Counts individual rebar cross-sections visible from the top-down camera.
    The end-face of each rod appears as a circle or rounded polygon.
    """

    def __init__(self):
        self._det_cfg = cfg.detection

    # ──────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────

    def count_from_detections(self, detections: list[Detection]) -> CountResult:
        """Quick count using YOLO boxes — 1 box = 1 rod (single_rebar)."""
        singles = [d for d in detections if d.label in ("single_rebar", "rebar_contour")]
        bundles = [d for d in detections if d.label == "rebar_bundle"]
        # For bundles we don't have individual counts without segmentation
        count = len(singles)
        logger.debug(f"YOLO count: {count} singles, {len(bundles)} bundles")
        return CountResult(count=count, method="yolo", confidence=0.85)

    def count_from_frame(self, frame: np.ndarray) -> CountResult:
        """
        Count rebar cross-sections via Hough Circle Transform.
        Best used when camera is directly above the cut end of rebar bundles.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)

        # Estimate min/max radius from known diameters and camera calibration
        # Default: 10 px min, 60 px max — tune after calibration
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=25,
            param1=50,
            param2=30,
            minRadius=8,
            maxRadius=60,
        )

        annotated = frame.copy()
        result_circles: list[tuple[int, int, int]] = []

        if circles is not None:
            circles_int = np.uint16(np.around(circles[0]))
            for (cx, cy, r) in circles_int:
                result_circles.append((int(cx), int(cy), int(r)))
                cv2.circle(annotated, (cx, cy), r, (0, 255, 0), 2)
                cv2.circle(annotated, (cx, cy), 2, (0, 0, 255), 3)

            count = len(result_circles)
            confidence = 0.80
            logger.info(f"Hough circles detected: {count}")
        else:
            # Fallback: contour counting
            return self._count_by_contours(frame)

        return CountResult(
            count=count,
            method="hough_circles",
            confidence=confidence,
            circles=result_circles,
            annotated=annotated,
        )

    def count_hybrid(
        self,
        frame: np.ndarray,
        detections: list[Detection],
    ) -> CountResult:
        """
        Combine YOLO and Hough results.
        If YOLO gives singles, use it; otherwise use Hough.
        """
        yolo_result = self.count_from_detections(detections)
        if yolo_result.count > 0:
            return yolo_result
        return self.count_from_frame(frame)

    # ──────────────────────────────────────────────────────────────
    # Contour fallback
    # ──────────────────────────────────────────────────────────────

    def _count_by_contours(self, frame: np.ndarray) -> CountResult:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(
            cv2.GaussianBlur(gray, (5, 5), 0),
            0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        valid = [c for c in contours
                 if self._det_cfg.min_contour_area < cv2.contourArea(c) < 50000]

        annotated = frame.copy()
        cv2.drawContours(annotated, valid, -1, (0, 255, 100), 2)

        logger.info(f"Contour count: {len(valid)}")
        return CountResult(
            count=len(valid),
            method="contours",
            confidence=0.65,
            annotated=annotated,
        )
