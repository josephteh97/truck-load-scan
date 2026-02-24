"""
Rebar angle / orientation detector.
Determines whether rebar rods are loaded straight, at an angle,
or mixed — using Probabilistic Hough Line Transform.
"""
from __future__ import annotations
from dataclasses import dataclass

import cv2
import numpy as np
from loguru import logger

from config import cfg


@dataclass
class AngleResult:
    dominant_angle_deg: float          # 0–180°
    angle_std_dev: float               # spread — low = well-aligned
    is_aligned: bool                   # True if within tolerance
    line_count: int
    orientation: str                   # "horizontal" | "vertical" | "diagonal" | "mixed"
    annotated: np.ndarray | None = None


class AngleDetector:
    """
    Detects the dominant orientation of rebar rods in a top-down image.
    Long straight rods appear as parallel lines from above.
    """

    def __init__(self):
        self._cfg = cfg.angle

    # ──────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> AngleResult:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(
            cv2.GaussianBlur(gray, (5, 5), 0),
            50, 150
        )

        theta_rad = np.deg2rad(self._cfg.hough_theta_deg)
        lines = cv2.HoughLinesP(
            edges,
            rho=self._cfg.hough_rho,
            theta=theta_rad,
            threshold=self._cfg.hough_threshold,
            minLineLength=self._cfg.hough_min_line_length,
            maxLineGap=self._cfg.hough_max_line_gap,
        )

        annotated = frame.copy()

        if lines is None or len(lines) == 0:
            logger.warning("No lines detected for angle analysis.")
            return AngleResult(
                dominant_angle_deg=0.0,
                angle_std_dev=0.0,
                is_aligned=False,
                line_count=0,
                orientation="unknown",
                annotated=annotated,
            )

        angles = self._compute_angles(lines)

        # Draw lines on annotated frame
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(annotated, (x1, y1), (x2, y2), (0, 140, 255), 1, cv2.LINE_AA)

        dominant = float(np.median(angles))
        std_dev = float(np.std(angles))
        tol = self._cfg.alignment_tolerance_deg

        orientation = self._classify_orientation(dominant, std_dev)
        is_aligned = std_dev < tol

        # Overlay stats
        cv2.putText(
            annotated,
            f"Angle: {dominant:.1f}°  std={std_dev:.1f}°  {orientation}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 140, 255), 2
        )

        logger.info(
            f"Angle analysis: dominant={dominant:.1f}°, "
            f"std={std_dev:.1f}°, orientation={orientation}"
        )

        return AngleResult(
            dominant_angle_deg=dominant,
            angle_std_dev=std_dev,
            is_aligned=is_aligned,
            line_count=len(lines),
            orientation=orientation,
            annotated=annotated,
        )

    # ──────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────

    @staticmethod
    def _compute_angles(lines: np.ndarray) -> np.ndarray:
        """Return array of angles (0–180°) for each detected line segment."""
        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
            angles.append(angle)
        return np.array(angles)

    @staticmethod
    def _classify_orientation(dominant: float, std_dev: float) -> str:
        if std_dev > 20:
            return "mixed"
        if dominant < 20 or dominant > 160:
            return "horizontal"
        if 70 < dominant < 110:
            return "vertical"
        return "diagonal"
