"""
Rebar material / type classifier.
Analyses colour, texture, and estimated cross-section diameter
to determine:
  - Material type:  plain round bar | deformed bar | steel plate | unknown
  - Estimated diameter (mm) from pixel size + calibration
  - Surface condition: clean | rusty | painted
"""
from __future__ import annotations
from dataclasses import dataclass, field

import cv2
import numpy as np
from loguru import logger

from config import cfg


@dataclass
class ClassifyResult:
    material_type: str           # "deformed_bar" | "plain_round_bar" | "steel_plate" | "unknown"
    estimated_diameter_mm: float | None
    surface_condition: str       # "clean" | "rusty" | "painted" | "unknown"
    is_expected_material: bool
    notes: list[str] = field(default_factory=list)


class RebarClassifier:
    """
    Rule-based classifier using visual features.
    Replace / augment with a CNN for higher accuracy.
    """

    # HSV colour ranges
    _RUST_LOWER = np.array([5, 50, 50])
    _RUST_UPPER = np.array([20, 255, 200])
    _CLEAN_METAL_LOWER = np.array([0, 0, 100])
    _CLEAN_METAL_UPPER = np.array([180, 40, 220])

    def __init__(self, pixels_per_cm: float = 10.0):
        """
        pixels_per_cm: calibration constant.
        Compute via:  pixels_per_cm = known_distance_px / known_distance_cm
        """
        self._px_per_cm = pixels_per_cm
        self._known_diameters = cfg.detection.known_diameters_mm

    # ──────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────

    def classify(
        self,
        frame: np.ndarray,
        bbox: tuple[int, int, int, int] | None = None,
    ) -> ClassifyResult:
        """
        Classify a single detection ROI (or full frame if bbox is None).
        """
        roi = self._crop(frame, bbox)
        material = self._classify_material(roi)
        diameter = self._estimate_diameter(roi)
        surface = self._classify_surface(roi)
        is_expected = material in ("deformed_bar", "plain_round_bar")
        notes = []
        if diameter is not None:
            closest = min(self._known_diameters, key=lambda d: abs(d - diameter))
            if abs(closest - diameter) > 3:
                notes.append(f"Unusual diameter: {diameter:.1f} mm (nearest std: {closest} mm)")

        return ClassifyResult(
            material_type=material,
            estimated_diameter_mm=diameter,
            surface_condition=surface,
            is_expected_material=is_expected,
            notes=notes,
        )

    def classify_batch(
        self,
        frame: np.ndarray,
        bboxes: list[tuple[int, int, int, int]],
    ) -> list[ClassifyResult]:
        return [self.classify(frame, bbox) for bbox in bboxes]

    # ──────────────────────────────────────────────────────────────
    # Feature extractors
    # ──────────────────────────────────────────────────────────────

    def _crop(
        self,
        frame: np.ndarray,
        bbox: tuple[int, int, int, int] | None,
    ) -> np.ndarray:
        if bbox is None:
            return frame
        x1, y1, x2, y2 = bbox
        return frame[y1:y2, x1:x2]

    def _classify_material(self, roi: np.ndarray) -> str:
        """Use edge density to distinguish deformed vs plain bar vs plate."""
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size

        # Deformed bars have ribs — high edge density
        if edge_density > 0.12:
            return "deformed_bar"

        # Check aspect ratio: plates are very flat
        h, w = roi.shape[:2]
        aspect = w / (h + 1e-6)
        if aspect > 5 or aspect < 0.2:
            return "steel_plate"

        if edge_density > 0.04:
            return "plain_round_bar"

        return "unknown"

    def _estimate_diameter(self, roi: np.ndarray) -> float | None:
        """Estimate diameter from the shortest dimension of the ROI (circle cross-section)."""
        h, w = roi.shape[:2]
        if h == 0 or w == 0:
            return None
        diameter_px = min(h, w)
        diameter_cm = diameter_px / self._px_per_cm
        diameter_mm = diameter_cm * 10
        # Sanity check — rebar typically 6–40 mm
        if 4 <= diameter_mm <= 50:
            return round(diameter_mm, 1)
        return None

    def _classify_surface(self, roi: np.ndarray) -> str:
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        rust_mask = cv2.inRange(hsv, self._RUST_LOWER, self._RUST_UPPER)
        rust_ratio = np.sum(rust_mask > 0) / (roi.shape[0] * roi.shape[1] + 1e-6)
        if rust_ratio > 0.15:
            return "rusty"

        # Check for non-metallic colours (paint)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        mean_brightness = float(np.mean(gray))
        saturation_mean = float(np.mean(hsv[:, :, 1]))
        if saturation_mean > 60:
            return "painted"

        return "clean"
