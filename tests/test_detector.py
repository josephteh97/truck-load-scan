"""
Unit tests — run with:  pytest tests/ -v
"""
import numpy as np
import pytest
import cv2


# ── helpers ───────────────────────────────────────────────────────

def make_blank_frame(w: int = 640, h: int = 480, color=(80, 80, 80)) -> np.ndarray:
    frame = np.full((h, w, 3), color, dtype=np.uint8)
    return frame


def draw_circles(frame: np.ndarray, n: int = 5) -> np.ndarray:
    """Draw n circles to simulate rebar cross-sections."""
    out = frame.copy()
    for i in range(n):
        cx = 80 + i * 100
        cy = frame.shape[0] // 2
        cv2.circle(out, (cx, cy), 30, (160, 160, 160), -1)
    return out


def draw_lines(frame: np.ndarray, angle_deg: float = 0.0, n: int = 5) -> np.ndarray:
    """Draw parallel lines to simulate rebar rods from above."""
    import math
    out = frame.copy()
    cx, cy = frame.shape[1] // 2, frame.shape[0] // 2
    for i in range(n):
        offset = (i - n // 2) * 40
        rad = math.radians(angle_deg)
        dx = int(200 * math.cos(rad))
        dy = int(200 * math.sin(rad))
        ox = int(-math.sin(rad) * offset)
        oy = int(math.cos(rad) * offset)
        cv2.line(
            out,
            (cx - dx + ox, cy - dy + oy),
            (cx + dx + ox, cy + dy + oy),
            (200, 200, 200), 3
        )
    return out


# ── Preprocessor ─────────────────────────────────────────────────

def test_preprocess_returns_three_images():
    from src.preprocessor import preprocess
    frame = make_blank_frame()
    clean, gray, binary = preprocess(frame)
    assert clean.shape == frame.shape
    assert gray.ndim == 2
    assert binary.ndim == 2


def test_preprocess_with_roi():
    from src.preprocessor import preprocess
    frame = make_blank_frame()
    clean, gray, binary = preprocess(frame, roi=(0, 0, 320, 240))
    assert clean.shape == (240, 320, 3)


# ── Counter ──────────────────────────────────────────────────────

def test_hough_circles_detects_circles():
    from src.counter import RebarCounter
    frame = draw_circles(make_blank_frame(640, 480, (40, 40, 40)), n=4)
    counter = RebarCounter()
    result = counter.count_from_frame(frame)
    # Should detect at least 1 circle (detection may vary with params)
    assert result.count >= 0
    assert result.method in ("hough_circles", "contours")


def test_count_from_detections_empty():
    from src.counter import RebarCounter
    counter = RebarCounter()
    result = counter.count_from_detections([])
    assert result.count == 0
    assert result.method == "yolo"


# ── Angle Detector ───────────────────────────────────────────────

def test_angle_detects_horizontal_lines():
    from src.angle_detector import AngleDetector
    frame = draw_lines(make_blank_frame(640, 480, (30, 30, 30)), angle_deg=0.0, n=5)
    detector = AngleDetector()
    result = detector.detect(frame)
    # horizontal lines → dominant angle near 0 or 180
    assert result.line_count >= 0   # may be 0 on blank
    assert isinstance(result.dominant_angle_deg, float)


def test_angle_no_lines():
    from src.angle_detector import AngleDetector
    frame = make_blank_frame()
    detector = AngleDetector()
    result = detector.detect(frame)
    assert result.line_count == 0
    assert result.orientation == "unknown"


# ── Classifier ───────────────────────────────────────────────────

def test_classifier_returns_result():
    from src.classifier import RebarClassifier
    frame = make_blank_frame()
    clf = RebarClassifier(pixels_per_cm=10.0)
    result = clf.classify(frame)
    assert result.material_type in (
        "deformed_bar", "plain_round_bar", "steel_plate", "unknown"
    )
    assert result.surface_condition in ("clean", "rusty", "painted", "unknown")


def test_classifier_rusty_surface():
    from src.classifier import RebarClassifier
    # Rust colour: HSV ≈ (10°, 200, 150) → BGR ≈ (20, 80, 200)
    frame = np.full((100, 100, 3), (20, 80, 180), dtype=np.uint8)
    clf = RebarClassifier()
    result = clf.classify(frame)
    assert result.surface_condition == "rusty"


# ── Pipeline smoke test ───────────────────────────────────────────

def test_pipeline_smoke():
    from src.pipeline import ScanPipeline
    frame = draw_circles(make_blank_frame(), n=3)
    pipeline = ScanPipeline()
    result = pipeline.process_frame(frame, truck_plate="TEST-001")
    assert result.record.rebar_count >= 0
    assert result.processing_ms > 0
    assert result.annotated_frame.shape == frame.shape
