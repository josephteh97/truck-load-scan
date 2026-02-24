"""
Image preprocessing pipeline for top-down rebar scanning.
Steps: denoise → contrast enhance → ROI crop → binarise
"""
from __future__ import annotations
import cv2
import numpy as np


def preprocess(
    frame: np.ndarray,
    roi: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Parameters
    ----------
    frame : BGR image from camera
    roi   : (x, y, w, h) region-of-interest; None = full frame

    Returns
    -------
    clean   : denoised BGR image (full frame or ROI)
    gray    : grayscale of clean
    binary  : binarised (Otsu) for contour-based counting
    """
    if roi:
        x, y, w, h = roi
        frame = frame[y:y + h, x:x + w]

    # 1. Denoise
    clean = cv2.fastNlMeansDenoisingColored(frame, None, 10, 10, 7, 21)

    # 2. Contrast-Limited Adaptive Histogram Equalisation on L channel
    lab = cv2.cvtColor(clean, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    clean = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    # 3. Grayscale
    gray = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)

    # 4. Gaussian blur before binarisation
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 5. Otsu threshold
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 6. Morphological cleanup (close small gaps)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

    return clean, gray, binary


def apply_roi_mask(frame: np.ndarray, polygon: list[tuple[int, int]]) -> np.ndarray:
    """
    Apply a polygonal mask to keep only the truck-bed area.
    polygon: list of (x, y) vertices.
    """
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    pts = np.array(polygon, dtype=np.int32)
    cv2.fillPoly(mask, [pts], 255)
    return cv2.bitwise_and(frame, frame, mask=mask)


def correct_gamma(frame: np.ndarray, gamma: float = 1.2) -> np.ndarray:
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255
                      for i in range(256)], dtype=np.uint8)
    return cv2.LUT(frame, table)
