"""
Camera capture module.
Supports USB webcams, RTSP IP cameras, and local video files.
"""
from __future__ import annotations
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from loguru import logger

from config import cfg, CameraConfig


class Camera:
    """Thread-safe camera wrapper with optional perspective correction."""

    def __init__(self, camera_cfg: CameraConfig | None = None):
        self._cfg = camera_cfg or cfg.camera
        self._cap: cv2.VideoCapture | None = None
        self._frame: np.ndarray | None = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._warp_matrix: np.ndarray | None = None

    # ──────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────

    def open(self) -> None:
        source = self._cfg.source
        # Accept int strings ("0") or RTSP URLs
        if isinstance(source, str) and source.isdigit():
            source = int(source)

        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera source: {source!r}")

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._cfg.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._cfg.height)
        self._cap.set(cv2.CAP_PROP_FPS, self._cfg.fps)

        # Build perspective warp matrix if corner points are configured
        if self._cfg.warp_src_points:
            self._build_warp_matrix()

        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        logger.info(f"Camera opened: source={source}, "
                    f"{self._cfg.width}×{self._cfg.height} @ {self._cfg.fps}fps")

    def read(self) -> np.ndarray | None:
        """Return latest frame (BGR). Returns None if not ready yet."""
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    def close(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)
        if self._cap:
            self._cap.release()
        logger.info("Camera closed.")

    def capture_snapshot(self, path: Path) -> bool:
        """Save current frame to disk. Returns True on success."""
        frame = self.read()
        if frame is None:
            logger.warning("Snapshot failed: no frame available.")
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), frame)
        logger.info(f"Snapshot saved → {path}")
        return True

    def is_open(self) -> bool:
        return self._running and self._cap is not None and self._cap.isOpened()

    # ──────────────────────────────────────────────────────────────
    # Internal
    # ──────────────────────────────────────────────────────────────

    def _capture_loop(self) -> None:
        while self._running:
            ret, frame = self._cap.read()
            if not ret:
                logger.warning("Frame grab failed — retrying in 100 ms...")
                time.sleep(0.1)
                continue
            if self._warp_matrix is not None:
                frame = self._apply_warp(frame)
            with self._lock:
                self._frame = frame

    def _build_warp_matrix(self) -> None:
        src = np.float32(self._cfg.warp_src_points)  # 4 × [x, y]
        w = self._cfg.width
        h = self._cfg.height
        dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        self._warp_matrix = cv2.getPerspectiveTransform(src, dst)
        logger.info("Perspective warp matrix computed.")

    def _apply_warp(self, frame: np.ndarray) -> np.ndarray:
        return cv2.warpPerspective(
            frame, self._warp_matrix,
            (self._cfg.width, self._cfg.height)
        )


def from_image_file(path: str | Path) -> np.ndarray:
    """Utility: load a single image as if it came from the camera."""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {path}")
    return img
