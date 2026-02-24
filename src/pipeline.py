"""
Main scan pipeline — ties camera → preprocess → detect → count → angle → classify → report.
"""
from __future__ import annotations
import time
from dataclasses import dataclass

import cv2
import numpy as np
from loguru import logger

from src.camera import Camera, from_image_file
from src.preprocessor import preprocess
from src.detector import RebarDetector
from src.counter import RebarCounter
from src.angle_detector import AngleDetector
from src.classifier import RebarClassifier
from src.reporter import Reporter, ScanRecord


@dataclass
class PipelineResult:
    record: ScanRecord
    annotated_frame: np.ndarray
    processing_ms: float


class ScanPipeline:
    """
    Orchestrates a full scan cycle for one truck frame.
    Can be called once (single image) or in a live loop.
    """

    def __init__(self, pixels_per_cm: float = 10.0):
        self.detector = RebarDetector()
        self.counter = RebarCounter()
        self.angle_detector = AngleDetector()
        self.classifier = RebarClassifier(pixels_per_cm=pixels_per_cm)
        self.reporter = Reporter()

    # ──────────────────────────────────────────────────────────────
    # Process a single frame
    # ──────────────────────────────────────────────────────────────

    def process_frame(
        self,
        frame: np.ndarray,
        truck_plate: str = "UNKNOWN",
    ) -> PipelineResult:
        t0 = time.perf_counter()

        # 1. Preprocess
        clean, gray, binary = preprocess(frame)

        # 2. Detect
        detections = self.detector.detect(clean)

        # 3. Count
        count_result = self.counter.count_hybrid(clean, detections)

        # 4. Angle
        angle_result = self.angle_detector.detect(clean)

        # 5. Classify (use first detection ROI or full frame)
        if detections:
            classify_result = self.classifier.classify(clean, detections[0].bbox)
        else:
            classify_result = self.classifier.classify(clean)

        # 6. Annotate
        annotated = self.detector.draw(clean, detections)
        if count_result.annotated is not None:
            # Blend circle annotations
            alpha = 0.5
            annotated = cv2.addWeighted(annotated, 1 - alpha,
                                        count_result.annotated, alpha, 0)
        if angle_result.annotated is not None:
            cv2.putText(
                annotated,
                f"Angle: {angle_result.dominant_angle_deg:.1f}° "
                f"({angle_result.orientation})",
                (10, annotated.shape[0] - 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2
            )

        # Count overlay
        cv2.putText(
            annotated,
            f"Rebar count: {count_result.count}  [{count_result.method}]",
            (10, annotated.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
        )

        # Material overlay
        colour = (0, 255, 0) if classify_result.is_expected_material else (0, 0, 255)
        cv2.putText(
            annotated,
            f"Material: {classify_result.material_type} | "
            f"Dia: {classify_result.estimated_diameter_mm or '?'} mm | "
            f"Surface: {classify_result.surface_condition}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, colour, 2
        )

        # 7. Record
        record = self.reporter.record_scan(
            frame=annotated,
            count_result=count_result,
            angle_result=angle_result,
            classify_result=classify_result,
            truck_plate=truck_plate,
        )

        ms = (time.perf_counter() - t0) * 1000
        logger.info(f"Frame processed in {ms:.1f} ms")

        return PipelineResult(
            record=record,
            annotated_frame=annotated,
            processing_ms=ms,
        )

    # ──────────────────────────────────────────────────────────────
    # Live loop (for terminal / headless use)
    # ──────────────────────────────────────────────────────────────

    def run_live(self, camera: Camera, display: bool = True) -> None:
        """
        Runs continuous scanning until 'q' is pressed.
        Press 's' to manually trigger a scan + save report.
        """
        logger.info("Live scan started. Press 'q' to quit, 's' to scan.")
        last_auto_scan = time.time()
        auto_interval = 5.0   # seconds between automatic scans

        while True:
            frame = camera.read()
            if frame is None:
                time.sleep(0.05)
                continue

            now = time.time()
            if now - last_auto_scan >= auto_interval:
                result = self.process_frame(frame)
                last_auto_scan = now
                if display:
                    cv2.imshow("Rebar Scanner — Live", result.annotated_frame)
            else:
                if display:
                    cv2.imshow("Rebar Scanner — Live", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                result = self.process_frame(frame)
                self.reporter.export_excel()
                self.reporter.export_pdf()
                logger.info("Manual scan + report triggered.")

        cv2.destroyAllWindows()

    # ──────────────────────────────────────────────────────────────
    # Single image mode (testing without a camera)
    # ──────────────────────────────────────────────────────────────

    def process_image_file(self, path: str, truck_plate: str = "UNKNOWN") -> PipelineResult:
        frame = from_image_file(path)
        return self.process_frame(frame, truck_plate=truck_plate)
