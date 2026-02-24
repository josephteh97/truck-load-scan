"""
Central configuration for the Rebar Truck Scanner system.
Edit values here or override via environment variables / .env file.
"""
from __future__ import annotations
import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

BASE_DIR = Path(__file__).parent.resolve()


class CameraConfig(BaseModel):
    # 0 = first USB webcam, 1 = second, or an RTSP URL string
    source: str | int = Field(default=int(os.getenv("CAMERA_SOURCE", "0")))
    width: int = Field(default=int(os.getenv("CAMERA_WIDTH", "1920")))
    height: int = Field(default=int(os.getenv("CAMERA_HEIGHT", "1080")))
    fps: int = Field(default=int(os.getenv("CAMERA_FPS", "15")))
    # Perspective warp corners: TL, TR, BR, BL (pixel coords)
    # Set to None to skip perspective correction
    warp_src_points: list[list[int]] | None = None
    # Real-world dimensions (cm) of the scanned truck bed area
    truck_bed_width_cm: float = 240.0
    truck_bed_length_cm: float = 600.0


class DetectionConfig(BaseModel):
    model_path: Path = Field(
        default=BASE_DIR / "models" / "rebar_yolo.pt"
    )
    # Fallback to pretrained COCO weights if custom model absent
    fallback_model: str = "yolov8n.pt"
    confidence_threshold: float = 0.45
    iou_threshold: float = 0.40
    # Classes the YOLO model should detect (index → label)
    class_names: dict[int, str] = {
        0: "rebar_bundle",
        1: "single_rebar",
        2: "steel_plate",
        3: "other_material",
    }
    # Minimum contour area (px²) for line-based rebar counting
    min_contour_area: int = 300
    # Expected rebar diameters in mm (used for size validation)
    known_diameters_mm: list[int] = [10, 12, 16, 20, 25, 32]


class AngleConfig(BaseModel):
    # Hough line parameters
    hough_rho: float = 1.0
    hough_theta_deg: float = 1.0      # resolution in degrees
    hough_threshold: int = 80
    hough_min_line_length: int = 100
    hough_max_line_gap: int = 20
    # Tolerance (degrees) for classifying rebar as "aligned"
    alignment_tolerance_deg: float = 5.0


class ReportConfig(BaseModel):
    output_dir: Path = Field(default=BASE_DIR / "outputs" / "reports")
    snapshot_dir: Path = Field(default=BASE_DIR / "outputs" / "snapshots")
    save_annotated_frame: bool = True
    generate_excel: bool = True
    generate_pdf: bool = True
    # Site info printed on reports
    site_name: str = os.getenv("SITE_NAME", "Construction Site A")
    checkpoint_id: str = os.getenv("CHECKPOINT_ID", "Gate-1")


class WebConfig(BaseModel):
    host: str = os.getenv("WEB_HOST", "0.0.0.0")
    port: int = int(os.getenv("WEB_PORT", "5000"))
    debug: bool = os.getenv("WEB_DEBUG", "false").lower() == "true"
    # MJPEG stream quality (1–100)
    stream_quality: int = 75


class AppConfig(BaseModel):
    camera: CameraConfig = Field(default_factory=CameraConfig)
    detection: DetectionConfig = Field(default_factory=DetectionConfig)
    angle: AngleConfig = Field(default_factory=AngleConfig)
    report: ReportConfig = Field(default_factory=ReportConfig)
    web: WebConfig = Field(default_factory=WebConfig)
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    log_dir: Path = Field(default=BASE_DIR / "logs")


# Singleton
cfg = AppConfig()
