#!/usr/bin/env python3
"""
Entry-point CLI for the Rebar Truck Scanner.

Usage examples:
  # Live camera scan with dashboard
  python main.py live

  # Test on a single image file
  python main.py image path/to/truck.jpg

  # Run web dashboard only
  python main.py web

  # Calibrate pixels-per-cm interactively
  python main.py calibrate
"""
from __future__ import annotations
import sys
from pathlib import Path

import click
from loguru import logger

from config import cfg


def _setup_logging() -> None:
    logger.remove()
    logger.add(
        sys.stderr,
        level=cfg.log_level,
        format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}",
        colorize=True,
    )
    cfg.log_dir.mkdir(parents=True, exist_ok=True)
    logger.add(
        cfg.log_dir / "scanner.log",
        rotation="10 MB",
        retention="7 days",
        level="DEBUG",
    )


@click.group()
def cli():
    """Rebar Truck Scanner — AI-powered checkpoint scanning system."""
    _setup_logging()


# ──────────────────────────────────────────────────────────────────
# Commands
# ──────────────────────────────────────────────────────────────────

@cli.command()
@click.option("--no-display", is_flag=True, help="Run headless (no OpenCV window).")
@click.option("--plate", default="UNKNOWN", help="Truck plate for records.")
def live(no_display: bool, plate: str):
    """Continuous live scan from the configured camera."""
    from src.camera import Camera
    from src.pipeline import ScanPipeline

    logger.info("Starting live scan mode...")
    camera = Camera()
    pipeline = ScanPipeline()
    try:
        camera.open()
        pipeline.run_live(camera, display=not no_display)
    finally:
        camera.close()
        pipeline.reporter.export_excel()
        pipeline.reporter.export_pdf()
        logger.info("Session complete. Reports saved.")


@cli.command()
@click.argument("image_path", type=click.Path(exists=True))
@click.option("--plate", default="UNKNOWN", help="Truck plate for records.")
@click.option("--show", is_flag=True, help="Display result in OpenCV window.")
def image(image_path: str, plate: str, show: bool):
    """Scan a single image file (for testing without a camera)."""
    import cv2
    from src.pipeline import ScanPipeline
    from rich.table import Table
    from rich.console import Console

    logger.info(f"Scanning image: {image_path}")
    pipeline = ScanPipeline()
    result = pipeline.process_image_file(image_path, truck_plate=plate)

    # Pretty-print result
    console = Console()
    table = Table(title="Scan Result", show_header=True, header_style="bold cyan")
    table.add_column("Field", style="dim")
    table.add_column("Value")
    r = result.record
    rows = [
        ("Scan ID", r.scan_id),
        ("Rebar Count", str(r.rebar_count)),
        ("Count Method", r.count_method),
        ("Material Type", r.material_type),
        ("Diameter (mm)", str(r.estimated_diameter_mm or "?")),
        ("Surface", r.surface_condition),
        ("Dominant Angle", f"{r.dominant_angle_deg:.1f}°"),
        ("Orientation", r.orientation),
        ("Aligned", "Yes" if r.is_aligned else "No"),
        ("Expected Material", "[green]PASS[/green]" if r.is_expected_material else "[red]FAIL[/red]"),
        ("Processing (ms)", f"{result.processing_ms:.1f}"),
        ("Snapshot", r.snapshot_path),
    ]
    for k, v in rows:
        table.add_row(k, v)
    console.print(table)

    if show:
        cv2.imshow("Rebar Scan Result", result.annotated_frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


@cli.command()
def web():
    """Launch the web dashboard (includes live camera stream)."""
    import subprocess
    logger.info(
        f"Starting web dashboard at http://{cfg.web.host}:{cfg.web.port}"
    )
    subprocess.run([sys.executable, "web/app.py"])


@cli.command()
def calibrate():
    """
    Interactive calibration tool.
    Place a ruler or object of known length in the camera view,
    then click two points to measure pixels-per-cm.
    """
    import cv2
    from src.camera import Camera

    points: list[tuple[int, int]] = []

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append((x, y))
            logger.info(f"Point {len(points)}: ({x}, {y})")

    camera = Camera()
    camera.open()
    cv2.namedWindow("Calibration")
    cv2.setMouseCallback("Calibration", on_click)

    known_cm = click.prompt(
        "Enter the real-world length (cm) of the object you will click",
        type=float,
        default=30.0,
    )

    logger.info("Click two endpoints of the reference object in the window.")
    while len(points) < 2:
        frame = camera.read()
        if frame is None:
            continue
        for p in points:
            cv2.circle(frame, p, 6, (0, 255, 0), -1)
        cv2.imshow("Calibration", frame)
        cv2.waitKey(1)

    import math
    dist_px = math.dist(points[0], points[1])
    px_per_cm = dist_px / known_cm
    logger.info(f"Calibration result: {px_per_cm:.2f} px/cm")
    logger.info(
        f"Set pixels_per_cm={px_per_cm:.2f} in ScanPipeline() constructor."
    )
    camera.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    cli()
