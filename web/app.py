"""
Flask web dashboard with live MJPEG stream and scan results.
Access at http://localhost:5000 after running:  python web/app.py
"""
from __future__ import annotations
import sys
import threading
import time
from pathlib import Path

# Allow importing from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request
from flask_socketio import SocketIO, emit
from loguru import logger

from config import cfg
from src.camera import Camera
from src.pipeline import ScanPipeline

app = Flask(__name__)
app.config["SECRET_KEY"] = "rebar-scanner-secret"
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="eventlet")

# ── Globals ────────────────────────────────────────────────────────
camera = Camera()
pipeline = ScanPipeline()
latest_frame: np.ndarray | None = None
latest_result: dict = {}
frame_lock = threading.Lock()


# ── MJPEG stream ───────────────────────────────────────────────────

def _generate_stream():
    quality = cfg.web.stream_quality
    while True:
        with frame_lock:
            frame = latest_frame
        if frame is None:
            time.sleep(0.05)
            continue
        ret, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ret:
            continue
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
        )
        time.sleep(1 / cfg.camera.fps)


def _camera_loop():
    global latest_frame
    camera.open()
    while True:
        frame = camera.read()
        if frame is not None:
            with frame_lock:
                latest_frame = frame
        time.sleep(0.033)   # ~30 fps preview


# ── Routes ─────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html",
                           site=cfg.report.site_name,
                           checkpoint=cfg.report.checkpoint_id)


@app.route("/video_feed")
def video_feed():
    return Response(
        _generate_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/api/scan", methods=["POST"])
def api_scan():
    """Trigger a scan on the current frame."""
    with frame_lock:
        frame = latest_frame.copy() if latest_frame is not None else None
    if frame is None:
        return jsonify({"error": "No frame available"}), 503

    truck_plate = request.json.get("truck_plate", "UNKNOWN") if request.json else "UNKNOWN"
    result = pipeline.process_frame(frame, truck_plate=truck_plate)

    # Update live view with annotated frame
    with frame_lock:
        latest_frame = result.annotated_frame

    data = {
        "scan_id": result.record.scan_id,
        "rebar_count": result.record.rebar_count,
        "material_type": result.record.material_type,
        "estimated_diameter_mm": result.record.estimated_diameter_mm,
        "surface_condition": result.record.surface_condition,
        "is_expected_material": result.record.is_expected_material,
        "dominant_angle_deg": result.record.dominant_angle_deg,
        "orientation": result.record.orientation,
        "is_aligned": result.record.is_aligned,
        "processing_ms": round(result.processing_ms, 1),
        "timestamp": result.record.timestamp,
        "snapshot_path": result.record.snapshot_path,
    }
    socketio.emit("scan_result", data)
    return jsonify(data)


@app.route("/api/summary")
def api_summary():
    return jsonify(pipeline.reporter.get_summary())


@app.route("/api/export/excel", methods=["POST"])
def api_export_excel():
    path = pipeline.reporter.export_excel()
    return jsonify({"path": str(path)})


@app.route("/api/export/pdf", methods=["POST"])
def api_export_pdf():
    path = pipeline.reporter.export_pdf()
    return jsonify({"path": str(path)})


@app.route("/api/history")
def api_history():
    records = [
        {
            "scan_id": r.scan_id,
            "timestamp": r.timestamp,
            "truck_plate": r.truck_plate,
            "rebar_count": r.rebar_count,
            "material_type": r.material_type,
            "is_expected_material": r.is_expected_material,
        }
        for r in pipeline.reporter._records[-50:]  # last 50
    ]
    return jsonify(records)


# ── SocketIO events ────────────────────────────────────────────────

@socketio.on("connect")
def on_connect():
    emit("status", {"message": "Connected to Rebar Scanner"})


# ── Entry point ────────────────────────────────────────────────────

if __name__ == "__main__":
    cam_thread = threading.Thread(target=_camera_loop, daemon=True)
    cam_thread.start()
    logger.info(f"Dashboard: http://{cfg.web.host}:{cfg.web.port}")
    socketio.run(app, host=cfg.web.host, port=cfg.web.port, debug=cfg.web.debug)
