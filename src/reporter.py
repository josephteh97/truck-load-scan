"""
Report generator — produces per-scan records and exports to Excel / PDF.
"""
from __future__ import annotations
import csv
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from loguru import logger

from config import cfg
from src.counter import CountResult
from src.angle_detector import AngleResult
from src.classifier import ClassifyResult


@dataclass
class ScanRecord:
    scan_id: str
    timestamp: str
    truck_plate: str
    site_name: str
    checkpoint_id: str
    rebar_count: int
    count_method: str
    count_confidence: float
    dominant_angle_deg: float
    orientation: str
    is_aligned: bool
    material_type: str
    estimated_diameter_mm: float | None
    surface_condition: str
    is_expected_material: bool
    notes: list[str] = field(default_factory=list)
    snapshot_path: str = ""


class Reporter:
    """Saves scan records and generates summary reports."""

    def __init__(self):
        self._cfg = cfg.report
        self._cfg.output_dir.mkdir(parents=True, exist_ok=True)
        self._cfg.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self._records: list[ScanRecord] = []
        self._csv_path = self._cfg.output_dir / "scan_log.csv"
        self._json_path = self._cfg.output_dir / "scan_log.json"
        self._init_csv()

    # ──────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────

    def record_scan(
        self,
        frame: np.ndarray,
        count_result: CountResult,
        angle_result: AngleResult,
        classify_result: ClassifyResult,
        truck_plate: str = "UNKNOWN",
    ) -> ScanRecord:
        scan_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
        ts = datetime.now().isoformat(timespec="seconds")

        # Save snapshot
        snapshot_path = ""
        if self._cfg.save_annotated_frame and frame is not None:
            snap_file = self._cfg.snapshot_dir / f"{scan_id}.jpg"
            cv2.imwrite(str(snap_file), frame)
            snapshot_path = str(snap_file)

        record = ScanRecord(
            scan_id=scan_id,
            timestamp=ts,
            truck_plate=truck_plate,
            site_name=cfg.report.site_name,
            checkpoint_id=cfg.report.checkpoint_id,
            rebar_count=count_result.count,
            count_method=count_result.method,
            count_confidence=round(count_result.confidence, 3),
            dominant_angle_deg=round(angle_result.dominant_angle_deg, 2),
            orientation=angle_result.orientation,
            is_aligned=angle_result.is_aligned,
            material_type=classify_result.material_type,
            estimated_diameter_mm=classify_result.estimated_diameter_mm,
            surface_condition=classify_result.surface_condition,
            is_expected_material=classify_result.is_expected_material,
            notes=classify_result.notes,
            snapshot_path=snapshot_path,
        )

        self._records.append(record)
        self._append_csv(record)
        self._save_json()
        logger.info(f"Scan recorded: {scan_id} | count={record.rebar_count} | "
                    f"material={record.material_type}")
        return record

    def export_excel(self, path: Path | None = None) -> Path:
        try:
            import pandas as pd
            out = path or (self._cfg.output_dir / "rebar_report.xlsx")
            df = pd.DataFrame([asdict(r) for r in self._records])
            df["notes"] = df["notes"].apply(lambda x: "; ".join(x))
            df.to_excel(str(out), index=False)
            logger.info(f"Excel report saved → {out}")
            return out
        except ImportError:
            logger.warning("pandas/openpyxl not installed. Skipping Excel export.")
            return Path()

    def export_pdf(self, path: Path | None = None) -> Path:
        try:
            from reportlab.lib.pagesizes import A4
            from reportlab.lib import colors
            from reportlab.platypus import (
                SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
            )
            from reportlab.lib.styles import getSampleStyleSheet

            out = path or (self._cfg.output_dir / "rebar_report.pdf")
            doc = SimpleDocTemplate(str(out), pagesize=A4)
            styles = getSampleStyleSheet()
            elements = []

            elements.append(Paragraph("Rebar Truck Scan Report", styles["Title"]))
            elements.append(Paragraph(
                f"Site: {cfg.report.site_name} | "
                f"Checkpoint: {cfg.report.checkpoint_id} | "
                f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                styles["Normal"]
            ))
            elements.append(Spacer(1, 12))

            headers = ["Scan ID", "Timestamp", "Plate", "Count",
                       "Angle°", "Material", "Dia(mm)", "Surface", "OK"]
            data = [headers]
            for r in self._records:
                data.append([
                    r.scan_id, r.timestamp, r.truck_plate,
                    str(r.rebar_count),
                    f"{r.dominant_angle_deg:.1f}",
                    r.material_type,
                    str(r.estimated_diameter_mm or "-"),
                    r.surface_condition,
                    "✓" if r.is_expected_material else "✗",
                ])

            table = Table(data, repeatRows=1)
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2E4057")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                 [colors.white, colors.HexColor("#F0F4F8")]),
            ]))
            elements.append(table)
            doc.build(elements)
            logger.info(f"PDF report saved → {out}")
            return out
        except ImportError:
            logger.warning("reportlab not installed. Skipping PDF export.")
            return Path()

    def get_summary(self) -> dict:
        if not self._records:
            return {"total_scans": 0}
        total = len(self._records)
        ok = sum(1 for r in self._records if r.is_expected_material)
        return {
            "total_scans": total,
            "passed": ok,
            "failed": total - ok,
            "total_rebar_counted": sum(r.rebar_count for r in self._records),
            "materials": {
                m: sum(1 for r in self._records if r.material_type == m)
                for m in set(r.material_type for r in self._records)
            },
        }

    # ──────────────────────────────────────────────────────────────
    # CSV helpers
    # ──────────────────────────────────────────────────────────────

    def _init_csv(self) -> None:
        if not self._csv_path.exists():
            with open(self._csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(ScanRecord.__dataclass_fields__))
                writer.writeheader()

    def _append_csv(self, record: ScanRecord) -> None:
        with open(self._csv_path, "a", newline="") as f:
            d = asdict(record)
            d["notes"] = "; ".join(d["notes"])
            writer = csv.DictWriter(f, fieldnames=list(ScanRecord.__dataclass_fields__))
            writer.writerow(d)

    def _save_json(self) -> None:
        with open(self._json_path, "w") as f:
            json.dump([asdict(r) for r in self._records], f, indent=2, default=str)
