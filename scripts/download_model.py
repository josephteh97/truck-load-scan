"""
Download a pretrained YOLOv8 model for rebar detection.

For production use you need to train/fine-tune on your own rebar dataset.
This script downloads the base yolov8n.pt weights from ultralytics as a
starting point, and also saves a placeholder at models/rebar_yolo.pt.

Training guide: https://docs.ultralytics.com/modes/train/
"""
from pathlib import Path
import shutil

MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)


def download_base_model():
    try:
        from ultralytics import YOLO
        print("Downloading YOLOv8n base weights (≈6 MB)...")
        model = YOLO("yolov8n.pt")   # downloads automatically
        src = Path("yolov8n.pt")
        dst = MODELS_DIR / "yolov8n.pt"
        if src.exists():
            shutil.copy(src, dst)
            print(f"Saved to {dst}")
        # Create symlink so the app finds it as rebar_yolo.pt
        link = MODELS_DIR / "rebar_yolo.pt"
        if not link.exists():
            link.symlink_to("yolov8n.pt")
            print(f"Symlink: {link} → yolov8n.pt")
        print("\nNote: yolov8n.pt is a generic COCO model.")
        print("For rebar-specific detection, fine-tune on a rebar dataset.")
        print("See: https://docs.ultralytics.com/modes/train/")
    except ImportError:
        print("ultralytics not installed. Run:  pip install ultralytics")


if __name__ == "__main__":
    download_base_model()
