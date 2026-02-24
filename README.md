# Rebar Truck Scanner

AI-powered checkpoint scanning system for verifying steel rebar deliveries on lorry trucks.

A camera mounted on an **L-shaped gantry** faces **downward** over the truck bed.
The system:
1. Detects and counts individual rebar rods / bundles
2. Classifies material type (deformed bar, plain round bar, steel plate)
3. Estimates rod diameter (requires calibration)
4. Measures load orientation / angle
5. Logs every scan with a timestamped snapshot and exports reports

---

## Project structure

```
truck-load-scan/
├── main.py                # CLI entry-point
├── config.py              # All settings (env-configurable)
├── requirements.txt
├── .env.example           # Copy to .env and edit
│
├── src/
│   ├── camera.py          # Thread-safe camera capture + perspective warp
│   ├── preprocessor.py    # CLAHE, denoise, binarise
│   ├── detector.py        # YOLOv8 detector (falls back to contours)
│   ├── counter.py         # Hough circle + YOLO count fusion
│   ├── angle_detector.py  # Hough line orientation analysis
│   ├── classifier.py      # Material / surface / diameter classifier
│   ├── reporter.py        # CSV / JSON / Excel / PDF reporting
│   └── pipeline.py        # Orchestrates the full scan cycle
│
├── web/
│   ├── app.py             # Flask + SocketIO dashboard
│   └── templates/
│       └── index.html     # Live camera stream + scan stats UI
│
├── models/
│   ├── README.md          # How to train / download models
│   └── rebar_yolo.pt      # Place custom model here (see models/README.md)
│
├── scripts/
│   ├── setup_camera.py    # List and preview available cameras
│   └── download_model.py  # Download base YOLOv8 weights
│
├── tests/
│   └── test_detector.py   # pytest unit tests
│
└── outputs/
    ├── reports/           # CSV, JSON, Excel, PDF reports
    └── snapshots/         # Annotated frame captures per scan
```

---

## Installation

```bash
# 1. Clone / navigate to project
cd truck-load-scan

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy and configure environment
cp .env.example .env
# Edit .env to set CAMERA_SOURCE, SITE_NAME, etc.

# 5. Download a base YOLO model
python scripts/download_model.py
```

---

## Usage

### Find and test your camera
```bash
python scripts/setup_camera.py
```

### Scan from live camera (terminal mode)
```bash
python main.py live
# Press 's' to trigger a scan + save report
# Press 'q' to quit
```

### Scan from live camera (web dashboard)
```bash
python main.py web
# Open browser: http://localhost:5000
```

### Test on a single image (no camera needed)
```bash
python main.py image path/to/truck_photo.jpg --show
```

### Interactive calibration
```bash
python main.py calibrate
# Click two points on an object of known length
```

### Run tests
```bash
pytest tests/ -v
```

---

## Configuration

All settings live in `config.py` and can be overridden via `.env`:

| Variable | Default | Description |
|---|---|---|
| `CAMERA_SOURCE` | `0` | Camera index or RTSP URL |
| `CAMERA_WIDTH` | `1920` | Capture width |
| `CAMERA_HEIGHT` | `1080` | Capture height |
| `CAMERA_FPS` | `15` | Target FPS |
| `SITE_NAME` | `Construction Site A` | Printed on reports |
| `CHECKPOINT_ID` | `Gate-1` | Printed on reports |
| `WEB_PORT` | `5000` | Dashboard port |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

### Perspective correction (for L-gantry cameras)
In `config.py`, set `warp_src_points` to the 4 corner pixel coordinates
of the truck bed as seen in the raw camera image:
```python
warp_src_points: [[120, 80], [1800, 80], [1900, 1000], [20, 1000]]
```
This maps the trapezoid to a rectangular top-down view.

---

## Detection modes

| Mode | When used | Accuracy |
|---|---|---|
| **YOLOv8 custom** | Custom model present | Highest |
| **YOLOv8 generic** | Fallback COCO model | Medium (no rebar class) |
| **Hough circles** | Cross-section view | Good for end-face shots |
| **Contour counting** | No circles/YOLO | Moderate |

For best results, train a custom YOLOv8 model on your own site images.
See `models/README.md` for instructions.

---

## Camera mounting guide

```
         ┌──────────────────┐
         │   L-GANTRY       │
         │                  │
    ┌────┘  [📷 camera]     │  ← Camera faces straight DOWN
    │       ↓ FOV           │
    └───────────────────────┘
              ↓↓↓
    ┌──────────────────────────┐
    │  TRUCK BED               │
    │  ========================│  ← Rebar bundles
    │  ========================│
    └──────────────────────────┘
```

- Mount camera so the entire truck bed width is visible
- Higher mounting = wider view but lower pixel density per rod
- Use a lens with minimal fisheye distortion
- Ensure consistent lighting (add LED strip to gantry if needed)
- Run `python main.py calibrate` after mounting to set pixels-per-cm


## Quick start

```bash
  cd truck-load-scan
  python -m venv .venv && source .venv/bin/activate
  pip install -r requirements.txt
  cp .env.example .env          # set CAMERA_SOURCE=0 (or your index)
  python scripts/download_model.py   # grabs yolov8n.pt
  python scripts/setup_camera.py     # confirm camera works
  python main.py web                 # open http://localhost:5000

```

  Key things to do after install

  1. Calibrate — run python main.py calibrate with a ruler in view so diameter estimates are accurate
  2. Set warp points — in config.py, set warp_src_points to the 4 corners of the truck bed as visible in the raw camera image — this corrects the perspective from the L-gantry angle
  3. Train a custom model — models/README.md explains how to label your own rebar images and fine-tune YOLOv8 for much higher accuracy than the generic COCO base model


Resume this session with:
claude --resume 66034d53-8eb4-43ed-9b24-d0691ceb4699
