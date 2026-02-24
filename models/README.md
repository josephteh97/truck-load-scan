# Models Directory

## Quick start (generic COCO weights)
```bash
python scripts/download_model.py
```
This downloads `yolov8n.pt` (pretrained on 80 COCO classes) and creates a
symlink as `rebar_yolo.pt`.  The system will use it immediately, though
detection accuracy for rebar will be limited until you fine-tune.

## Training a custom rebar model

1. **Collect images** — capture top-down frames of truck loads at your checkpoint.
2. **Annotate** — use [Label Studio](https://labelstud.io) or [Roboflow](https://roboflow.com)
   to draw bounding boxes and assign classes:
   - `rebar_bundle`
   - `single_rebar`
   - `steel_plate`
   - `other_material`
3. **Export** in YOLO format and place in `data/annotations/`.
4. **Train:**
   ```bash
   yolo train data=data/rebar.yaml model=yolov8n.pt epochs=100 imgsz=640
   ```
5. **Copy best weights:**
   ```bash
   cp runs/detect/train/weights/best.pt models/rebar_yolo.pt
   ```

## Public rebar datasets (starting points)
- Search Roboflow Universe for "rebar" — several annotated datasets available.
- [Steel rebar detection dataset](https://universe.roboflow.com) (search "rebar")
