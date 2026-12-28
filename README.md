# AeroSight
### Automatic aerial object detection and urban land-cover mapping

[![CI](https://github.com/Abhijeet0777/Automatic-Detection-on-DOTA-Dataset/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Abhijeet0777/Automatic-Detection-on-DOTA-Dataset/actions/workflows/ci.yml)
[![Python 3.11–3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Computer vision](https://img.shields.io/badge/Computer%20vision-YOLO--OBB%20%2B%20SegFormer-14b8a6)](https://docs.ultralytics.com/tasks/obb/)

**B.Tech Computer Science portfolio project · Abhijeet Kumar Jha**

AeroSight is a local computer-vision workbench for inspecting aerial survey images. It combines oriented object detection (DOTA-pretrained YOLO11n-OBB) with semantic land-cover segmentation (LoveDA-pretrained SegFormer-B2). Analysts can review rotated object boxes, roof/building and road masks, class inventories and downloadable evidence.

## Features

| Capability | Implementation |
| --- | --- |
| Aerial objects | 15 DOTA v1 classes, including vehicles, ships, planes and sports facilities |
| Urban mapping | Building, road, water, forest, agriculture and barren-land pixel masks |
| Tiled inference | Overlapping image tiles, original-coordinate recovery, classwise rotated IoU NMS |
| Interactive inspection | Image uploads or real sample tiles, zoom, boxes and mask toggles, class filters |
| Inventory and export | Object confidences, rotated corners, annotated PNGs, raw mask IDs, CSV and JSON |
| Reproducibility | Real sample smoke checks, dataset conversion, training/evaluation commands and tests |

## Quick start

Install Git and Python 3.11 or 3.12. On a Mac, if needed, run `brew install python@3.12`.

```bash
git clone https://github.com/Abhijeet0777/Automatic-Detection-on-DOTA-Dataset.git
cd Automatic-Detection-on-DOTA-Dataset
bash Run-DOTA.command
```

Open **[http://127.0.0.1:8603](http://127.0.0.1:8603)**. This is the v4 workbench (v3 used port 8602). The launcher creates a virtual environment and installs ML dependencies. Initial installation and model downloads can take several minutes. CPU is the supported first-run setting; no API key is needed.

### Inspect real aerial imagery

1. Select **Urban traffic (DOTA128)**. Review dataset terms and download the sample (about 32 MB).
2. Keep **Objects + land cover** enabled, allow official/pretrained model downloads, and use CPU with 640 px detection tiles. The additional segmentation checkpoint is about 110 MB.
3. Click **Run automatic detection**. Review the colored object boxes and land-cover masks using independent layer controls.
4. Inspect the object inventory and pixel coverage. Export the inspection report.
5. Upload your own authorized JPG, PNG or TIFF aerial images (up to 8), or select DOTA8 mixed or validation samples.

### Manual setup (macOS/Linux)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ml.txt
python web_server.py
```

## Architecture

```mermaid
flowchart TD
    A["Aerial image or real sample"] --> V["Image validation"]
    V --> T["Overlapping detection tiles"]
    V --> S["Overlapping segmentation patches"]
    T --> Y["YOLO11n-OBB"]
    Y --> N["Original coordinates + rotated IoU NMS"]
    S --> B["SegFormer-B2 / LoveDA"]
    B --> P["Softmax threshold + stitched class masks"]
    N --> R["FastAPI inspection results"]
    P --> R
    R --> U["Interactive viewer + object inventory"]
    R --> E["PNG / CSV / JSON report"]
```

## Why two models?

DOTA v1.0 labels objects such as small and large vehicles, ships, planes, bridges and sports facilities. Buildings and roads are absent from its 15 classes. A separate semantic segmentation checkpoint supplies land-cover categories. 

| Model | Output | Approach |
| --- | --- | --- |
| YOLO11n-OBB | Rotated quadrilateral, class, confidence | DOTA-pretrained object detector on overlapping tiles |
| SegFormer-B2 | Per-pixel land-cover class | LoveDA checkpoint; 1024 px context patches resized to 512 px, center-owned stitching, maximum softmax threshold 0.55 |

The road and building masks show predicted regions. They cannot provide a verified house count, distinguish residential from commercial buildings, or represent geographic coordinates. Keep object counts and pixel-coverage percentages separate.

## Measured inference evidence

### DOTA8 object detection smoke check

Four official validation tiles using CPU, confidence 0.25, rotated NMS 0.45, image size 1024 and one-to-one class matching at rotated polygon IoU ≥ 0.50.

| Metric | Observed |
| --- | ---: |
| Images | 4 |
| Predictions | 9 |
| True positives | 8 |
| False positives | 1 |
| False negatives | 0 |
| Precision | 88.9% |
| Recall | 100% |
| F1 | 0.941 |

[Recorded results and settings](docs/dota8-smoke-check.json). This small sanity check may overlap pretraining and is not an independent DOTA benchmark or mAP score.

### Combined-model integration check

A real DOTA128 traffic tile (`P0087__682__1396___0.jpg`) produced 28 small-vehicle and one swimming-pool predictions, with 10.823% predicted building coverage and 12.544% predicted road coverage. These are **model outputs**, not verified counts or segmentation accuracy. A second real DOTA8 image demonstrated mask rendering and successful report export. See [the recorded integration check](docs/urban-inference-check.json).

## Engineering and training

- The converter supports DOTA v1.0 quadrilaterals, normalized YOLO-OBB labels, strict annotation validation, independent splits and exact-duplicate checks.
- Inference maps tile-local corners back into image coordinates and suppresses duplicates with classwise polygon IoU.
- Model loading is local; pretrained weights are downloaded with consent. No full-model training is claimed.
- [Dataset preparation, fine-tuning and evaluation guide](docs/TRAINING.md) documents the optional real DOTA workflow, including GPU considerations.
- [Engineering report](docs/PROJECT_REPORT.md) explains model design, limitations and viva topics.

## Repository map

| Path | Role |
| --- | --- |
| `web/` | Interactive inspection interface |
| `web_server.py` | FastAPI, inputs, model orchestration and export |
| `dota_detection/predict.py` | Tiled OBB inference and suppression |
| `dota_detection/landcover.py` | SegFormer checkpoint and mask processing |
| `dota_detection/geometry.py` | Polygon and rotated IoU operations |
| `dota_detection/prepare.py` | DOTA → YOLO-OBB dataset conversion |
| `dota_detection/report.py` | Matching, rendering, inventory and reporting |
| `docs/` | Measured evidence and training guide |
| `tests/` | Geometry, conversion, reporting, mask and API regression tests |

### Development and reproducibility

The API documentation is available at [http://127.0.0.1:8603/docs](http://127.0.0.1:8603/docs) while running. Main routes are `GET /api/status`, `POST /api/setup`, `POST /api/detect` and `POST /api/run/{id}/export`.

```bash
python -m unittest discover -s tests -v
python -m compileall -q dota_detection app.py web_server.py
node --check web/app.js
# Optional: reproduce the real detection smoke check after downloading DOTA8
python -m dota_detection.sample_check --data data/dota8 --output results/dota8
```

GitHub Actions exercises tests and synthetic annotation conversion without requiring GPU training or a weight download. The legacy Streamlit annotation tool remains available via `python -m streamlit run app.py`.

## Data, model attribution and limitations

- DOTA: Xia et al., *DOTA: A Large-Scale Dataset for Object Detection in Aerial Images*, CVPR 2018. [Official project](https://captain-whu.github.io/DOTA/).
- [DOTA8](https://docs.ultralytics.com/datasets/obb/dota8/) and [DOTA128](https://docs.ultralytics.com/datasets/obb/dota128/) are small real example datasets. The traffic examples and mixed samples are demonstrations, not held-out evaluation.
- [Ultralytics YOLO OBB](https://docs.ultralytics.com/tasks/obb/) and its [licensing terms](https://www.ultralytics.com/license).
- [LoveDA](https://github.com/Junjue-Wang/LoveDA) and [SegFormer-B2 fine-tuned on LoveDA](https://huggingface.co/wu-pr-gw/segformer-b2-finetuned-with-LoveDA), pinned revision `5c74556c08bebb5f45f50b6f78f61a62c5d220c7`.
- Datasets and pretrained checkpoint files are not committed. Image resolution, domain shift, blur and occlusion affect predictions. Segmentation accuracy has not been independently measured in this project.
- This is an educational local inspection tool, not a production mapping or safety-critical system. It retains only the most recent inference batch in memory. Production hosting would require authenticated users and resource isolation.
