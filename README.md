# Automatic Object Detection on the DOTA Dataset

A fresh, reproducible computer-vision project for **oriented bounding-box (OBB)** detection in aerial imagery. It validates and converts DOTA v1.0 labels, prepares independent train/validation splits, supports optional conservative tiling, fine-tunes trusted YOLO-OBB weights, evaluates actual trained models, and visualizes annotation or inference results.

The repository includes an offline synthetic scene generator and annotation viewer. **No trained checkpoint, real DOTA dataset or real-world mAP result is bundled.** The synthetic scenes test geometry and data preparation; they are not substitutes for model training.

## Features

- Strict DOTA quadrilateral parsing with the official DOTA v1.0 15-class mapping.
- YOLO-OBB normalization with four perimeter-ordered corners, not horizontal bounding rectangles.
- Original train/validation separation; exact image-byte duplicate checking across and within splits. A preparation manifest reports counts, skipped partial tiles, uncovered objects and source hashes.
- Local YOLO-OBB training and validation; tiled model inference with coordinate projection and per-class polygon-IoU duplicate suppression.
- Streamlit annotation/inference viewer, annotated PNG and JSON downloads, CLI and automated regression tests.

## Quick start

Use Python 3.11 or 3.12. On your Mac or Linux computer:

```bash
python3 -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The default synthetic annotation demo works without pretrained weights. Select **Inspect your DOTA image** to upload an aerial image and its matching raw DOTA label file. It shows ground truth, not inferred objects.

## Smoke-test the pipeline

```bash
python -m dota_detection demo --out data/synthetic
python -m dota_detection prepare --train data/synthetic/train \
  --val data/synthetic/val --out data/prepared_synthetic
python -m unittest discover -s tests -v
```

The generator creates distinct synthetic images for both splits, with known oriented corners. Preparation writes normalized YOLO labels, images, `data.yaml` and `manifest.json`. This exercise is independent of YOLO/PyTorch and can be run on a CPU.

## Prepare the real DOTA v1.0 dataset

Download DOTA from the [official dataset project](https://captain-whu.github.io/DOTA/). Review the dataset provider's access and usage conditions, and cite the dataset papers in work using it. The original annotated train and validation splits should be extracted to:

```
data/dota-raw/
  train/
    images/
      P0001.png
    labelTxt/
      P0001.txt
  val/
    images/
      P0002.png
    labelTxt/
      P0002.txt
```

Names are illustrative; image paths and annotation stems must agree. Use an explicitly empty label file for a verified background image. Missing, malformed or out-of-bounds labels stop preparation with an explanation rather than silently disappearing.

```bash
python -m dota_detection prepare --train data/dota-raw/train \
  --val data/dota-raw/val --out data/dota-yolo
```

The default preserves whole images and exact annotations. Optional tiling:

```bash
python -m dota_detection prepare --train data/dota-raw/train \
  --val data/dota-raw/val --out data/dota-tiled \
  --tile-size 1024 --overlap 256
```

Conservative tiling never invents a rectangle from a clipped polygon: a tile that intersects a partially visible or ignored object is dropped. Difficulty 0/1 labels are retained; difficulty 2 is excluded by default, and intersecting tiles are dropped to avoid unlabeled positives. Use `--include-difficult-2` deliberately if appropriate for your training use case. YOLO labels do not preserve DOTA difficulty flags. Whole images or separately obtained official DOTA tiles can be preferable for dense scenes.

**Inspect the manifest before training.** Uncovered objects or heavily reduced positive tiles mean tiling settings need adjustment. Exact file hashes detect byte-identical images, not near-duplicates. This converter is not an implementation of the official DOTA split/merge benchmark.

## Train an oriented detector

Install the optional ML dependencies (including Ultralytics and PyTorch):

```bash
python -m pip install -r requirements-ml.txt
python -m dota_detection train --data data/dota-yolo/data.yaml \
  --weights yolo11n-obb.pt --epochs 50 --imgsz 1024 --batch 4 --device cpu
```

Use a supported, official OBB model identifier or a trusted locally available OBB checkpoint. Official weights will download if not already available. Do not load unknown checkpoint files. YOLO training on the full dataset is computationally expensive on CPU; use an appropriate GPU and device argument if available. On Apple Silicon, try CPU first; MPS support depends on the installed PyTorch/Ultralytics versions and is not verified here. For large images a GPU and appropriate tiling are recommended. For a brief **synthetic smoke training** only, use `--data data/prepared_synthetic/data.yaml --epochs 1 --imgsz 640 --batch 2 --device cpu` — never report this as a DOTA-trained model.

## Evaluate and predict

Use the actual `best.pt` produced by training (locate it in the run directory):

```bash
python -m dota_detection evaluate --data data/dota-yolo/data.yaml \
  --weights runs/dota_obb/weights/best.pt --device cpu --output results/validation.json

python -m dota_detection predict --image path/to/aerial-image.png \
  --weights runs/dota_obb/weights/best.pt --out results/image-01
```

Validation exports the real metrics returned by Ultralytics, along with model/dataset hashes and dependency versions. The metrics are evaluated on the prepared validation split (tile-level if tiled), **not** official DOTA leaderboard metrics. Use the official evaluation toolkit for a comparable benchmark.

Inference defaults to overlapping 1024px tiles, maps each rotated quadrilateral back into original image coordinates, and uses per-class polygon IoU to suppress duplicates. Use `--tile-size 0` for whole-image inference. The output is an annotated PNG and structured predictions JSON containing names, confidences, and original-image corner coordinates. Detections are limited to 300 candidates per tile and 2,000 merged predictions; these limits, edge artifacts and model calibration affect quality.

For the interactive model interface:

```bash
DOTA_WEIGHTS="$PWD/runs/dota_obb/weights/best.pt" python -m streamlit run app.py
```

Choose **Run trained model**, upload an authorized image and set confidence and tiling parameters. The app only accepts configured local model weights and does not accept arbitrary weight uploads.

## Repository layout

```
dota_detection/     geometry, annotations, dataset conversion, model workflow
app.py              Streamlit annotation and local model viewer
tests/              unit, synthetic integration and optional UI smoke tests
.github/workflows/   automated checks (no model download or GPU training)
```

## Limitations and attribution

- No numerical detector accuracy is claimed without training and evaluation on an actual dataset. The tests exercise data conversion and algorithmic geometry, not neural-network quality.
- Input is DOTA **v1.0**; other versions have different classes. Use the prepared data path in `data.yaml` and regenerate after moving the dataset. The converter limits individual images to 100 megapixels for resource safety.
- This is an educational aerial-imagery object-detection demo, not a production monitoring, identification or decision system.
- DOTA: Xia et al., *DOTA: A Large-Scale Dataset for Object Detection in Aerial Images*, CVPR 2018. See [the official project](https://captain-whu.github.io/DOTA/) for downloads and citation information.
- YOLO-OBB API and label format: [Ultralytics OBB documentation](https://docs.ultralytics.com/tasks/obb/). Dependencies and pretrained weights carry their own terms; consult [Ultralytics licensing](https://www.ultralytics.com/license) before distribution or commercial use. The code in this repository is an original implementation; third-party datasets and weights are not redistributed.

## Interview walkthrough

Be ready to explain why oriented boxes suit rotated aerial objects, how DOTA pixel coordinates become normalized YOLO OBB labels, why images are split before tiling, how overlapping tiles are mapped back to the original image, how rotated IoU and NMS differ from axis-aligned alternatives, and why validation on a synthetic image does not establish real model accuracy.
