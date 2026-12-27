## AeroSight v4: combined aerial object detection and land-cover mapping

DOTA v1 object classes do not include generic houses, buildings or roads. Choose
**Objects + land cover** (default) for both YOLO11n-OBB boxes and SegFormer-B2 masks,
or **DOTA objects only** to keep the original detector. SegFormer-B2 is a
third-party pretrained semantic segmentation checkpoint fine-tuned on LoveDA
([model and class config](https://huggingface.co/wu-pr-gw/segformer-b2-finetuned-with-LoveDA),
pinned revision 5c74556c08bebb5f45f50b6f78f61a62c5d220c7;
[LoveDA dataset](https://github.com/Junjue-Wang/LoveDA)). The additional checkpoint
downloads on first combined run (about 110 MB) with consent; it is not redistributed.
All inference runs locally. Use CPU first.

- Colored masks identify predicted building/roof areas (including houses), roads,
  water, forest, agriculture and barren land; background and uncertain pixels stay
  transparent. Building masks cannot distinguish residential from commercial
  buildings or count individual houses. Pixel-area coverage is separate from object counts.
- Segmentation uses overlapping 1024 px context patches resized to the checkpoint’s 512 px input,
  center-owned stitching and a 0.55 maximum softmax probability threshold.
  Small vehicle detection can benefit from 640 or 320 px detection tiles.
- The two viewer toggles independently show DOTA oriented boxes and land-cover masks.
  Export includes full-color annotated imagery, raw class-ID PNG masks and class
  coverage in JSON. Mask IDs are documented in report.json.
- The default Urban traffic option downloads three car-rich examples from [official DOTA128](https://docs.ultralytics.com/datasets/obb/dota128/). These are demonstration tiles, not held-out evaluation. The mixed DOTA8 examples include a validation urban tile plus two training tiles (port and airport). Select Validation tiles to compute the original DOTA object validation summary. The DOTA8 validation sample mostly contains sports facilities. Upload sharper
  aerial imagery for dense urban, vehicle and road analysis; tiny, blurred or
  occluded objects and unseen regions can be missed. The segmentation model's
  land-cover accuracy is not measured by the old DOTA8 object-detection metrics.
  No custom training or universal object detection is claimed.

# AeroSight — Aerial Object Inspection with DOTA and YOLO-OBB

AeroSight is a working computer-vision inspection application for aerial images. It helps analysts review object inventories in aerial survey imagery, such as sports facilities, ships, vehicles and infrastructure. Rotated boxes represent object orientation better than ordinary bounding rectangles.

## Run the real application
Use Python 3.11 or 3.12:
```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ml.txt
python web_server.py
```
Open localhost:8603. Choose the **DOTA8 sample** in the Inspection workspace (default). Review the [DOTA8 sample dataset and attribution](https://docs.ultralytics.com/datasets/obb/dota8/), accept the terms and download the real sample. Allow the official model download, then click **Run automatic detection**. The default model is DOTA-pretrained YOLO11n-OBB, not a synthetic demo or newly trained model. CPU mode is the default; Apple GPU is experimental. Alternatively upload up to eight aerial photographs. No API key is needed.

The application renders before/after images, class counts, inference duration, per-object confidence and pixel-center coordinates. Filter object classes and export a ZIP containing annotated PNGs, CSV and JSON with original-image rotated corners, source hashes, model and processing settings. Coordinates are pixels, not geographic coordinates. Annotation review and synthetic test are secondary tools.

## Actual pretrained inference results
The [measured DOTA8 smoke check](docs/dota8-smoke-check.json) used four official validation tiles, the official YOLO11n-OBB checkpoint, CPU, confidence 0.25, rotated NMS 0.45, image size 1024 and one-to-one class matching at rotated polygon IoU >=0.50.

| Measure | Observed |
|---|---:|
| Real validation tiles | 4 |
| Predicted objects | 9 |
| Matched detections | 8 |
| Unmatched predictions | 1 |
| Missed annotations | 0 |
| Precision | 88.9% |
| Recall | 100% |
| F1 | 0.941 |

The tiny sample is intended only for pipeline sanity testing; the pretrained model was trained on DOTA and overlap cannot be ruled out. These values are not a full DOTA benchmark, mAP result, or evidence of independent generalization. One official label extends beyond a tile boundary; the matching code preserves the original oriented box instead of clipping its corners. The source dataset and pretrained weights are not redistributed.

Reproduce from local sample data downloaded through the UI:
```bash
python -m dota_detection.sample_check --data data/dota8 --output results/dota8
python -m unittest discover -s tests -v
```

## Technical design
```
Aerial images → validation → overlapping tiles → YOLO-OBB inference
                                                    ↓
                   original-image coordinates ← oriented quadrilaterals
                                                    ↓
                         classwise rotated IoU suppression → reports
```
- DOTA v1.0 class mapping and strict quadrilateral parsing.
- Batch inference with overlapping tiles to retain small objects, map coordinates back to the original image, and merge duplicate predictions.
- Confidence-ranked one-to-one polygon IoU matching, class-level visual inventory and structured reports.
- Strict independent train/validation preparation, normalized oriented labels, duplicate-byte checking, tiling manifest and real training CLI.

### Synthetic conversion check (no model)
```bash
python -m dota_detection demo --out data/synthetic
python -m dota_detection prepare --train data/synthetic/train --val data/synthetic/val --out data/prepared_synthetic
```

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

Choose **Automatic detection → Upload aerial images**, upload an authorized image and set confidence and tiling parameters. The app only accepts configured local model weights and does not accept arbitrary weight uploads.

## Repository layout

```
dota_detection/     geometry, annotations, dataset conversion, model workflow
app.py              Streamlit annotation and local model viewer
tests/              unit, synthetic integration and optional UI smoke tests
.github/workflows/   automated checks (no model download or GPU training)
```

## Limitations and attribution

- No full DOTA accuracy or custom trained-model result is claimed. The four-image real smoke test is not an independent benchmark, and regression tests primarily exercise data conversion and algorithmic geometry.
- Input is DOTA **v1.0**; other versions have different classes. Use the prepared data path in `data.yaml` and regenerate after moving the dataset. The converter limits individual images to 100 megapixels for resource safety.
- This is an educational aerial-imagery object-detection demo, not a production monitoring, identification or decision system.
- DOTA: Xia et al., *DOTA: A Large-Scale Dataset for Object Detection in Aerial Images*, CVPR 2018. See [the official project](https://captain-whu.github.io/DOTA/) for downloads and citation information.
- YOLO-OBB API and label format: [Ultralytics OBB documentation](https://docs.ultralytics.com/tasks/obb/). Dependencies and pretrained weights carry their own terms; consult [Ultralytics licensing](https://www.ultralytics.com/license) before distribution or commercial use. The code in this repository is an original implementation; third-party datasets and weights are not redistributed.

## Interview walkthrough

Be ready to explain why oriented boxes suit rotated aerial objects, how DOTA pixel coordinates become normalized YOLO OBB labels, why images are split before tiling, how overlapping tiles are mapped back to the original image, how rotated IoU and NMS differ from axis-aligned alternatives, and why validation on a synthetic image does not establish real model accuracy.

## Custom inspection workbench (recommended)
For the new web interface, install the ML dependencies and launch:
```bash
python -m pip install -r requirements-ml.txt
python web_server.py
```
Open **http://127.0.0.1:8603**. Use the real DOTA8 sample or upload imagery, allow the official weight download, and run automatic detection. The responsive custom dashboard offers an interactive canvas with numbered rotated detections, original/overlay toggling, zoom, batch thumbnails, class filtering, confidence and pixel coordinates, searchable inventory, validation evidence and ZIP export. The FastAPI API schema is available at /docs. The local server binds to loopback and retains only the most recent batch in memory. Do not expose it as a public internet service without authentication and additional resource isolation. The older Streamlit interface remains available for ground-truth annotation review and pipeline tests.
