# DOTA dataset preparation, training and evaluation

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

