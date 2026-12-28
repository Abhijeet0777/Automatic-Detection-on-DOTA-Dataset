# AeroSight | Engineering report

## Problem
Manual inspection of high-resolution aerial images is time-consuming. Aerial objects often rotate relative to the image axes; urban scenes contain both discrete objects and continuous land-cover regions. AeroSight combines two specialized pretrained models in one locally running analysis workflow.

## Object detection pipeline
The browser uploads an image or selects authorized real sample tiles. The API validates image dimensions and limits. Overlapping tiles are processed by YOLO11n-OBB. For each prediction the class, confidence and four oriented corners are projected to original image coordinates. Classwise non-maximum suppression compares rotated polygon intersection over union (IoU) to remove duplicate overlap detections. The viewer supports filtering, overlay inspection and export.

## Land-cover segmentation
DOTA v1 does not annotate generic buildings and roads. SegFormer-B2, fine-tuned on LoveDA, predicts land-cover classes. Overlapping 1024 px patches are resized to 512 px, evaluated by the pretrained network and stitched using center ownership. Pixels below the 0.55 maximum class probability threshold remain unclassified. Class-ID masks are exported separately. Pixel coverage is calculated as the proportion of original image pixels assigned to each class. A roof/building region does not establish that it is an individual house.

## Validation and evidence
The DOTA8 smoke check matches predictions to labeled objects one-to-one by class and rotated IoU ≥ 0.50. Precision is TP/(TP+FP), recall is TP/(TP+FN), and F1 is their harmonic mean. See [the real result](dota8-smoke-check.json). The sample is too small to establish generalization and may overlap model pretraining. The [combined-model check](urban-inference-check.json) verifies integration on real images; the area percentages are predictions, not ground-truth segmentation metrics. Future independent evaluation should measure per-class AP/mAP and segmentation mean IoU on held-out datasets.

## Dataset and training workflow
The converter parses raw DOTA v1 annotation coordinates, checks polygons and independent splits, and writes normalized oriented labels. Tiling keeps fully covered objects and records its choices in a manifest. Training and validation are separate optional CLI steps; [the training guide](TRAINING.md) explains the process. No custom full-DOTA checkpoint is claimed.

## Viva topics
- OBB vs horizontal boxes; object detection vs semantic segmentation.
- Normalized corner coordinates, tiling and stitching.
- Rotated polygon IoU, NMS, confidence and probability thresholds.
- Precision, recall, F1, AP/mAP and segmentation IoU.
- Dataset leakage, pretrained inference vs fine-tuning, pixel vs geographic coordinates.
- Why the sports facilities are prominent in DOTA8 and why the second model predicts roads and buildings.

## Limitations
Aerial image quality and scale affect results; tiny objects can be missed. Models can produce false positives and duplicates. There is no georeferencing, unique-house count, tracking or independently measured land-cover accuracy. Use these outputs for human review.
