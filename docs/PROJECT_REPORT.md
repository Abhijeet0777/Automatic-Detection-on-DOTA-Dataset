# Final-year project engineering report: AeroSight

## Problem
Manually inspecting high-resolution aerial photographs is time-consuming, and horizontal boxes poorly represent rotated objects. AeroSight creates an analyst-reviewable object inventory.

## Acceptance criteria
- Run a real pretrained oriented-box model on an aerial photo or batch.
- Detect with a confidence threshold and overlap suppression; represent corners in source-image coordinates.
- Provide before/after visualizations, category counts and downloadable machine-readable results.
- Check real labels with one-to-one class and polygon-IoU matching.
- Prepare and validate raw DOTA labels for later model fine-tuning; preserve independent data splits.

## Implementation
Python, Pillow, NumPy, Ultralytics YOLO11-OBB, PyTorch and Streamlit. Divide a large image into overlapping tiles, predict oriented polygons, transform their corner coordinates, merge classwise duplicates with rotated IoU, then render and export an inventory.

## Experimental evidence
See dota8-smoke-check.json and the README: the official pretrained model ran on four real DOTA8 validation images, producing 9 boxes and 8 matches at IoU 0.50. The sample is too small and may overlap model pretraining; it is not a full independent benchmark. Full DOTA training and mAP evaluation remain future work and require dataset access and suitable GPU compute.

## Limitations
Detection is an aid to human review, not authoritative asset counts. No tracking across time, geographic coordinate conversion, or georeferencing. No custom full-DOTA training is claimed. The reports use pixel coordinates; overlapping tiles can still miss or duplicate edge objects.

## Viva topics
OBB vs axis-aligned boxes; normalized labels; overlapping tiles and coordinate projection; polygon IoU; NMS; precision/recall/F1 vs mAP; data leakage; why pretrained models do not count as a custom-trained model.
