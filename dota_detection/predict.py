"""Run trusted, oriented-box YOLO weights on whole or tiled images; merge duplicate boxes."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from math import isfinite
from PIL import Image, ImageDraw
from .geometry import Polygon, order_quad, polygon_iou, tile_boxes, tile_count


@dataclass(frozen=True)
class Prediction:
    class_id: int
    name: str
    confidence: float
    corners: Polygon


def classwise_nms(predictions: list[Prediction], threshold: float, limit: int = 2000) -> list[Prediction]:
    if not 0 <= threshold <= 1 or limit <= 0:
        raise ValueError("Invalid NMS threshold or detection limit")
    kept: dict[int, list[Prediction]] = {}
    output = []
    for prediction in sorted(predictions, key=lambda item: -item.confidence):
        if len(output) >= limit:
            break
        existing = kept.setdefault(prediction.class_id, [])
        if any(polygon_iou(prediction.corners, other.corners) > threshold for other in existing):
            continue
        existing.append(prediction)
        output.append(prediction)
    return output


def load_model(weights: str):
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install requirements-ml.txt to use YOLO training and inference.") from exc
    model = YOLO(weights)
    if getattr(model, "task", None) != "obb":
        raise ValueError("Expected trusted oriented bounding-box (OBB) model weights")
    return model


def predict_image(image: Image.Image, model, *, tile_size: int = 1024, overlap: int = 256,
                  confidence: float = 0.25, iou: float = 0.45, imgsz: int = 1024,
                  device: str = "cpu") -> list[Prediction]:
    if not 0 < confidence <= 1 or not 0 <= iou <= 1 or imgsz <= 0:
        raise ValueError("Invalid confidence, IoU or image size")
    if tile_size < 0 or (tile_size and not 0 <= overlap < tile_size):
        raise ValueError("Invalid tile size or overlap")
    width, height = image.size
    if width * height > 100_000_000:
        raise ValueError("Image exceeds the 100 megapixel safety limit")
    if tile_count(width, height, tile_size, overlap) > 256:
        raise ValueError("More than 256 inference tiles; choose larger tiles or lower overlap")
    predictions = []
    for left, top, right, bottom in tile_boxes(width, height, tile_size, overlap):
        tile = image.crop((left, top, right, bottom)).convert("RGB")
        results = model.predict(source=tile, conf=confidence, iou=iou, imgsz=imgsz,
                                device=device, verbose=False, max_det=300)
        if len(results) != 1 or results[0].obb is None:
            raise ValueError("Model did not return oriented-box predictions")
        result = results[0]
        quads = result.obb.xyxyxyxy.cpu().tolist()
        classes = result.obb.cls.cpu().tolist()
        scores = result.obb.conf.cpu().tolist()
        if not len(quads) == len(classes) == len(scores):
            raise ValueError("Inconsistent model outputs")
        for points, class_id, score in zip(quads, classes, scores):
            score = float(score)
            if not isfinite(score) or score < confidence or score > 1:
                continue
            class_id = int(class_id)
            try:
                corners = order_quad((float(x)+left, float(y)+top) for x, y in points)
            except ValueError:
                continue
            name = result.names[class_id]
            predictions.append(Prediction(class_id, str(name), score, corners))
        tile.close()
    return classwise_nms(predictions, iou)


PALETTE = ("#7df9de", "#ffd67d", "#8cb9ff", "#f7aadc", "#e1f29a")


def draw_annotations(image: Image.Image, objects) -> Image.Image:
    result = image.copy().convert("RGB")
    draw = ImageDraw.Draw(result)
    line_width = max(2, min(image.size) // 350)
    for obj in objects:
        color = PALETTE[obj.class_id % len(PALETTE)]
        points = list(obj.corners)
        draw.line(points+[points[0]], fill=color, width=line_width)
        # Labels are derived from parsed annotations or actual predictions, not fabricated detections.
        score = getattr(obj, "confidence", None)
        title = obj.name if score is None else f"{obj.name} {score:.2f}"
        x, y = min(points, key=lambda p: (p[1], p[0]))
        x, y = max(0, int(x)), max(13, int(y))
        draw.text((x, y-13), title, fill=color, stroke_width=1, stroke_fill="#122128")
    return result


def prediction_json(predictions):
    return [asdict(item) for item in predictions]
