"""Read original DOTA quadrilaterals and produce normalized YOLO-OBB labels."""
from __future__ import annotations
from dataclasses import dataclass
from math import isfinite
from .geometry import Polygon, order_quad

# DOTA v1.0 class order compatible with Ultralytics DOTAv1 configuration.
CLASSES = ("plane", "ship", "storage-tank", "baseball-diamond", "tennis-court",
           "basketball-court", "ground-track-field", "harbor", "bridge", "large-vehicle",
           "small-vehicle", "helicopter", "roundabout", "soccer-ball-field", "swimming-pool")
CLASS_TO_ID = {name: index for index, name in enumerate(CLASSES)}


@dataclass(frozen=True)
class Annotation:
    class_id: int
    corners: Polygon
    difficulty: int = 0

    @property
    def name(self):
        return CLASSES[self.class_id]


def parse_dota(text: str, width: int, height: int, *, tolerance: float = 1.0) -> list[Annotation]:
    """Validate DOTA data, allowing only small pixel-edge rounding discrepancies."""
    if width <= 0 or height <= 0 or not isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid image dimensions or tolerance")
    result = []
    for number, raw in enumerate(text.lstrip("\ufeff").splitlines(), 1):
        line = raw.strip()
        if not line or line.lower().startswith(("imagesource:", "gsd:")):
            continue
        values = line.split()
        try:
            if len(values) not in (9, 10):
                raise ValueError("Expected eight coordinates, class and optional difficulty")
            coords = [float(value) for value in values[:8]]
            if not all(isfinite(v) for v in coords):
                raise ValueError("Non-finite coordinate")
            name = values[8]
            if name not in CLASS_TO_ID:
                raise ValueError(f"Unknown DOTA v1.0 class: {name}")
            difficulty = int(values[9]) if len(values) == 10 else 0
            if difficulty not in (0, 1, 2):
                raise ValueError("Difficulty must be 0, 1 or 2")
            corners = []
            for x, y in zip(coords[::2], coords[1::2]):
                if not -tolerance <= x <= width + tolerance or not -tolerance <= y <= height + tolerance:
                    raise ValueError("Corner is outside the image bounds")
                corners.append((max(0.0, min(float(width), x)), max(0.0, min(float(height), y))))
            result.append(Annotation(CLASS_TO_ID[name], order_quad(corners), difficulty))
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"DOTA line {number}: {exc}") from exc
    return result


def yolo_label(annotation: Annotation, box: tuple[int, int, int, int]) -> str:
    left, top, right, bottom = box
    width, height = right-left, bottom-top
    if width <= 0 or height <= 0:
        raise ValueError("Invalid tile")
    if not all(left <= x <= right and top <= y <= bottom for x, y in annotation.corners):
        raise ValueError("Annotation is not fully contained in the tile")
    coords = [(value - offset) / dimension for x, y in annotation.corners
              for value, offset, dimension in ((x, left, width), (y, top, height))]
    if not all(0 <= val <= 1 for val in coords):
        raise ValueError("Invalid normalized OBB coordinates")
    return f"{annotation.class_id} " + " ".join(f"{val:.8f}" for val in coords)
