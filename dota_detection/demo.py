"""Deterministic synthetic scenes with known quadrilateral labels for pipeline tests."""
from __future__ import annotations
from pathlib import Path
from math import cos, sin, radians
import random
from PIL import Image, ImageDraw
from .annotations import Annotation, CLASS_TO_ID
from .geometry import order_quad


def rotated_box(cx: float, cy: float, width: float, height: float, angle: float):
    theta = radians(angle)
    c, s = cos(theta), sin(theta)
    return order_quad((cx+x*c-y*s, cy+x*s+y*c)
                      for x, y in [(-width/2,-height/2),(width/2,-height/2),
                                   (width/2,height/2),(-width/2,height/2)])


def synthetic_scene(seed: int = 7):
    rng = random.Random(seed)
    image = Image.new("RGB", (640, 384), "#75947d")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 640, 140), fill="#486b77")
    draw.rectangle((0, 160, 640, 199), fill="#595e62")
    draw.line((0, 180, 640, 180), fill="#d5cec3", width=2)
    for _ in range(70):
        x = rng.randint(4, 630)
        y = rng.randint(215, 375)
        draw.ellipse((x, y, x+3, y+3), fill="#4a7056")
    annotations = []
    for name, cx, cy, w, h, color in [
        ("ship", 125, 75, 74, 21, "#d0bda1"),
        ("ship", 330, 80, 58, 19, "#d7a982"),
        ("small-vehicle", 180, 244, 40, 19, "#e6d7a9"),
        ("large-vehicle", 420, 276, 65, 22, "#f5f0d7"),
        ("tennis-court", 515, 85, 63, 34, "#b7bb70"),
    ]:
        points = rotated_box(cx + rng.randint(-7, 7), cy + rng.randint(-5, 5), w, h, rng.randint(-30, 30))
        draw.polygon(points, fill=color, outline="#354448", width=2)
        annotations.append(Annotation(CLASS_TO_ID[name], points))
    return image, annotations


def write_demo(out: Path):
    out = Path(out)
    if out.exists():
        raise ValueError("Demo directory already exists; choose a new path")
    for split, seeds in (("train", (10, 20, 30)), ("val", (40, 50))):
        (out / split / "images").mkdir(parents=True)
        (out / split / "labelTxt").mkdir(parents=True)
        for seed in seeds:
            image, labels = synthetic_scene(seed)
            name = f"synthetic_{seed}"
            image.save(out / split / "images" / f"{name}.png")
            text = "\n".join(" ".join(f"{v:.6f}" for point in ann.corners for v in point)
                             + f" {ann.name} 0" for ann in labels)
            (out / split / "labelTxt" / f"{name}.txt").write_text(text + "\n", encoding="utf-8")
            image.close()
