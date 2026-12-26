"""Geometry helpers for convex, oriented quadrilateral annotations."""
from __future__ import annotations
from math import atan2, isfinite
from typing import Iterable

Point = tuple[float, float]
Polygon = tuple[Point, ...]
EPS = 1e-8


def cross(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def signed_area(points: Polygon) -> float:
    if len(points) < 3:
        return 0.0
    return sum(a[0] * b[1] - b[0] * a[1]
               for a, b in zip(points, points[1:] + points[:1])) / 2.0


def area(points: Polygon) -> float:
    return abs(signed_area(points))


def order_quad(points: Iterable[Point]) -> Polygon:
    """Canonicalize perimeter order; reject duplicate, nonconvex and degenerate points."""
    pts = tuple((float(x), float(y)) for x, y in points)
    if len(pts) != 4 or len(set(pts)) != 4 or not all(isfinite(v) for p in pts for v in p):
        raise ValueError("Expected four distinct finite corners")
    cx = sum(p[0] for p in pts) / 4
    cy = sum(p[1] for p in pts) / 4
    ordered = tuple(sorted(pts, key=lambda p: atan2(p[1] - cy, p[0] - cx)))
    if signed_area(ordered) < 0:
        ordered = ordered[::-1]
    if area(ordered) <= EPS or any(cross(ordered[i], ordered[(i+1)%4], ordered[(i+2)%4]) <= EPS
                                   for i in range(4)):
        raise ValueError("Corners must form a non-degenerate convex quadrilateral")
    start = min(range(4), key=lambda i: (ordered[i][1], ordered[i][0]))
    return ordered[start:] + ordered[:start]


def rectangle(left: float, top: float, right: float, bottom: float) -> Polygon:
    return ((left, top), (right, top), (right, bottom), (left, bottom))


def bounds(points: Polygon) -> tuple[float, float, float, float]:
    return min(p[0] for p in points), min(p[1] for p in points), max(p[0] for p in points), max(p[1] for p in points)


def intersect_convex(subject: Polygon, clip: Polygon) -> Polygon:
    """Sutherland–Hodgman convex polygon intersection, independent of winding."""
    if signed_area(clip) < 0:
        clip = clip[::-1]
    output = list(subject)
    for a, b in zip(clip, clip[1:] + clip[:1]):
        points = output
        output = []
        if not points:
            break
        prev = points[-1]
        prev_cross = cross(a, b, prev)
        for curr in points:
            curr_cross = cross(a, b, curr)
            prev_inside = prev_cross >= -EPS
            curr_inside = curr_cross >= -EPS
            if prev_inside != curr_inside:
                denom = prev_cross - curr_cross
                if abs(denom) > EPS:
                    t = prev_cross / denom
                    output.append((prev[0] + (curr[0]-prev[0])*t, prev[1] + (curr[1]-prev[1])*t))
            if curr_inside:
                output.append(curr)
            prev = curr
            prev_cross = curr_cross
    return tuple(output)


def polygon_iou(a: Polygon, b: Polygon) -> float:
    ax1, ay1, ax2, ay2 = bounds(a)
    bx1, by1, bx2, by2 = bounds(b)
    if min(ax2, bx2) <= max(ax1, bx1) or min(ay2, by2) <= max(ay1, by1):
        return 0.0
    intersection = area(intersect_convex(a, b))
    union = area(a) + area(b) - intersection
    return min(1.0, max(0.0, intersection / union)) if union > EPS else 0.0


def tile_starts(length: int, size: int, overlap: int) -> list[int]:
    if length <= 0 or size <= 0 or not 0 <= overlap < size:
        raise ValueError("Invalid tile size or overlap")
    if length <= size:
        return [0]
    starts = list(range(0, length-size+1, size-overlap))
    if starts[-1] != length-size:
        starts.append(length-size)
    return starts


def tile_count(width: int, height: int, size: int, overlap: int) -> int:
    if width <= 0 or height <= 0 or size < 0:
        raise ValueError("Invalid image/tiling dimensions")
    if size == 0:
        return 1
    if not 0 <= overlap < size:
        raise ValueError("Invalid overlap")
    stride = size - overlap
    def count(length: int):
        return 1 if length <= size else 1 + (length - size + stride - 1) // stride
    return count(width) * count(height)


def tile_boxes(width: int, height: int, size: int, overlap: int):
    if size == 0:
        yield (0, 0, width, height)
        return
    for y in tile_starts(height, size, overlap):
        for x in tile_starts(width, size, overlap):
            yield (x, y, min(x+size, width), min(y+size, height))
