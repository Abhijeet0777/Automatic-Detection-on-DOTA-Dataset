"""Convert raw DOTA splits into a reproducible, independent YOLO-OBB dataset."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import hashlib
import json
import tempfile
import shutil
from PIL import Image

from .annotations import CLASSES, parse_dota, yolo_label
from .geometry import area, intersect_convex, rectangle, tile_boxes, tile_count

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_image_name(relative: Path) -> str:
    prefix = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in relative.stem)[:55]
    suffix = hashlib.sha256(relative.as_posix().encode()).hexdigest()[:12]
    return f"{prefix}_{suffix}"


def prepare_dataset(train: Path, val: Path, out: Path, *, tile_size: int = 0,
                    overlap: int = 256, include_difficult_2: bool = False,
                    edge_tolerance: float = 1.0) -> dict:
    train, val, out = Path(train).resolve(), Path(val).resolve(), Path(out).resolve()
    if train == val or train.is_relative_to(val) or val.is_relative_to(train):
        raise ValueError("Train and validation must refer to independent folders")
    if out.is_relative_to(train) or out.is_relative_to(val):
        raise ValueError("Output must be outside the raw train and validation directories")
    if out.exists():
        raise ValueError("Output directory already exists; use a fresh path to avoid overwriting data")
    if tile_size < 0 or (tile_size and not 0 <= overlap < tile_size):
        raise ValueError("Tile size must be 0 (full image) or positive, with valid overlap")
    if tile_size == 0:
        overlap = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".dota-prep-", dir=out.parent))
    hashes: dict[str, tuple[str, str]] = {}
    manifest = {
        "class_names": list(CLASSES), "tile_size": tile_size, "overlap": overlap,
        "include_difficult_2": include_difficult_2, "edge_tolerance_px": edge_tolerance,
        "splits": {},
    }
    try:
        for split, root in (("train", train), ("val", val)):
            stats = {"source_images": 0, "tiles_written": 0, "positive_tiles": 0,
                     "partial_tiles_skipped": 0, "ignored_tiles_skipped": 0,
                     "labels_written": 0, "eligible_source_objects": 0,
                     "uncovered_objects": 0, "ignored_source_objects": 0}
            counts = Counter()
            split_digest = hashlib.sha256()
            images, labels = root / "images", root / "labelTxt"
            if not images.is_dir() or not labels.is_dir():
                raise ValueError(f"{split}: expected images/ and labelTxt/ folders in {root}")
            files = sorted(path for path in images.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
            if not files:
                raise ValueError(f"{split}: no supported image files found")
            for directory in ("images", "labels"):
                (staging / directory / split).mkdir(parents=True)
            seen_stems = set()
            for path in files:
                rel = path.relative_to(images)
                if rel.with_suffix("").as_posix() in seen_stems:
                    raise ValueError(f"{split}: duplicate image stem {rel}")
                seen_stems.add(rel.with_suffix("").as_posix())
                label = labels / rel.with_suffix(".txt")
                if not label.is_file():
                    raise ValueError(f"{split}: missing annotation file for {rel} (use empty .txt for a verified background image)")
                image_hash = digest(path)
                if image_hash in hashes:
                    previous_split, previous_name = hashes[image_hash]
                    raise ValueError(f"Duplicate image bytes: {previous_split}/{previous_name} and {split}/{rel}")
                hashes[image_hash] = split, str(rel)
                split_digest.update(f"{rel.as_posix()}:{image_hash}:{digest(label)}\n".encode())
                with Image.open(path) as source:
                    width, height = source.size
                    if width * height > 100_000_000:
                        raise ValueError(f"{split}/{rel}: image exceeds the 100 megapixel safety limit")
                    if tile_count(width, height, tile_size, overlap) > 4096:
                        raise ValueError(f"{split}/{rel}: excessive tile count; choose a larger size or lower overlap")
                    image = source.convert("RGB")
                try:
                    annotations = parse_dota(label.read_text(encoding="utf-8-sig"), width, height,
                                             tolerance=edge_tolerance)
                except ValueError as exc:
                    raise ValueError(f"{split}/{rel}: {exc}") from exc
                stats["source_images"] += 1
                eligible = {i for i, ann in enumerate(annotations) if include_difficult_2 or ann.difficulty != 2}
                stats["eligible_source_objects"] += len(eligible)
                stats["ignored_source_objects"] += len(annotations) - len(eligible)
                covered = set()
                for box in tile_boxes(width, height, tile_size, overlap):
                    tile_polygon = rectangle(*box)
                    included = []
                    partial = ignored = False
                    for i, ann in enumerate(annotations):
                        # Reject tiles containing partially visible or deliberately ignored objects,
                        # rather than converting them into unlabeled false-negative examples.
                        if area(intersect_convex(ann.corners, tile_polygon)) <= 1e-6:
                            continue
                        if i not in eligible:
                            ignored = True
                            break
                        if not all(box[0] <= x <= box[2] and box[1] <= y <= box[3] for x, y in ann.corners):
                            partial = True
                            break
                        included.append(i)
                    if ignored:
                        stats["ignored_tiles_skipped"] += 1
                        continue
                    if partial:
                        stats["partial_tiles_skipped"] += 1
                        continue
                    name = f"{safe_image_name(rel)}__{box[0]}_{box[1]}"
                    image.crop(box).save(staging / "images" / split / f"{name}.png")
                    lines = [yolo_label(annotations[i], box) for i in included]
                    (staging / "labels" / split / f"{name}.txt").write_text(
                        ("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
                    stats["tiles_written"] += 1
                    stats["positive_tiles"] += bool(lines)
                    stats["labels_written"] += len(lines)
                    covered.update(included)
                    counts.update(annotations[i].name for i in included)
                stats["uncovered_objects"] += len(eligible - covered)
                image.close()
            if not stats["positive_tiles"]:
                raise ValueError(f"{split}: no positive tiles remain. Try whole images or larger overlapping tiles; check labels.")
            stats["class_label_counts"] = dict(sorted(counts.items()))
            stats["source_content_sha256"] = split_digest.hexdigest()
            manifest["splits"][split] = stats
        # JSON is valid YAML; absolute path avoids Ultralytics relative-dataset ambiguity.
        config = {"path": out.as_posix(), "train": "images/train", "val": "images/val",
                  "names": list(CLASSES)}
        (staging / "data.yaml").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.rename(out)
        return manifest
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
