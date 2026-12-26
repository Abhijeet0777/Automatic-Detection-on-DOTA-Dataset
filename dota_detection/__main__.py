"""Command-line dataset preparation, training, evaluation and prediction."""
from pathlib import Path
import argparse
import json
import math
import hashlib
from PIL import Image
from .demo import write_demo
from .prepare import prepare_dataset, digest
from .predict import load_model, predict_image, draw_annotations, prediction_json


def positive_int(text):
    n = int(text)
    if n <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


def _metrics(args):
    model = load_model(args.weights)
    metrics = model.val(data=str(args.data.resolve()), imgsz=args.imgsz, device=args.device,
                        split="val", project=str(args.project), name="validation", exist_ok=False)
    result = {}
    for name, value in getattr(metrics, "results_dict", {}).items():
        try:
            numeric = float(value)
        except (ValueError, TypeError):
            continue
        if math.isfinite(numeric):
            result[name] = numeric
    if not result:
        raise RuntimeError("Validation returned no finite metrics")
    import ultralytics
    import torch
    weights_path = Path(args.weights)
    report = {"evaluation_scope": "YOLO-OBB validation split (tile-level if tiled); not official DOTA leaderboard",
              "weights": str(args.weights),
              "weights_sha256": digest(weights_path) if weights_path.is_file() else None,
              "dataset_yaml_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
              "ultralytics_version": ultralytics.__version__, "torch_version": torch.__version__,
              "imgsz": args.imgsz, "device": args.device, "metrics": result}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    demo = subs.add_parser("demo", help="Create synthetic DOTA-format train/val scenes")
    demo.add_argument("--out", type=Path, required=True)
    prepare = subs.add_parser("prepare", help="Convert independent train/val raw DOTA folders")
    prepare.add_argument("--train", type=Path, required=True)
    prepare.add_argument("--val", type=Path, required=True)
    prepare.add_argument("--out", type=Path, required=True)
    prepare.add_argument("--tile-size", type=int, default=0, help="0 for whole images")
    prepare.add_argument("--overlap", type=int, default=256)
    prepare.add_argument("--include-difficult-2", action="store_true")
    prepare.add_argument("--edge-tolerance", type=float, default=1.0)
    train = subs.add_parser("train", help="Train or fine-tune YOLO OBB")
    val = subs.add_parser("evaluate", help="Validate trained OBB weights")
    for command in (train, val):
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--weights", required=True, help="Trusted OBB checkpoint or supported official model identifier")
        command.add_argument("--device", default="cpu")
        command.add_argument("--imgsz", type=positive_int, default=1024)
        command.add_argument("--project", type=Path, default=Path("runs"))
    train.add_argument("--epochs", type=positive_int, default=50)
    train.add_argument("--batch", type=positive_int, default=4)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--name", default="dota_obb")
    val.add_argument("--output", type=Path, default=Path("results/validation.json"))
    predict = subs.add_parser("predict", help="Detect on an image using trusted OBB weights")
    predict.add_argument("--weights", required=True)
    predict.add_argument("--image", type=Path, required=True)
    predict.add_argument("--out", type=Path, required=True)
    predict.add_argument("--tile-size", type=int, default=1024)
    predict.add_argument("--overlap", type=int, default=256)
    predict.add_argument("--confidence", type=float, default=0.25)
    predict.add_argument("--iou", type=float, default=0.45)
    predict.add_argument("--device", default="cpu")
    predict.add_argument("--imgsz", type=positive_int, default=1024)
    args = parser.parse_args()
    if args.command == "demo":
        write_demo(args.out)
        print(f"Synthetic dataset written to {args.out}")
    elif args.command == "prepare":
        report = prepare_dataset(args.train, args.val, args.out, tile_size=args.tile_size,
                                 overlap=args.overlap, include_difficult_2=args.include_difficult_2,
                                 edge_tolerance=args.edge_tolerance)
        print(json.dumps(report, indent=2))
    elif args.command == "train":
        model = load_model(args.weights)
        model.train(data=str(args.data.resolve()), epochs=args.epochs, batch=args.batch,
                    imgsz=args.imgsz, device=args.device, seed=args.seed,
                    project=str(args.project), name=args.name, exist_ok=False)
    elif args.command == "evaluate":
        _metrics(args)
    elif args.command == "predict":
        if args.out.exists():
            raise ValueError("Output path already exists; choose a fresh directory")
        model = load_model(args.weights)
        with Image.open(args.image) as source:
            if source.width * source.height > 100_000_000:
                raise ValueError("Image exceeds the 100 megapixel safety limit")
            image = source.convert("RGB")
        results = predict_image(image, model, tile_size=args.tile_size, overlap=args.overlap,
                                confidence=args.confidence, iou=args.iou,
                                imgsz=args.imgsz, device=args.device)
        args.out.mkdir(parents=True)
        draw_annotations(image, results).save(args.out / "detections.png")
        (args.out / "predictions.json").write_text(json.dumps(prediction_json(results), indent=2)+"\n",
                                                    encoding="utf-8")
        print(f"{len(results)} model predictions written to {args.out}")


if __name__ == "__main__":
    main()
