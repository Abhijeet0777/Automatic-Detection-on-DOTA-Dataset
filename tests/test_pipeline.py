import json
from pathlib import Path
import tempfile
import unittest
from PIL import Image

from dota_detection.annotations import parse_dota, yolo_label, CLASS_TO_ID
from dota_detection.geometry import order_quad, area, rectangle, polygon_iou, intersect_convex, tile_starts
from dota_detection.demo import write_demo, synthetic_scene, rotated_box
from dota_detection.prepare import prepare_dataset
from dota_detection.predict import Prediction, classwise_nms, predict_image, draw_annotations


class GeometryTests(unittest.TestCase):
    def test_quad_order_and_invalid(self):
        ordered = order_quad([(10,10),(0,0),(10,0),(0,10)])
        self.assertAlmostEqual(area(ordered), 100)
        self.assertGreater(area(rotated_box(100,100,20,10,32)),199.99)
        for pts in [[(0,0),(1,1),(2,2),(3,3)],[(0,0),(2,0),(1,.1),(0,2)]]:
            with self.assertRaises(ValueError):
                order_quad(pts)

    def test_exact_iou(self):
        a = rectangle(0,0,10,10)
        b = rectangle(5,0,15,10)
        self.assertAlmostEqual(polygon_iou(a,b), 1/3)
        self.assertAlmostEqual(polygon_iou(a,a), 1)
        self.assertEqual(polygon_iou(a,rectangle(10,0,20,10)),0)
        rot = rotated_box(10,10,8,4,45)
        self.assertAlmostEqual(polygon_iou(rot,rot[::-1]),1)
        self.assertAlmostEqual(area(intersect_convex(a,b)),50)

    def test_tile_coverage(self):
        self.assertEqual(tile_starts(1100, 640, 128), [0,460])
        self.assertEqual(tile_starts(100,640,128), [0])
        with self.assertRaises(ValueError):
            tile_starts(1100,640,640)

    def test_dota_parse_and_normalize(self):
        raw = "imagesource:GoogleEarth\ngsd:0.5\n10 20 30 20 30 40 10 40 ship 0"
        object_ = parse_dota(raw,100,100)[0]
        self.assertEqual(object_.class_id, CLASS_TO_ID["ship"])
        result = yolo_label(object_, (0,0,50,50)).split()
        self.assertEqual(len(result), 9)
        self.assertAlmostEqual(float(result[1]),0.2)
        self.assertTrue(all(0 <= float(v) <= 1 for v in result[1:]))
        with self.assertRaises(ValueError):
            yolo_label(object_, (20,20,50,50))

    def test_bad_labels(self):
        for line in [
          "nan 0 10 0 10 10 0 10 ship 0",
          "0 0 10 0 10 10 0 10 unknown 0",
          "0 0 10 0 10 10 0 10 ship 9",
          "0 0 10 0 10 10 -20 10 ship 0",
          "0 0 3 0 3 0 0 0 ship 0",
          "1 2 3",
        ]:
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse_dota(line, 100, 100)

    def test_nms_and_class_separation(self):
        a = rectangle(10, 10, 30, 30)
        preds = [Prediction(1,"ship",0.8,a), Prediction(1,"ship",0.95,a),
                 Prediction(10,"small-vehicle",0.7,a)]
        result = classwise_nms(preds, 0.5)
        self.assertEqual([p.confidence for p in result], [.95,.7])


class PreparationTests(unittest.TestCase):
    def test_demo_prepare_and_manifest(self):
        with tempfile.TemporaryDirectory() as root:
            raw, out = Path(root)/"raw", Path(root)/"converted"
            write_demo(raw)
            report = prepare_dataset(raw/"train",raw/"val",out,tile_size=0)
            self.assertEqual(report["splits"]["train"]["source_images"],3)
            self.assertEqual(report["splits"]["val"]["labels_written"],10)
            config = json.loads((out/"data.yaml").read_text())
            self.assertEqual(config["path"], out.resolve().as_posix())
            self.assertEqual(len(config["names"]),15)
            labels = list((out/"labels"/"train").glob("*.txt"))
            self.assertEqual(len(labels),3)
            self.assertTrue(all(len(line.split())==9 for f in labels for line in f.read_text().splitlines()))
            with self.assertRaises(ValueError):
                prepare_dataset(raw/"train",raw/"val",out,tile_size=0)

    def test_duplicate_images_rejected_atomically(self):
        with tempfile.TemporaryDirectory() as root:
            import shutil
            raw, out = Path(root)/"raw", Path(root)/"converted"
            write_demo(raw)
            shutil.copyfile(raw/"train/images/synthetic_10.png",raw/"val/images/synthetic_40.png")
            with self.assertRaisesRegex(ValueError,"Duplicate image"):
                prepare_dataset(raw/"train",raw/"val",out,tile_size=0)
            self.assertFalse(out.exists())

    def test_missing_annotations_fail(self):
        with tempfile.TemporaryDirectory() as root:
            raw, out = Path(root)/"raw", Path(root)/"converted"
            write_demo(raw)
            (raw/"val/labelTxt/synthetic_40.txt").unlink()
            with self.assertRaisesRegex(ValueError,"missing annotation"):
                prepare_dataset(raw/"train",raw/"val",out,tile_size=0)
            self.assertFalse(out.exists())

    def test_partial_tiles_are_reported(self):
        with tempfile.TemporaryDirectory() as root:
            raw, out = Path(root)/"raw", Path(root)/"converted"
            write_demo(raw)
            report = prepare_dataset(raw/"train",raw/"val",out,tile_size=360,overlap=180)
            self.assertGreater(report["splits"]["train"]["partial_tiles_skipped"],0)
            self.assertGreater(report["splits"]["train"]["positive_tiles"],0)
            self.assertGreater(report["splits"]["train"]["uncovered_objects"],0)

    def test_all_positive_tiles_removed_fails_instead_of_misleading_training(self):
        with tempfile.TemporaryDirectory() as root:
            raw, out = Path(root)/"raw", Path(root)/"converted"
            write_demo(raw)
            with self.assertRaisesRegex(ValueError,"no positive tiles"):
                prepare_dataset(raw/"train",raw/"val",out,tile_size=320,overlap=120)
            self.assertFalse(out.exists())

    def test_annotation_overlay(self):
        image, labels = synthetic_scene()
        rendered = draw_annotations(image,labels)
        self.assertEqual(rendered.size,image.size)
        self.assertNotEqual(rendered.tobytes(),image.tobytes())


class FakeTensor:
    def __init__(self, values): self.values = values
    def cpu(self): return self
    def tolist(self): return self.values


class PredictorTests(unittest.TestCase):
    def test_tiled_coordinate_mapping_and_nms(self):
        from types import SimpleNamespace
        class FakeModel:
            def __init__(self): self.calls = 0
            def predict(self, **kwargs):
                # Coordinates of same global object seen by two horizontally overlapping tiles.
                offset = (0,60)[self.calls]
                self.calls += 1
                box = [[point[0]-offset,point[1]] for point in rectangle(70,10,90,30)]
                return [SimpleNamespace(obb=SimpleNamespace(xyxyxyxy=FakeTensor([box]),
                    cls=FakeTensor([1]),conf=FakeTensor([.9])),names={1:"ship"})]
        result = predict_image(Image.new("RGB",(160,100)),FakeModel(),tile_size=100,overlap=40)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0].corners,rectangle(70,10,90,30))

if __name__ == "__main__":
    unittest.main()
