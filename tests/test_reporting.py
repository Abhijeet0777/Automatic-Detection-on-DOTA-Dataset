import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from PIL import Image
from dota_detection.predict import Prediction
from dota_detection.report import Scene,make_archive,match_detections,summarize_matches
from dota_detection.sample import sample_truth

class ReportTests(unittest.TestCase):
    def test_one_to_one_matching(self):
        box=((0,0),(10,0),(10,10),(0,10))
        p=Prediction(0,"plane",.9,box)
        self.assertEqual(match_detections([p,p],[p]),{"tp":1,"fp":1,"fn":0})
        self.assertEqual(summarize_matches([{"tp":1,"fp":1,"fn":0}])["recall"],1)
    def test_report_archive(self):
        p=Prediction(0,"plane",.9,((0,0),(10,0),(10,10),(0,10)))
        scene=Scene("=formula.png","abc",Image.new("RGB",(20,20)),[p],.2)
        z=zipfile.ZipFile(io.BytesIO(make_archive([scene],{},"model",classes={"plane"})))
        self.assertEqual(set(z.namelist()),{"scene_001.png","detections.csv","report.json"})
        self.assertIn("'=formula.png",z.read("detections.csv").decode())
        self.assertEqual(json.loads(z.read("report.json"))["scenes"][0]["counts"],{"plane":1})
    def test_sample_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"test.txt"
            path.write_text("0 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5")
            self.assertEqual(sample_truth(path,100,100)[0].class_id,0)
