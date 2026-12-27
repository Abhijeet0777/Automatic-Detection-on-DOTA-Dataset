import io
import tempfile
import zipfile
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from dota_detection.landcover import segment_image, coverage, paint_mask
from dota_detection.report import Scene
from dota_detection.sample import TRAFFIC_NAMES
import web_server as server


class LandCoverTests(TestCase):
    def test_patch_ownership_and_coverage(self):
        im=Image.new("RGB",(1201,733))
        with patch("dota_detection.landcover.segment_tile",
                   side_effect=lambda tile,*args: np.full((tile.height,tile.width),2,dtype=np.uint8)):
            mask=segment_image(im,object())
        self.assertEqual(mask.size,im.size)
        self.assertTrue((np.asarray(mask)==2).all())
        self.assertEqual(coverage(mask)[0]["percent"],100)
        self.assertEqual(paint_mask(mask).getpixel((0,0)),(245,180,84,115))

    def test_combined_api_mask_and_export(self):
        im=Image.new("RGB",(32,40)); image_bytes=io.BytesIO()
        im.save(image_bytes,format="PNG")
        with tempfile.TemporaryDirectory() as temp, patch.object(server,"model",None), patch.object(server,"land_model",None), patch.object(server,"latest",None), patch.object(server,"SAMPLE",Path(temp)), patch.object(server,"load_model",return_value=object()), patch.object(server,"load_landcover_model",return_value=object()), patch.object(server,"inspect_scene",return_value=Scene("test.png","hash",im,[],.01)), patch.object(server,"segment_image",return_value=Image.new("L",im.size,3)):
            c=TestClient(server.app)
            r=c.post("/api/detect",data={"source":"upload","accepted_model":"true","landcover":"true","tile_size":320},files=[("files",("test.png",image_bytes.getvalue(),"image/png"))])
            self.assertEqual(r.status_code,200,r.text)
            data=r.json(); scene=data["scenes"][0]
            self.assertEqual(scene["landcover_coverage"][1]["percent"],100)
            response=c.get(scene["landcover_url"])
            self.assertEqual(response.status_code,200)
            self.assertEqual(Image.open(io.BytesIO(response.content)).size,im.size)
            export=c.post("/api/run/"+data["id"]+"/export",json={})
            z=zipfile.ZipFile(io.BytesIO(export.content))
            self.assertIn("scene_001_landcover_ids.png",z.namelist())
            report=json.loads(z.read("report.json"))
            self.assertEqual(report["scenes"][0]["landcover"]["coverage"][1]["name"],"Roads")

    def test_traffic_sample_routes(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(server,"TRAFFIC",Path(temp)):
            for name in TRAFFIC_NAMES: Image.new("RGB",(20,20)).save(Path(temp)/name)
            c=TestClient(server.app)
            samples=c.get("/api/status").json()["traffic"]
            self.assertEqual(len(samples),3)
            self.assertEqual(c.get(samples[0]["url"]).status_code,200)
            self.assertEqual(c.get("/api/sample/0?sample_set=unknown").status_code,400)
