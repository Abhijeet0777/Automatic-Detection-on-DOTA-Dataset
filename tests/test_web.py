"""Web API upload, prediction serialization, export and origin protection."""
import io
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from PIL import Image
from fastapi.testclient import TestClient
from dota_detection.predict import Prediction
from dota_detection.report import Scene
import web_server as server

class WebTests(TestCase):
    def test_inference_route_and_report(self):
        image=Image.new("RGB",(64,64))
        b=io.BytesIO();image.save(b,format="PNG")
        pred=Prediction(0,"plane",.8,((1,1),(20,1),(20,20),(1,20)))
        with tempfile.TemporaryDirectory() as tmp, patch.object(server,"model",None), patch.object(server,"latest",None), patch.object(server,"SAMPLE",Path(tmp)), patch.object(server,"load_model",return_value=object()), patch.object(server,"inspect_scene",return_value=Scene("test.png","hash",image,[pred],.04)):
            c=TestClient(server.app)
            self.assertEqual(c.get("/").status_code,200)
            self.assertFalse(c.get("/api/status").json()["sample_ready"])
            r=c.post("/api/detect",data={"source":"upload","accepted_model":"true"},files=[("files",("test.png",b.getvalue(),"image/png"))])
            self.assertEqual(r.status_code,200,r.text)
            data=r.json()
            self.assertEqual(data["scenes"][0]["predictions"][0]["name"],"plane")
            self.assertEqual(c.get(data["scenes"][0]["url"]).status_code,200)
            self.assertEqual(c.post("/api/run/"+data["id"]+"/export",json={"classes":["plane"]}).status_code,200)
            self.assertEqual(c.post("/api/setup",json={"accepted":True},headers={"origin":"https://untrusted.example"}).status_code,403)
