"""Streamlit smoke test for real-data entry point and annotation reviewer."""
import importlib.util
from pathlib import Path
import unittest
@unittest.skipUnless(importlib.util.find_spec("streamlit"),"Streamlit not installed")
class AppSmokeTest(unittest.TestCase):
    def test_viewer(self):
        from streamlit.testing.v1 import AppTest
        app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py")).run(timeout=30)
        self.assertEqual(len(app.exception),0)
        app.radio[0].set_value("Pipeline test").run(timeout=30)
        self.assertEqual(len(app.exception),0)
        self.assertTrue(any(metric.value=="5" for metric in app.metric))
