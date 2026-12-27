"""Batch inference, confidence-ranked matching and downloadable audit reports."""
from __future__ import annotations
import csv
import hashlib
import io
import json
import time
import zipfile
from dataclasses import dataclass
from collections import Counter
from PIL import Image
from .predict import Prediction, predict_image, draw_annotations, prediction_json
from .geometry import polygon_iou
from .landcover import coverage, composite, LABELS

@dataclass
class Scene:
    name: str
    sha256: str
    original: Image.Image
    predictions: list[Prediction]
    elapsed: float
    landcover: Image.Image | None = None
    landcover_elapsed: float = 0.0

def open_image(data: bytes):
    with Image.open(io.BytesIO(data)) as img:
        if img.width*img.height>30_000_000:
            raise ValueError("Image exceeds 30 megapixels")
        return img.convert("RGB")

def inspect_scene(name,data,model,**settings):
    image=open_image(data)
    start=time.perf_counter()
    results=predict_image(image,model,**settings)
    return Scene(name,hashlib.sha256(data).hexdigest(),image,results,time.perf_counter()-start)

def match_detections(predictions, truth, threshold=.5):
    """Greedy confidence-ordered one-to-one class matching using polygon IoU."""
    if not 0<threshold<=1: raise ValueError("Invalid matching threshold")
    matched=set()
    tp=0
    for pred in sorted(predictions,key=lambda x:-x.confidence):
        candidates=[(polygon_iou(pred.corners,t.corners),i) for i,t in enumerate(truth)
                    if i not in matched and t.class_id==pred.class_id]
        if candidates:
            score,i=max(candidates)
            if score>=threshold:
                matched.add(i);tp+=1
    return {"tp":tp,"fp":len(predictions)-tp,"fn":len(truth)-tp}

def summarize_matches(matches):
    counts={k:sum(m[k] for m in matches) for k in ("tp","fp","fn")}
    tp,fp,fn=(counts[k] for k in ("tp","fp","fn"))
    precision=tp/max(1,tp+fp);recall=tp/max(1,tp+fn)
    return {**counts,"precision":precision,"recall":recall,
            "f1":2*precision*recall/(precision+recall) if precision+recall else 0.}

def safe_cell(value):
    s=str(value)
    return "'"+s if s.lstrip().startswith(("=","+","-","@")) else s

def make_archive(scenes,settings,model_label,summary=None,classes=None):
    """Bundle selected classes with self-describing pixel-coordinate metadata."""
    buffer=io.BytesIO()
    entries=[]
    csvfile=io.StringIO()
    writer=csv.writer(csvfile)
    writer.writerow(["scene","class","confidence","center_x_px","center_y_px","corners_px"])
    with zipfile.ZipFile(buffer,"w",zipfile.ZIP_DEFLATED) as z:
        for i,scene in enumerate(scenes,1):
            preds=[p for p in scene.predictions if classes is None or p.name in classes]
            stem=f"scene_{i:03d}"
            base=composite(scene.original,scene.landcover) if scene.landcover is not None else scene.original
            annotated=draw_annotations(base,preds)
            png=io.BytesIO(); annotated.save(png,format="PNG")
            z.writestr(stem+".png",png.getvalue())
            counts=Counter(p.name for p in preds)
            entries.append({"scene":scene.name,"file":stem+".png","sha256":scene.sha256,
                            "width_px":scene.original.width,"height_px":scene.original.height,
                            "inference_seconds":round(scene.elapsed,3),"counts":dict(counts),
                            "predictions":prediction_json(preds)})
            if scene.landcover is not None:
                mask_io=io.BytesIO()
                scene.landcover.save(mask_io, format="PNG")
                z.writestr(stem+"_landcover_ids.png",mask_io.getvalue())
                entries[-1]["landcover"]={"mask":stem+"_landcover_ids.png",
                    "model":"SegFormer-B2 · LoveDA", "coverage":coverage(scene.landcover),
                    "seconds":round(scene.landcover_elapsed,3),
                    "labels":{"0":"ignored / below threshold","1":"background",
                              **{str(i):v[0] for i,v in LABELS.items()}}}
            for p in preds:
                writer.writerow([safe_cell(scene.name),safe_cell(p.name),f"{p.confidence:.5f}",
                                 sum(x for x,y in p.corners)/4,sum(y for x,y in p.corners)/4,
                                 json.dumps(p.corners)])
        z.writestr("detections.csv",csvfile.getvalue())
        z.writestr("report.json",json.dumps({"model":model_label,"settings":settings,
                   "coordinate_system":"image pixels, origin top-left; not geographic coordinates",
                   "class_filter":sorted(classes) if classes is not None else None,
                   "scenes":entries,"evaluation_unfiltered":summary},indent=2))
    return buffer.getvalue()
