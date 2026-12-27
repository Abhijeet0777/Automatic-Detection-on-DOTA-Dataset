"""AeroSight local inspection workbench. Uses the actual YOLO-OBB pipeline."""
from pathlib import Path
from threading import RLock
from dataclasses import asdict
import io
import json
import os
import uuid
import time
from collections import Counter
from fastapi import FastAPI, HTTPException, Request, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel
from dota_detection.predict import load_model
from dota_detection.report import open_image, inspect_scene, match_detections, summarize_matches, make_archive
from dota_detection.sample import sample_images, download_sample, sample_truth, traffic_images, download_traffic
from dota_detection.landcover import MODEL_NAME as LAND_MODEL, ready as land_ready, load_landcover_model, segment_image, coverage, paint_mask

ROOT=Path(__file__).resolve().parent
WEB=ROOT/"web"
TRAFFIC=ROOT/"data"/"dota128-traffic"
LAND_DIR=ROOT/"data"/"landcover-segformer-b2"
SAMPLE=Path(os.getenv("DOTA_SAMPLE_DIR",ROOT/"data"/"dota8"))
custom=os.getenv("DOTA_WEIGHTS","")
WEIGHTS=custom if custom and Path(custom).is_file() else "yolo11n-obb.pt"
MODEL_LABEL="Custom checkpoint: "+Path(WEIGHTS).name if WEIGHTS!="yolo11n-obb.pt" else "YOLO11n-OBB"
app=FastAPI(title="AeroSight API")
app.add_middleware(TrustedHostMiddleware,allowed_hosts=["localhost","127.0.0.1","testserver","[::1]"])
lock=RLock()
model=None
land_model=None
latest=None

@app.middleware("http")
async def protect_local(request:Request,call_next):
    if request.method not in ("GET","HEAD","OPTIONS") and request.headers.get("origin") not in (None,f"http://{request.headers.get('host')}",f"https://{request.headers.get('host')}"):
        return JSONResponse({"detail":"Local application: cross-origin request blocked"},403)
    if int(request.headers.get("content-length","0"))>125_000_000:
        return JSONResponse({"detail":"Upload limit is 120 MB"},413)
    return await call_next(request)

@app.get("/")
def home(): return FileResponse(WEB/"index.html")
app.mount("/assets",StaticFiles(directory=WEB),name="assets")

def selected_samples(group):
    if group=="traffic": return traffic_images(TRAFFIC)
    val=sample_images(SAMPLE)
    if group=="validation": return val
    if group!="mixed": raise HTTPException(400,"Unknown sample set")
    if not val: return []
    train=sorted((SAMPLE/"images"/"train").glob("*.jpg"))
    preferred=[next((p for p in val if p.name.startswith("P1470")),val[0])]
    for stem in ("P0861","P1142"):
        preferred.extend(p for p in train if p.name.startswith(stem))
    return preferred

def sample_records(group):
    return [{"name":p.name,"url":f"/api/sample/{i}?sample_set={group}"} for i,p in enumerate(selected_samples(group))]

@app.get("/api/status")
def status():
    paths=sample_images(SAMPLE)
    return {"sample_ready":bool(paths),"sample":sample_records("validation"),"mixed":sample_records("mixed"),"traffic":sample_records("traffic"),
            "model":MODEL_LABEL,"weights_ready":Path(WEIGHTS).is_file(),"custom":WEIGHTS!="yolo11n-obb.pt","landcover_ready":land_ready(LAND_DIR),"landcover_model":LAND_MODEL}

class Consent(BaseModel):
    accepted:bool
    sample_set:str="validation"
@app.post("/api/setup")
def setup(body:Consent):
    if not body.accepted: raise HTTPException(400,"Review and accept the dataset terms")
    with lock:
        try:
            if body.sample_set=="traffic":
                if len(traffic_images(TRAFFIC))<3: download_traffic(TRAFFIC)
            elif body.sample_set in ("validation","mixed"):
                if not sample_images(SAMPLE): download_sample(SAMPLE)
            else: raise ValueError("Unknown sample set")
        except Exception as e: raise HTTPException(502,f"Dataset download failed: {e}") from e
    return status()

@app.get("/api/sample/{index}")
def sample(index:int,sample_set:str="validation"):
    paths=selected_samples(sample_set)
    if not 0<=index<len(paths): raise HTTPException(404,"Sample not found")
    return FileResponse(paths[index],media_type="image/jpeg")

def take_input(source,files,sample_set="validation"):
    if source=="sample":
        paths=selected_samples(sample_set)
        if not paths: raise HTTPException(409,"Download the DOTA8 sample first")
        return [(p.name,p.read_bytes(),p) for p in paths]
    if source!="upload": raise HTTPException(400,"Unknown source")
    if not 1<=len(files)<=8: raise HTTPException(400,"Select between one and eight aerial images")
    inputs=[];total=0;pixels=0
    for f in files:
        data=f.file.read(30_000_001);total+=len(data)
        if len(data)>30_000_000 or total>120_000_000: raise HTTPException(413,"Upload limit: 30 MB per image / 120 MB per batch")
        img=open_image(data);pixels+=img.width*img.height;img.close()
        if pixels>60_000_000: raise HTTPException(413,"Batch exceeds 60 megapixels")
        inputs.append((Path(f.filename or "image").name,data,None))
    return inputs

@app.post("/api/detect")
def detect(source:str=Form("sample"),accepted_model:bool=Form(False),confidence:float=Form(.25),
           tile_size:int=Form(1024),iou:float=Form(.45),device:str=Form("cpu"),
           files:list[UploadFile]=File(default=[]), landcover:bool=Form(False), sample_set:str=Form("validation")):
    global model,land_model,latest
    if not .05<=confidence<=.95 or not .1<=iou<=.9 or tile_size not in (0,320,640,1024,1536) or device not in ("cpu","mps"):
        raise HTTPException(400,"Invalid inference settings")
    if (not Path(WEIGHTS).is_file() or (landcover and not land_ready(LAND_DIR))) and not accepted_model: raise HTTPException(400,"Allow official model download first")
    settings={"confidence":confidence,"iou":iou,"tile_size":tile_size,"overlap":min(256,tile_size//4),"imgsz":1024,"device":device}
    try:
        inputs=take_input(source,files,sample_set)
        with lock:
            if model is None: model=load_model(WEIGHTS)
            if landcover and land_model is None: land_model=load_landcover_model(LAND_DIR)
            scenes=[];matches=[]
            for name,data,path in inputs:
                scene=inspect_scene(name,data,model,**settings)
                if landcover:
                    start=time.perf_counter()
                    scene.landcover=segment_image(scene.original,land_model)
                    scene.landcover_elapsed=time.perf_counter()-start
                scenes.append(scene)
                if path is not None and sample_set=="validation" and WEIGHTS=="yolo11n-obb.pt":
                    truth=sample_truth(SAMPLE/"labels"/"val"/(path.stem+".txt"),*scene.original.size)
                    matches.append(match_detections(scene.predictions,truth))
            summary=summarize_matches(matches) if matches else None
            rid=uuid.uuid4().hex
            settings.update({"landcover":LAND_MODEL if landcover else None,"landcover_threshold":.55 if landcover else None,"landcover_tile_size":1024 if landcover else None,"sample_set":sample_set if source=="sample" else None})
            latest=(rid,scenes,settings,summary)
    except HTTPException: raise
    except (OSError,ValueError,RuntimeError) as e: raise HTTPException(400,str(e)) from e
    except Exception as e: raise HTTPException(500,f"Model inference failed: {e}") from e
    finally:
        for f in files: f.file.close()
    return {"id":rid,"model":MODEL_LABEL,"summary":summary,"settings":settings,
            "scenes":[{"name":s.name,"width":s.original.width,"height":s.original.height,"elapsed":s.elapsed+s.landcover_elapsed,
                       "landcover_url":f"/api/run/{rid}/landcover/{i}" if s.landcover is not None else None,
                       "landcover_coverage":coverage(s.landcover) if s.landcover is not None else [],
                       "url":f"/api/run/{rid}/image/{i}","predictions":[asdict(p) for p in s.predictions]}
                       for i,s in enumerate(scenes)]}

def get_run(rid):
    if latest is None or latest[0]!=rid: raise HTTPException(404,"Run expired; start another inspection")
    return latest

@app.get("/api/run/{rid}/image/{index}")
def scene_image(rid:str,index:int):
    with lock:
        _,scenes,_,_=get_run(rid)
        if not 0<=index<len(scenes): raise HTTPException(404,"Image not found")
        buf=io.BytesIO();scenes[index].original.save(buf,format="JPEG",quality=92)
        return Response(buf.getvalue(),media_type="image/jpeg",headers={"Cache-Control":"no-store"})

@app.get("/api/run/{rid}/landcover/{index}")
def scene_landcover(rid:str,index:int):
    with lock:
        _,scenes,_,_=get_run(rid)
        if not 0<=index<len(scenes) or scenes[index].landcover is None:
            raise HTTPException(404,"No land-cover mask")
        buf=io.BytesIO()
        paint_mask(scenes[index].landcover).save(buf,format="PNG")
        return Response(buf.getvalue(),media_type="image/png",headers={"Cache-Control":"no-store"})

class ReportFilter(BaseModel): classes:list[str]|None=None
@app.post("/api/run/{rid}/export")
def export(rid:str,body:ReportFilter):
    with lock:
        _,scenes,settings,summary=get_run(rid)
        data=make_archive(scenes,settings,MODEL_LABEL,summary,set(body.classes) if body.classes is not None else None)
    return Response(data,media_type="application/zip",headers={"Content-Disposition":"attachment; filename=aerosight-inspection.zip"})

@app.get("/api/reference")
def reference(): return json.loads((ROOT/"docs"/"dota8-smoke-check.json").read_text())

if __name__=="__main__":
    import uvicorn
    uvicorn.run(app,host="127.0.0.1",port=int(os.getenv("PORT","8603")))
