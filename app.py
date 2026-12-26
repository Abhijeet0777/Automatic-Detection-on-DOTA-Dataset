"""AeroSight: local aerial imagery inspection and batch detection."""
from collections import Counter
import hashlib
import io
import os
from pathlib import Path
import pandas as pd
import streamlit as st
from dota_detection.annotations import parse_dota
from dota_detection.demo import synthetic_scene
from dota_detection.predict import draw_annotations, load_model
from dota_detection.report import inspect_scene, open_image, match_detections, summarize_matches, make_archive
from dota_detection.sample import sample_images, download_sample, sample_truth

ROOT=Path(__file__).resolve().parent
SAMPLE=Path(os.getenv("DOTA_SAMPLE_DIR",ROOT/"data"/"dota8"))
st.set_page_config(page_title="AeroSight • Aerial inspection",page_icon="🛰️",layout="wide")
st.markdown("""<style>
.block-container {max-width: 1380px; padding-top: 2.4rem;}
[data-testid="stMetric"] {background:#203139; border:1px solid #36525a;border-radius:12px;padding:16px;}
h1 {letter-spacing:-.045em;} h2,h3 {letter-spacing:-.022em;}
</style>""",unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def get_model(weights):
    return load_model(weights)

with st.sidebar:
    st.title("AeroSight")
    st.caption("Aerial imagery inspection")
    mode=st.radio("Workspace",["Automatic detection","Annotation review","Pipeline test"])
    if mode=="Automatic detection":
        source=st.radio("Image source",["DOTA8 real aerial sample","Upload aerial images"])
        inputs=[]
        if source.startswith("DOTA8"):
            if not sample_images(SAMPLE):
                st.markdown("[DOTA8 dataset and attribution](https://docs.ultralytics.com/datasets/obb/dota8/)")
                agree=st.checkbox("I accept the sample dataset terms")
                if st.button("Download real aerial sample",disabled=not agree):
                    try:
                        with st.spinner("Downloading official DOTA8 imagery…"): download_sample(SAMPLE)
                        st.rerun()
                    except Exception as exc: st.error(f"Dataset download failed: {exc}")
            inputs=[(p.name,p.read_bytes(),p) for p in sample_images(SAMPLE)]
        else:
            uploads=st.file_uploader("Upload up to 8 images",type=["jpg","jpeg","png","tif","tiff"],accept_multiple_files=True)
            inputs=[(u.name,u.getvalue(),None) for u in uploads]
        st.divider()
        checkpoint=os.getenv("DOTA_WEIGHTS","").strip()
        if checkpoint and Path(checkpoint).is_file():
            weights=checkpoint
            model_label="Custom checkpoint: "+Path(checkpoint).name
        else:
            weights="yolo11n-obb.pt"
            model_label="YOLO11n-OBB · pretrained on DOTA"
        st.caption(model_label)
        confidence=st.slider("Confidence threshold",.05,.95,.25,.05)
        tile=st.selectbox("Processing resolution",[0,640,1024,1536],index=2,format_func=lambda n:"Whole image" if n==0 else f"{n} px tiles")
        iou=st.slider("Overlap suppression (rotated IoU)",.1,.9,.45,.05)
        device=st.selectbox("Compute device",["cpu","mps"],format_func=lambda s:"CPU (recommended)" if s=="cpu" else "Apple GPU (experimental)")
        consent=st.checkbox("Allow trusted pretrained model download",value=False) if weights=="yolo11n-obb.pt" and not Path(weights).exists() else True
        run=st.button("Run automatic detection",type="primary",disabled=not inputs or not consent)
    elif mode=="Annotation review":
        upload=st.file_uploader("Aerial image",type=["jpg","jpeg","png","tif","tiff"])
        label=st.file_uploader("Matching original DOTA label",type=["txt"])

st.title("Aerial object intelligence")
if mode=="Automatic detection":
    st.write("Inspect aerial survey imagery, count objects, review oriented bounding boxes, and export a structured inspection report.")
    if not inputs:
        st.info("Download the official DOTA8 sample in the sidebar or upload your own aerial photographs. Detection runs locally using a real pretrained OBB model.")
        st.stop()
    if len(inputs)>8 or sum(len(item[1]) for item in inputs)>120_000_000:
        st.error("Use at most 8 images and 120 MB of total input.")
        st.stop()
    settings={"confidence":confidence,"iou":iou,"tile_size":tile,"overlap":min(256,tile//4),"imgsz":1024,"device":device}
    model_signature=(str(Path(weights).resolve()),Path(weights).stat().st_mtime_ns) if Path(weights).is_file() else (weights,None)
    # Stable identifier before/after a first official download.
    weight_key=weights if weights=="yolo11n-obb.pt" else model_signature
    key=(tuple((name,hashlib.sha256(data).hexdigest()) for name,data,_ in inputs),weight_key,tuple(settings.items()))
    if run:
        try:
            st.session_state.pop("run_result",None)
            with st.spinner("Loading model; the first launch can download official weights…"):
                model=get_model(weights)
            bar=st.progress(0,text="Starting batch")
            scenes=[];matches=[]
            for idx,(name,data,path) in enumerate(inputs):
                scene=inspect_scene(name,data,model,**settings)
                scenes.append(scene)
                if path is not None:
                    truth_file=SAMPLE/"labels"/"val"/(path.stem+".txt")
                    truth=sample_truth(truth_file,scene.original.width,scene.original.height)
                    matches.append(match_detections(scene.predictions,truth))
                bar.progress((idx+1)/len(inputs),text=f"Processed {idx+1}/{len(inputs)} images")
            bar.empty()
            st.session_state["run_result"]=(key,scenes,summarize_matches(matches) if matches else None)
        except Exception as exc:
            st.error(f"Detection failed: {exc}")
            st.caption("Run python -m pip install -r requirements-ml.txt in the project virtual environment. For Apple GPU issues, switch to CPU.")
    result=st.session_state.get("run_result")
    if result is None or result[0]!=key:
        st.subheader("Images ready for analysis")
        for col,(name,data,_) in zip(st.columns(min(len(inputs),4)),inputs):
            try: col.image(open_image(data),caption=name,use_container_width=True)
            except (ValueError,OSError) as exc: col.error(str(exc))
        st.caption("Press Run automatic detection. The first model download needs internet access.")
        st.stop()
    _,scenes,summary=result
    names=sorted({p.name for scene in scenes for p in scene.predictions})
    classes=st.multiselect("Object classes to display and export",names,default=names,key="classes_"+hashlib.sha256(str(key).encode()).hexdigest()[:12])
    selected=set(classes)
    counts=Counter(p.name for s in scenes for p in s.predictions if p.name in selected)
    cols=st.columns(4)
    cols[0].metric("Images analyzed",len(scenes))
    cols[1].metric("Detected objects",sum(counts.values()))
    cols[2].metric("Detected categories",len(counts))
    cols[3].metric("Inference time",f"{sum(s.elapsed for s in scenes):.1f}s")
    st.subheader("Inspection viewer")
    scene_idx=st.selectbox("Image",range(len(scenes)),format_func=lambda i:scenes[i].name)
    scene=scenes[scene_idx]
    visible=[p for p in scene.predictions if p.name in selected]
    a,b=st.columns(2)
    a.image(scene.original,caption="Original image",use_container_width=True)
    b.image(draw_annotations(scene.original,visible),caption="Model detections",use_container_width=True)
    a,b=st.columns([1,2])
    with a:
        st.subheader("Batch inventory")
        if counts:
            st.bar_chart(pd.DataFrame({"class":list(counts),"count":list(counts.values())}),x="class",y="count",horizontal=True)
        else: st.info("No matching detections.")
    with b:
        st.subheader("Detection details")
        if visible:
            st.dataframe(pd.DataFrame([{"Class":p.name,"Confidence":round(p.confidence,3),
                        "Center X (px)":round(sum(x for x,y in p.corners)/4,1),
                        "Center Y (px)":round(sum(y for x,y in p.corners)/4,1)} for p in visible]),hide_index=True)
    if summary is not None:
        st.subheader("DOTA8 smoke-test validation")
        st.caption("Matches at rotated IoU ≥ 0.50. This four-image sample is a pipeline check, not an independent full DOTA benchmark.")
        a,b,c=st.columns(3)
        a.metric("Precision",f"{summary['precision']:.1%}")
        b.metric("Recall",f"{summary['recall']:.1%}")
        c.metric("F1",f"{summary['f1']:.3f}")
        st.caption(f"{summary['tp']} matched · {summary['fp']} unmatched predictions · {summary['fn']} missed labels (all classes before display filter)")
    archive=make_archive(scenes,settings,model_label,summary,selected)
    st.download_button("Export inspection report (ZIP)",archive,"aerosight-inspection.zip","application/zip",type="primary")
    st.caption("Includes annotated images, confidence scores and corner coordinates in image pixels. Counts are estimates; review detections before use.")
else:
    st.subheader("Ground-truth annotation review")
    if mode=="Pipeline test":
        image,objects=synthetic_scene(7)
        st.info("Synthetic pipeline test — known labels, not machine learning predictions.")
    else:
        if upload is None or label is None:
            st.info("Upload an image and its matching DOTA text label.")
            st.stop()
        try:
            image=open_image(upload.getvalue())
            objects=parse_dota(label.getvalue().decode("utf-8-sig"),image.width,image.height)
        except (OSError,ValueError) as exc:
            st.error(str(exc));st.stop()
    a,b,c=st.columns(3)
    a.metric("Width",image.width);b.metric("Height",image.height);c.metric("Objects",len(objects))
    left,right=st.columns(2)
    left.image(image,caption="Original",use_container_width=True)
    annotated=draw_annotations(image,objects)
    right.image(annotated,caption="Known annotation boxes",use_container_width=True)
    buf=io.BytesIO();annotated.save(buf,format="PNG")
    st.download_button("Download annotation overlay",buf.getvalue(),"annotations.png","image/png")
