"""DOTA annotation viewer and optional local OBB model inference."""
from collections import Counter
import io
import json
import os
from pathlib import Path
from PIL import Image
import streamlit as st
from dota_detection.annotations import parse_dota
from dota_detection.demo import synthetic_scene
from dota_detection.predict import draw_annotations, load_model, predict_image, prediction_json

st.set_page_config(page_title="DOTA Object Detection", page_icon="🗺️", layout="wide")
st.title("Aerial object detection")
st.write("Inspect DOTA-format oriented bounding boxes, or run inference with trusted local YOLO-OBB weights.")

with st.sidebar:
    mode = st.radio("Mode", ["Synthetic annotation demo", "Inspect your DOTA image", "Run trained model"])
    st.caption("The synthetic example displays known labels, not ML predictions.")
    uploaded = label = None
    if mode != "Synthetic annotation demo":
        uploaded = st.file_uploader("Aerial image", type=["png", "jpg", "jpeg", "tif", "tiff"])
        if mode == "Inspect your DOTA image":
            label = st.file_uploader("DOTA annotation (.txt)", type=["txt"])
    if mode == "Run trained model":
        confidence = st.slider("Minimum confidence", 0.05, 0.95, 0.25, 0.05)
        iou = st.slider("Rotated NMS IoU", 0.1, 0.9, 0.45, 0.05)
        tile_size = st.selectbox("Image tiling", [0, 640, 1024, 1536], index=2,
                                 format_func=lambda n: "Whole image" if n == 0 else f"{n} px")
        run = st.button("Run detection", type="primary", disabled=uploaded is None)

try:
    if mode == "Synthetic annotation demo":
        image, objects = synthetic_scene(7)
        st.info("Generated synthetic scene · ground-truth annotations")
        kind = "Ground-truth labels"
    else:
        if uploaded is None:
            st.info("Upload an aerial image to continue.")
            st.stop()
        content = uploaded.getvalue()
        with Image.open(io.BytesIO(content)) as source:
            if source.width * source.height > 30_000_000:
                raise ValueError("UI image exceeds 30 megapixels; use the CLI for larger inputs.")
            image = source.convert("RGB")
        if mode == "Inspect your DOTA image":
            if label is None:
                st.image(image, caption="Uploaded image")
                st.info("Upload its matching DOTA text annotations to display known labels.")
                st.stop()
            objects = parse_dota(label.getvalue().decode("utf-8-sig"), image.width, image.height)
            kind = "Ground-truth labels"
        else:
            kind = "Model predictions"
            checkpoint = os.getenv("DOTA_WEIGHTS", "")
            if not checkpoint or not Path(checkpoint).is_file():
                st.warning("Set DOTA_WEIGHTS to the path of your trusted local trained OBB checkpoint, then restart Streamlit. Model files are not accepted from uploads.")
                st.image(image, caption="Uploaded image")
                st.stop()
            import hashlib
            key = (hashlib.sha256(content).hexdigest(), checkpoint, confidence, iou, tile_size)
            if run:
                with st.spinner("Running oriented bounding-box inference…"):
                    model = load_model(checkpoint)
                    objects = predict_image(image, model, confidence=confidence, iou=iou,
                                            tile_size=tile_size, overlap=min(256, tile_size//4),
                                            device=os.getenv("DOTA_DEVICE", "cpu"))
                    st.session_state["prediction_key"] = key
                    st.session_state["predictions"] = objects
            elif st.session_state.get("prediction_key") == key:
                objects = st.session_state["predictions"]
            else:
                st.image(image, caption="Uploaded image")
                st.info("Choose inference settings and press Run detection.")
                st.stop()
    st.subheader(kind)
    c1,c2,c3 = st.columns(3)
    c1.metric("Image width", f"{image.width:,} px")
    c2.metric("Image height", f"{image.height:,} px")
    c3.metric("Objects", len(objects))
    before, after = st.columns(2)
    before.image(image, caption="Input", use_container_width=True)
    annotated = draw_annotations(image, objects)
    after.image(annotated, caption=kind, use_container_width=True)
    st.subheader("Class distribution")
    import pandas as pd
    counts = Counter(obj.name for obj in objects)
    if counts:
        st.bar_chart(pd.DataFrame({"class": list(counts), "objects": list(counts.values())}),
                     x="class", y="objects", horizontal=True)
        st.dataframe(pd.DataFrame([{"Class": obj.name,
                                   "Confidence": round(obj.confidence, 3) if hasattr(obj, "confidence") else None,
                                   "Corners (pixels)": str(obj.corners)} for obj in objects]), hide_index=True)
    else:
        st.info("No objects matched the current inference settings or annotations.")
    if kind == "Model predictions":
        st.download_button("Download model predictions", json.dumps(prediction_json(objects), indent=2),
                           "predictions.json", "application/json")
    buf = io.BytesIO()
    annotated.save(buf, format="PNG")
    st.download_button("Download annotated image", buf.getvalue(), "annotated.png", "image/png")
except (OSError, ValueError, RuntimeError) as error:
    st.error(str(error))
