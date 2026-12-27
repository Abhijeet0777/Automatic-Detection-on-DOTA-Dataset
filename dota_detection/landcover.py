"""LoveDA semantic segmentation, separate from DOTA oriented objects.

Pretrained SegFormer-B2 from wu-pr-gw; pinned repository revision. Pixel
coverage is model output, not geographic area or a count of buildings.
"""
from pathlib import Path
import hashlib
from urllib.request import urlopen
import numpy as np
from PIL import Image
from .geometry import tile_boxes, tile_count

MODEL_ID = "wu-pr-gw/segformer-b2-finetuned-with-LoveDA"
REVISION = "5c74556c08bebb5f45f50b6f78f61a62c5d220c7"
MODEL_NAME = "SegFormer-B2 · LoveDA"
# These IDs follow the checkpoint config, not the zero-based DOTA IDs.
LABELS = {2: ("Buildings / houses", "#F5B454"), 3: ("Roads", "#4CBAFF"),
          4: ("Water", "#2969E8"), 5: ("Barren land", "#DD936F"),
          6: ("Forest", "#38D18B"), 7: ("Agriculture", "#B6DB65")}
FILES = {
    "config.json": (1406,"7bad6bc16075fe0b5af4bc0493cf6240873938b7a859d7401dce18faba44acf3"),
    "preprocessor_config.json": (374,"e5a25d8fc054bf780be930e161b47d188bec1b0bf0a44fd5fdfb3f3312c0be0b"),
    "pytorch_model.bin": (109548221,"f1117b6abbc21949a0cdffec4aa2806202c9c534fd7de3171129ab10cc182b3b"),
}


def ready(path):
    path = Path(path)
    return all((path / name).is_file() and (path / name).stat().st_size==size for name,(size,_) in FILES.items())


def load_landcover_model(directory):
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    for name,(size,digest) in FILES.items():
        path=directory/name
        if path.is_file() and path.stat().st_size==size:
            with path.open("rb") as existing:
                if hashlib.file_digest(existing,"sha256").hexdigest()==digest:
                    continue
        temporary=directory/(name+".part")
        try:
            with urlopen(f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{name}?download=true",timeout=120) as response, temporary.open("wb") as out:
                h=hashlib.sha256();total=0
                while chunk:=response.read(1024*1024):
                    total+=len(chunk)
                    if total>size: raise ValueError("Unexpected model file size")
                    h.update(chunk);out.write(chunk)
            if total!=size or h.hexdigest()!=digest:
                raise ValueError("Model download failed integrity verification")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    processor = SegformerImageProcessor.from_pretrained(directory, local_files_only=True)
    model = SegformerForSemanticSegmentation.from_pretrained(
        directory, local_files_only=True, use_safetensors=False, weights_only=True)
    expected = {0:"ignore",1:"background",2:"building",3:"road",4:"water",
                5:"barren",6:"forest",7:"agricultural"}
    if {int(k):v.lower() for k,v in model.config.id2label.items()} != expected:
        raise ValueError("Unexpected LoveDA checkpoint class mapping")
    return processor, model.eval()


def segment_tile(tile, engine, threshold):
    import torch
    from torch.nn.functional import interpolate
    processor, model = engine
    inputs = processor(images=tile, return_tensors="pt")
    with torch.inference_mode():
        logits = model(**inputs).logits
        probs = interpolate(logits, size=(tile.height,tile.width),
                            mode="bilinear", align_corners=False).softmax(dim=1)
        confidence, labels = probs.max(dim=1)
        labels = labels.masked_fill(confidence < threshold, 0)
    return labels[0].cpu().numpy().astype(np.uint8)


def segment_image(image, engine, *, threshold=.55, tile_size=1024, overlap=256):
    """Stitch center-owned regions of overlapping patches in original pixels."""
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid mask confidence")
    w,h = image.size
    if tile_count(w,h,tile_size,overlap)>256:
        raise ValueError("Image too large for land-cover mode; use a smaller crop or objects only.")
    boxes = list(tile_boxes(w,h,tile_size,overlap))
    xs = sorted({(l,r) for l,t,r,b in boxes})
    ys = sorted({(t,b) for l,t,r,b in boxes})
    def owned(intervals):
        return {(left,right):(left if i==0 else (left+intervals[i-1][1])//2,
                              right if i==len(intervals)-1 else (right+intervals[i+1][0])//2)
                for i,(left,right) in enumerate(intervals)}
    xown,yown=owned(xs),owned(ys)
    labels = np.zeros((h,w),dtype=np.uint8)
    for l,t,r,b in boxes:
        with image.crop((l,t,r,b)) as tile:
            result=segment_tile(tile,engine,threshold)
        if result.shape != (b-t,r-l):
            raise ValueError("Land-cover mask size mismatch")
        xa,xb=xown[l,r]; ya,yb=yown[t,b]
        labels[ya:yb,xa:xb]=result[ya-t:yb-t,xa-l:xb-l]
    return Image.fromarray(labels,mode="L")


def coverage(mask):
    counts=np.bincount(np.asarray(mask).ravel(),minlength=8)
    total=mask.width*mask.height
    return [{"id":i,"name":name,"color":color,"pixels":int(counts[i]),
             "percent":round(100*int(counts[i])/total,3)}
            for i,(name,color) in LABELS.items()]


def paint_mask(mask):
    """Transparent background, with distinct colors for trained categories."""
    palette=np.zeros((256,4),dtype=np.uint8)
    for i,(_,color) in LABELS.items():
        palette[i]=[int(color[n:n+2],16) for n in (1,3,5)]+[115]
    return Image.fromarray(palette[np.asarray(mask)],mode="RGBA")


def composite(image,mask):
    return Image.alpha_composite(image.convert("RGBA"),paint_mask(mask)).convert("RGB")
